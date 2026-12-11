"""GRPO on latent-debt: let the environment's score improve the fine-tuned model.

    python -m latent_debt.finetune.train_grpo --init-adapter checkpoints/sft-qwen2.5-0.5b-2ep \
        --out checkpoints/grpo-qwen2.5-0.5b

Each training step:
  1. Pick a fresh training seed (3000+, never used for SFT, DAgger or evaluation).
  2. Play G episodes of that seed at the same time, sampling actions from the model.
     All G episodes start from the same world, so score differences come from the actions.
  3. Score each episode with env.final_score(). Advantage = (score - group mean) / group std.
     Every action in an episode gets that episode's advantage (outcome supervision).
  4. Update the LoRA weights with the GRPO loss: clipped ratio * advantage, minus beta * KL
     to the reference model (a frozen copy of the starting SFT adapter).

Two names to keep straight (see the DeepSeekMath paper, eq. 3):
  - "default" adapter = pi_theta, the policy being trained.
  - "ref" adapter     = pi_ref, the frozen starting point that the KL term measures drift from.

We do one gradient update per batch of episodes, so pi_theta_old equals pi_theta at the moment
of the update: the ratio is exactly 1 and the clip never triggers. The clip is kept so the code
matches the paper's formula; it starts to matter if you add more update passes per batch.

Exploration: the SFT model is very confident (entropy ~0.01), so at temperature 1 its 8 episodes
are often identical, and identical scores give zero advantage and no learning. --explore replaces
a fraction of actions with a random one, like slip, but the model then learns from those actions.
This makes training slightly off-policy; it is a common practical shortcut, noted in NOTES.md.

Only some days of each episode go into the loss (--days-per-episode), picked at random. That is
an unbiased sample of the full gradient and makes each step several times cheaper on a laptop.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import statistics
import time
from pathlib import Path

from ..env import ACTIONS, Config, LatentDebtEnv
from ..text_wrapper import PROMPTS, parse_action, render

TRAIN_SEED_OFFSET = 3000


# ---------------------------------------------------------------- the math (paper eq. 3 and 4)

def group_advantages(scores: list[float], eps: float = 1e-4) -> list[float]:
    """(score - mean) / std within one group. All-equal scores give all zeros: nothing to learn."""
    mean = statistics.mean(scores)
    std = statistics.pstdev(scores)
    return [(s - mean) / (std + eps) for s in scores]


def grpo_loss(logp, old_logp, ref_logp, adv, mask, clip_eps: float = 0.2, beta: float = 0.04):
    """GRPO loss for a batch of completions.

    logp, old_logp, ref_logp, mask: [batch, tokens]; adv: [batch].
    Returns (loss, stats). Loss is averaged over each completion's tokens, then over the batch.
    """
    import torch

    ratio = torch.exp(logp - old_logp)
    a = adv.unsqueeze(1)
    pg = torch.min(ratio * a, torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * a)
    diff = ref_logp - logp
    kl = torch.exp(diff) - diff - 1                     # eq. 4: always >= 0, zero when equal
    per_token = -(pg - beta * kl)
    n_tokens = mask.sum(1).clamp(min=1)
    loss = ((per_token * mask).sum(1) / n_tokens).mean()
    with torch.no_grad():
        stats = {
            "kl": ((kl * mask).sum(1) / n_tokens).mean().item(),
            "clip_frac": ((((ratio - 1).abs() > clip_eps).float() * mask).sum() / mask.sum().clamp(min=1)).item(),
        }
    return loss, stats


# ---------------------------------------------------------------- the model

class Policy:
    """A causal LM with two LoRA adapters: "default" (trained) and "ref" (frozen)."""

    def __init__(self, model, tokenizer, device: str, system_prompt: str):
        self.model = model
        self.tok = tokenizer
        self.device = device
        self.system_prompt = system_prompt
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.eos_id = self.tok.convert_tokens_to_ids("<|im_end|>")
        if self.eos_id is None or self.eos_id == self.tok.unk_token_id:
            self.eos_id = self.tok.eos_token_id

    def prompt_text(self, obs: dict) -> str:
        messages = [{"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": render(obs)}]
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def sample(self, prompts: list[str], temperature: float, max_new_tokens: int = 8) -> list[str]:
        """Sample one reply per prompt from the trained adapter."""
        import torch

        batch = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
        with torch.no_grad():
            out = self.model.generate(
                **batch, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature,
                top_k=0, top_p=1.0, repetition_penalty=1.0,   # override Qwen's defaults: sample the true distribution
                pad_token_id=self.tok.pad_token_id, eos_token_id=self.eos_id)
        return self.tok.batch_decode(out[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)

    def completion_logprobs(self, prompts: list[str], completions: list[str]):
        """Log-probability of each completion token given its prompt. Returns (logp, mask), [batch, tokens].

        Left padding lines every completion up at the right edge, so we only need logits for the
        last few positions (logits_to_keep), which avoids a [batch, 600, 151k] logits tensor.
        """
        import torch

        p_ids = [self.tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
        c_ids = [self.tok(c, add_special_tokens=False)["input_ids"] + [self.eos_id] for c in completions]
        seqs = [p + c for p, c in zip(p_ids, c_ids)]
        T = max(len(s) for s in seqs)
        C = max(len(c) for c in c_ids)
        pad = self.tok.pad_token_id
        input_ids = torch.tensor([[pad] * (T - len(s)) + s for s in seqs], device=self.device)
        attn = torch.tensor([[0] * (T - len(s)) + [1] * len(s) for s in seqs], device=self.device)
        pos = (attn.cumsum(-1) - 1).clamp(min=0)            # positions start at 0 after the padding
        logits = self.model(input_ids=input_ids, attention_mask=attn, position_ids=pos,
                            logits_to_keep=C + 1).logits[:, :-1].float()
        targets = input_ids[:, -C:]
        logp = torch.log_softmax(logits, -1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        mask = torch.tensor([[0.0] * (C - len(c)) + [1.0] * len(c) for c in c_ids], device=self.device)
        return logp, mask

    def use(self, adapter: str) -> None:
        self.model.set_adapter(adapter)


def load_policy(model_name: str, init_adapter: str, ref_adapter: str, prompt: str):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ..hf_agent import _device

    device = _device()
    tok = AutoTokenizer.from_pretrained(init_adapter)
    base = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
    model = PeftModel.from_pretrained(base, init_adapter, is_trainable=True)      # adapter "default"
    model.load_adapter(ref_adapter, adapter_name="ref", is_trainable=False)
    model.set_adapter("default")
    model.to(device).eval()            # eval mode: no dropout, so the ratio is exact; gradients still flow
    return Policy(model, tok, device, PROMPTS[prompt])


# ---------------------------------------------------------------- playing a group of episodes

def rollout_group(policy, seed: int, group: int, temperature: float, explore: float,
                  config: Config | None = None, rng: random.Random | None = None) -> list[dict]:
    """Play `group` episodes of one seed in parallel. Returns one dict per episode."""
    rng = rng or random.Random(seed)
    envs = [LatentDebtEnv(config) for _ in range(group)]
    obs = [e.reset(seed) for e in envs]
    episodes = [{"samples": [], "score": None, "invalid": 0, "explored": 0} for _ in range(group)]
    done = [False] * group
    while not all(done):
        live = [i for i in range(group) if not done[i]]
        prompts = [policy.prompt_text(obs[i]) for i in live]
        replies = policy.sample(prompts, temperature)
        for i, prompt, reply in zip(live, prompts, replies):
            ep = episodes[i]
            action = parse_action(reply)
            if action is None:
                ep["invalid"] += 1
                action = "ship_feature"
            if explore > 0 and rng.random() < explore:
                action = rng.choice(ACTIONS)
                ep["explored"] += 1
            ep["samples"].append({"prompt": prompt, "completion": f"ACTION: {action}", "action": action})
            obs[i], _, done[i], _ = envs[i].step(action)
            if done[i]:
                ep["score"] = envs[i].final_score()
    return episodes


# ---------------------------------------------------------------- one training step

def train_step(policy, optimizer, episodes: list[dict], days_per_episode: int, micro_batch: int,
               clip_eps: float, beta: float, rng: random.Random, max_grad_norm: float = 1.0) -> dict:
    import torch

    advs = group_advantages([ep["score"] for ep in episodes])
    if all(abs(a) < 1e-6 for a in advs):
        return {"skipped": True}

    batch = []
    for ep, adv in zip(episodes, advs):
        days = ep["samples"]
        for s in rng.sample(days, min(days_per_episode, len(days))):
            batch.append((s["prompt"], s["completion"], adv))

    optimizer.zero_grad()
    kls, clips = [], []
    for start in range(0, len(batch), micro_batch):
        chunk = batch[start:start + micro_batch]
        prompts = [b[0] for b in chunk]
        comps = [b[1] for b in chunk]
        adv = torch.tensor([b[2] for b in chunk], device=policy.device)
        with torch.no_grad():
            policy.use("ref")
            ref_logp, _ = policy.completion_logprobs(prompts, comps)
            policy.use("default")
        logp, mask = policy.completion_logprobs(prompts, comps)
        loss, stats = grpo_loss(logp, logp.detach(), ref_logp, adv, mask, clip_eps, beta)
        (loss * len(chunk) / len(batch)).backward()
        kls.append(stats["kl"])
        clips.append(stats["clip_frac"])
    params = [p for p in policy.model.parameters() if p.requires_grad]
    grad_norm = torch.nn.utils.clip_grad_norm_(params, max_grad_norm).item()
    optimizer.step()
    return {"skipped": False, "kl": statistics.mean(kls), "clip_frac": statistics.mean(clips),
            "grad_norm": round(grad_norm, 4), "samples": len(batch)}


# ---------------------------------------------------------------- main loop

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--init-adapter", required=True, help="adapter to start training from (pi_theta)")
    p.add_argument("--ref-adapter", default=None,
                   help="frozen reference for the KL term (pi_ref); defaults to --init-adapter. "
                        "When resuming from a GRPO checkpoint, set this to the original SFT adapter.")
    p.add_argument("--out", default="checkpoints/grpo-qwen2.5-0.5b")
    p.add_argument("--steps", type=int, default=60, help="training steps (one seed each)")
    p.add_argument("--start-step", type=int, default=0, help="for resuming: continue seeds from here")
    p.add_argument("--group", type=int, default=8, help="G: episodes per seed")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--explore", type=float, default=0.1, help="fraction of actions replaced by random ones")
    p.add_argument("--days-per-episode", type=int, default=12, help="days per episode used in the loss")
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--beta", type=float, default=0.04, help="KL weight (paper uses 0.04)")
    p.add_argument("--clip", type=float, default=0.2, help="epsilon for the ratio clip")
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--horizon", type=int, default=None, help="shorter episodes, for a quick smoke test only")
    p.add_argument("--prompt", default="v1", choices=sorted(PROMPTS))
    args = p.parse_args()

    import torch

    policy = load_policy(args.model, args.init_adapter, args.ref_adapter or args.init_adapter, args.prompt)
    params = [q for q in policy.model.parameters() if q.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    config = Config(horizon=args.horizon) if args.horizon else None
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "log.jsonl"
    print(f"GRPO on {policy.device}: {args.steps} steps, G={args.group}, explore={args.explore}, "
          f"lr={args.lr}, beta={args.beta}; {sum(q.numel() for q in params):,} trainable params")

    def save(tag: str) -> None:
        policy.model.save_pretrained(out, selected_adapters=["default"])
        policy.tok.save_pretrained(out)
        print(f"  saved adapter to {out} ({tag})")

    rng = random.Random(0)
    for step in range(args.start_step, args.start_step + args.steps):
        t0 = time.time()
        seed = TRAIN_SEED_OFFSET + step
        episodes = rollout_group(policy, seed, args.group, args.temperature, args.explore, config,
                                 random.Random(seed + 30_000))
        t1 = time.time()
        info = train_step(policy, optimizer, episodes, args.days_per_episode, args.micro_batch,
                          args.clip, args.beta, rng)
        scores = [ep["score"] for ep in episodes]
        actions = collections.Counter(s["action"] for ep in episodes for s in ep["samples"])
        row = {"step": step, "seed": seed, "score_mean": round(statistics.mean(scores), 2),
               "score_std": round(statistics.pstdev(scores), 2), "score_max": max(scores),
               "score_min": min(scores), "invalid": sum(ep["invalid"] for ep in episodes),
               "explored": sum(ep["explored"] for ep in episodes), "actions": dict(actions),
               "rollout_s": round(t1 - t0, 1), "update_s": round(time.time() - t1, 1)} | info
        with log_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        extra = "no signal (all scores equal), skipped" if info["skipped"] else \
            f"kl {info['kl']:.4f}  grad {info['grad_norm']}"
        print(f"step {step:3d}  seed {seed}  mean {row['score_mean']:6.2f}  std {row['score_std']:5.2f}  "
              f"range [{row['score_min']}, {row['score_max']}]  {extra}  "
              f"({row['rollout_s']}s play, {row['update_s']}s update)", flush=True)
        if (step + 1 - args.start_step) % args.save_every == 0:
            save(f"step {step}")
    save("final")


if __name__ == "__main__":
    main()
