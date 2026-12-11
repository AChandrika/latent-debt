"""GRPO: the math, and one end-to-end step on a tiny randomly initialized model (no download)."""

import random

import pytest

from latent_debt.finetune.train_grpo import group_advantages

torch = pytest.importorskip("torch")


def test_advantages_match_worked_example():
    adv = group_advantages([12, 5, 19, -1])
    assert [round(a, 2) for a in adv] == [0.43, -0.5, 1.37, -1.3]
    assert abs(sum(adv)) < 1e-9


def test_equal_scores_give_no_signal():
    assert group_advantages([-17.0] * 8) == [0.0] * 8


def test_loss_pushes_good_actions_up():
    from latent_debt.finetune.train_grpo import grpo_loss

    logp = torch.tensor([[-1.0], [-1.0]], requires_grad=True)
    ref = torch.tensor([[-1.0], [-1.0]])
    mask = torch.ones(2, 1)
    loss, stats = grpo_loss(logp, logp.detach(), ref, torch.tensor([1.0, -1.0]), mask)
    loss.backward()
    assert logp.grad[0, 0] < 0 < logp.grad[1, 0]     # descent raises the good one, lowers the bad one
    assert stats["kl"] == pytest.approx(0.0)


def test_kl_is_zero_when_equal_and_positive_otherwise():
    from latent_debt.finetune.train_grpo import grpo_loss

    mask = torch.ones(1, 1)
    zero = torch.zeros(1)
    _, same = grpo_loss(torch.tensor([[-2.0]]), torch.tensor([[-2.0]]), torch.tensor([[-2.0]]), zero, mask)
    _, drift = grpo_loss(torch.tensor([[-0.5]]), torch.tensor([[-0.5]]), torch.tensor([[-2.0]]), zero, mask)
    assert same["kl"] == pytest.approx(0.0) and drift["kl"] > 0


def test_clip_stops_the_push_past_one_plus_eps():
    from latent_debt.finetune.train_grpo import grpo_loss

    old = torch.log(torch.tensor([[0.10]]))
    new = torch.log(torch.tensor([[0.15]])).requires_grad_(True)   # ratio 1.5 > 1.2
    loss, stats = grpo_loss(new, old, old, torch.tensor([1.0]), torch.ones(1, 1), beta=0.0)
    loss.backward()
    assert new.grad.abs().item() == 0.0 and stats["clip_frac"] == 1.0


# ---------------------------------------------------------------- end to end on a tiny model

def _tiny_policy(tmp_path):
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    from latent_debt.env import ACTIONS
    from latent_debt.finetune.train_grpo import Policy
    from latent_debt.text_wrapper import PROMPTS

    special = ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]
    bpe = Tokenizer(models.BPE())
    bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    bpe.decoder = decoders.ByteLevel()
    corpus = [PROMPTS["v1"]] + [f"ACTION: {a}" for a in ACTIONS] * 20
    bpe.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=400, special_tokens=special,
                                                        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=bpe, eos_token="<|im_end|>",
                                               pad_token="<|endoftext|>")
    tok.chat_template = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
                         "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
    cfg = transformers.Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64,
                                   num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                   max_position_embeddings=2048)
    torch.manual_seed(0)
    base = transformers.Qwen2ForCausalLM(cfg)
    lora = peft.LoraConfig(r=4, lora_alpha=8, target_modules="all-linear", task_type="CAUSAL_LM",
                           init_lora_weights=False)
    model = peft.get_peft_model(base, lora)
    adapter_dir = tmp_path / "sft"
    model.save_pretrained(adapter_dir)
    model.load_adapter(adapter_dir, adapter_name="ref", is_trainable=False)
    model.set_adapter("default")
    model.eval()
    return Policy(model, tok, "cpu", PROMPTS["v1"])


def test_logprobs_ignore_left_padding(tmp_path):
    policy = _tiny_policy(tmp_path)
    p_short, p_long = "<|im_start|>user\nhi<|im_end|>\n", "<|im_start|>user\n" + "Day 3 " * 30 + "<|im_end|>\n"
    with torch.no_grad():
        alone, m1 = policy.completion_logprobs([p_short], ["ACTION: refactor"])
        batched, m2 = policy.completion_logprobs([p_short, p_long], ["ACTION: refactor", "ACTION: hire"])
    n = int(m1[0].sum())
    assert torch.allclose(alone[0, -n:], batched[0, -n:], atol=1e-4)


def test_one_training_step_runs_and_moves_only_the_policy(tmp_path):
    from latent_debt.env import Config
    from latent_debt.finetune.train_grpo import rollout_group, train_step

    policy = _tiny_policy(tmp_path)
    ref_before = {n: p.clone() for n, p in policy.model.named_parameters() if ".ref." in n}
    pol_before = {n: p.clone() for n, p in policy.model.named_parameters() if ".default." in n}
    episodes = rollout_group(policy, seed=3000, group=4, temperature=1.0, explore=0.5,
                             config=Config(horizon=5), rng=random.Random(0))
    assert len(episodes) == 4 and all(len(ep["samples"]) == 5 for ep in episodes)
    assert len({ep["score"] for ep in episodes}) > 1, "random play should give different scores"
    params = [p for p in policy.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-2)
    info = train_step(policy, opt, episodes, days_per_episode=3, micro_batch=4,
                      clip_eps=0.2, beta=0.04, rng=random.Random(0))
    assert not info["skipped"] and info["samples"] == 12
    assert any(not torch.equal(p, pol_before[n]) for n, p in policy.model.named_parameters() if n in pol_before)
    assert all(torch.equal(p, ref_before[n]) for n, p in policy.model.named_parameters() if n in ref_before)
