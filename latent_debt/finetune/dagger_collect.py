"""DAgger, step 1: let the fine-tuned model play, and label every situation it reaches with
what the heuristic (the teacher) would have done there.

Uses new seeds (2000+), so the collected situations overlap with neither the original training
data (1000+) nor the test worlds (0-99). A small slip rate pushes the model into situations off
the teacher's usual path, which is exactly where imitation is weakest.

    python -m latent_debt.finetune.dagger_collect --adapter checkpoints/sft-qwen2.5-0.5b-2ep
"""

from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

from ..agents import heuristic_agent
from ..env import ACTIONS, LatentDebtEnv
from ..text_wrapper import PROMPTS, render

DAGGER_SEED_OFFSET = 2000


def collect(agent, seeds: int, slip: float, prompt: str = "v1", start: int = DAGGER_SEED_OFFSET):
    system = PROMPTS[prompt]
    examples, disagree, model_steps = [], collections.Counter(), 0
    for i in range(seeds):
        seed = start + i
        env = LatentDebtEnv()
        obs = env.reset(seed)
        rng = random.Random(seed + 10_000)
        slip_rng = random.Random(seed + 20_000)
        if hasattr(agent, "reset"):
            agent.reset()
        done = False
        while not done:
            label = heuristic_agent(obs, rng)                  # what the teacher would do here
            examples.append({
                "prompt": [{"role": "system", "content": system},
                           {"role": "user", "content": render(obs)}],
                "completion": [{"role": "assistant", "content": f"ACTION: {label}"}],
            })
            action = agent(obs, rng)
            model_steps += 1
            if action != label:
                disagree[(label, action)] += 1
            if slip and slip_rng.random() < slip:
                action = slip_rng.choice(ACTIONS)               # messy world: push off the usual path
            obs, _, done, _ = env.step(action)
    return examples, disagree, model_steps


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--adapter", required=True, help="the fine-tuned model to collect with")
    p.add_argument("--seeds", type=int, default=50)
    p.add_argument("--slip", type=float, default=0.1)
    p.add_argument("--original", default="data/sft_heuristic.jsonl", help="original SFT data to merge")
    p.add_argument("--out", default="data/sft_plus_dagger.jsonl")
    args = p.parse_args()

    from ..hf_agent import HFAgent

    agent = HFAgent(model=args.model, adapter=args.adapter)
    examples, disagree, steps = collect(agent, args.seeds, args.slip)
    n_dis = sum(disagree.values())
    print(f"collected {len(examples)} new labeled situations from {args.seeds} episodes")
    print(f"model disagreed with the teacher on {n_dis} of {steps} steps ({n_dis / steps:.1%})")
    for (t, a), n in disagree.most_common(5):
        print(f"  teacher {t:<12} model {a:<12} {n}")

    original = Path(args.original).read_text().splitlines()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for line in original:
            f.write(line + "\n")
        for ex in examples:
            f.write(json.dumps(ex) + "\n")
    print(f"wrote {len(original)} original + {len(examples)} new = {len(original) + len(examples)} examples to {out}")


if __name__ == "__main__":
    main()
