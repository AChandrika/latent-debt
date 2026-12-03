"""Build a supervised fine-tuning dataset from the heuristic agent's decisions.

Each example is one day: the prompt is exactly what an LLM agent sees (system prompt plus
today's observation) and the target is the heuristic's action. Training seeds start at 1000,
so they never overlap with the evaluation seeds (0-99).

    python3 -m latent_debt.finetune.make_sft_data --seeds 100 --out data/sft_heuristic.jsonl
"""

from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

from ..agents import BASELINES
from ..env import LatentDebtEnv
from ..text_wrapper import PROMPTS, render

TRAIN_SEED_OFFSET = 1000


def build_examples(seeds: int, teacher: str = "heuristic", prompt: str = "v1") -> list[dict]:
    agent = BASELINES[teacher]
    system = PROMPTS[prompt]
    examples = []
    for i in range(seeds):
        seed = TRAIN_SEED_OFFSET + i
        env = LatentDebtEnv()
        obs = env.reset(seed)
        rng = random.Random(seed + 10_000)
        done = False
        while not done:
            action = agent(obs, rng)
            examples.append({
                "prompt": [{"role": "system", "content": system},
                           {"role": "user", "content": render(obs)}],
                "completion": [{"role": "assistant", "content": f"ACTION: {action}"}],
            })
            obs, _, done, _ = env.step(action)
    return examples


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=100, help="episodes to record (50 examples each)")
    p.add_argument("--teacher", default="heuristic", choices=sorted(BASELINES))
    p.add_argument("--prompt", default="v1", choices=sorted(PROMPTS))
    p.add_argument("--out", default="data/sft_heuristic.jsonl")
    args = p.parse_args()

    examples = build_examples(args.seeds, args.teacher, args.prompt)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")
    counts = collections.Counter(ex["completion"][0]["content"] for ex in examples)
    print(f"wrote {len(examples)} examples to {out}")
    for action, n in counts.most_common():
        print(f"  {action:<28} {n:>6}  ({n / len(examples):.0%})")


if __name__ == "__main__":
    main()
