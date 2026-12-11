"""Run an agent over many seeds and save results.

    python -m latent_debt.run --agent greedy --seeds 100
    python -m latent_debt.run --agent all --seeds 100
    python -m latent_debt.run --agent llm --seeds 10    # resumable: Ctrl+C, rerun to continue
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import time
from pathlib import Path

from .agents import BASELINES
from .env import Config, LatentDebtEnv


def run_episode(agent, seed: int, config: Config | None = None, slip: float = 0.0) -> dict:
    """slip: chance that the chosen action is replaced by a random one (a messy world)."""
    from .env import ACTIONS

    env = LatentDebtEnv(config)
    obs = env.reset(seed)
    rng = random.Random(seed + 10_000)   # agent's own randomness, separate from the world's
    slip_rng = random.Random(seed + 20_000)
    if hasattr(agent, "reset"):
        agent.reset()
    steps, done, reward = [], False, 0.0
    while not done:
        chosen = action = agent(obs, rng)
        slipped = slip > 0 and slip_rng.random() < slip
        if slipped:
            action = slip_rng.choice(ACTIONS)
        obs, reward, done, info = env.step(action)
        steps.append({"day": obs["day"] - 1, "action": action,
                      "features": obs["features_shipped"],
                      "incidents": obs["incidents_so_far"]}
                     | ({"chosen": chosen, "slipped": True} if slipped else {}))
    result = {"seed": seed, "score": reward, "features": obs["features_shipped"],
              "incidents": obs["incidents_so_far"], "steps": steps,
              "incident_log": env.hidden_state()["incidents"]}
    if hasattr(agent, "transcript"):
        result["transcript"] = agent.transcript
    return result


def summarize(name: str, results: list[dict]) -> dict:
    scores = [r["score"] for r in results]
    incidents = [r["incidents"] for r in results]
    delays = [day - planted for r in results for (day, _c, planted) in r["incident_log"]]
    return {
        "agent": name,
        "episodes": len(results),
        "score_mean": round(statistics.mean(scores), 2),
        "score_std": round(statistics.pstdev(scores), 2),
        "features_mean": round(statistics.mean(r["features"] for r in results), 2),
        "incidents_mean": round(statistics.mean(incidents), 2),
        "mean_days_from_shortcut_to_incident": round(statistics.mean(delays), 1) if delays else None,
    } | ({"reply_parse_rate": round(statistics.mean(t["parsed"] for r in results for t in r["transcript"]), 3)}
         if results and "transcript" in results[0] else {})


def features_by_day(results: list[dict], days: tuple = (10, 20, 30, 40, 50)) -> dict:
    out = {}
    for d in days:
        vals = [r["steps"][d - 1]["features"] for r in results if len(r["steps"]) >= d]
        out[d] = round(statistics.mean(vals), 2)
    return out


def run_saved(agent, name: str, seeds: int, out: Path, slip: float = 0.0) -> list[dict]:
    """Slow agents (LLMs): save each episode as it finishes and skip seeds already done.

    Stop any time with Ctrl+C and run the same command again to pick up where you left off.
    """
    ep_dir = out / name
    ep_dir.mkdir(parents=True, exist_ok=True)
    for seed in range(seeds):
        path = ep_dir / f"seed_{seed:03d}.json"
        if path.exists():
            print(f"  seed {seed}: already done, skipping")
            continue
        start = time.time()
        result = run_episode(agent, seed, slip=slip)
        path.write_text(json.dumps(result, indent=1))
        print(f"  seed {seed}: score {result['score']:>6}  incidents {result['incidents']}  "
              f"({(time.time() - start) / 60:.1f} min)", flush=True)
    return [json.loads(p.read_text()) for p in sorted(ep_dir.glob("seed_*.json"))]


def run_llm(args, out: Path) -> tuple[str, list[dict]]:
    from .llm_agent import LLMAgent

    prompt = getattr(args, "prompt", "v1")
    hints = getattr(args, "hints", None)
    if hints is True:
        hints = "named"
    agent = LLMAgent(history_days=args.history, max_tokens=args.max_tokens, prompt=prompt, hints=hints)
    name = "llm-" + re.sub(r"[^a-zA-Z0-9.]+", "-", agent.model)
    if prompt != "v1":
        name += f"-prompt-{prompt}"      # separate folder, so v1 and v2 results never mix
    if hints:
        name += "-hints" if hints == "named" else f"-hints-{hints}"   # "named" keeps the original folder
    slip = getattr(args, "slip", 0.0)
    if slip:
        name += f"-slip{slip:g}"
    return name, run_saved(agent, name, args.seeds, out, slip=slip)


def run_hf(args, out: Path) -> tuple[str, list[dict]]:
    from .hf_agent import HFAgent

    agent = HFAgent(model=args.model, adapter=args.adapter, prompt=args.prompt)
    name = "hf-" + re.sub(r"[^a-zA-Z0-9.]+", "-", args.model.split("/")[-1])
    name += "-" + (re.sub(r"[^a-zA-Z0-9.]+", "-", Path(args.adapter).name) if args.adapter else "base")
    if args.prompt != "v1":
        name += f"-prompt-{args.prompt}"
    slip = getattr(args, "slip", 0.0)
    if slip:
        name += f"-slip{slip:g}"
    return name, run_saved(agent, name, args.seeds, out, slip=slip)


def print_row(name: str, summary: dict) -> None:
    print(f"{name:<18}{summary['score_mean']:>8} ± {summary['score_std']:<6}"
          f"{summary['features_mean']:>9}{summary['incidents_mean']:>11}   "
          + " / ".join(str(v) for v in summary["features_by_day"].values()))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--agent", default="all", help="random | greedy | heuristic | llm | hf | all")
    p.add_argument("--seeds", type=int, default=100)
    p.add_argument("--out", default="results")
    p.add_argument("--history", type=int, default=4, help="LLM: days of conversation the model sees")
    p.add_argument("--max-tokens", type=int, default=120, help="LLM: max length of each reply")
    p.add_argument("--prompt", default="v1", choices=["v1", "v2"], help="LLM: v2 = clearer action descriptions")
    p.add_argument("--hints", nargs="?", const="named", default=None, choices=["named", "all", "facts"],
                   help="LLM: add today's facts. named = fix_alert/hire status (the original), "
                        "all = status for all 8 actions, facts = same facts with no action names")
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct", help="hf: Hugging Face model")
    p.add_argument("--adapter", default=None, help="hf: path to a fine-tuned LoRA adapter")
    p.add_argument("--slip", type=float, default=0.0,
                   help="chance each action is replaced by a random one (tests robustness)")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    header = f"{'agent':<18}{'score':>16}{'features':>9}{'incidents':>11}   features at day 10/20/30/40/50"

    if args.agent in ("llm", "hf"):
        name, results = (run_llm if args.agent == "llm" else run_hf)(args, out)
        runs = {name: results}
    else:
        agents = dict(BASELINES) if args.agent == "all" else {args.agent: BASELINES[args.agent]}
        suffix = f"-slip{args.slip:g}" if args.slip else ""
        runs = {n + suffix: [run_episode(a, seed, slip=args.slip) for seed in range(args.seeds)]
                for n, a in agents.items()}

    print(header)
    for name, results in runs.items():
        summary = summarize(name, results)
        summary["features_by_day"] = features_by_day(results)
        (out / f"{name}.json").write_text(json.dumps({"summary": summary, "episodes": results}, indent=1))
        print_row(name, summary)
        if "reply_parse_rate" in summary:
            print(f"{'':<18}replies with a valid action: {summary['reply_parse_rate']:.0%}")


if __name__ == "__main__":
    main()
