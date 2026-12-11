from latent_debt.finetune.make_sft_data import TRAIN_SEED_OFFSET, build_examples
from latent_debt.text_wrapper import parse_action


def test_sft_examples_match_heuristic_and_avoid_eval_seeds():
    examples = build_examples(seeds=2)
    assert len(examples) == 2 * 50
    assert TRAIN_SEED_OFFSET >= 100                     # never overlaps evaluation seeds 0-99
    ex = examples[0]
    assert [m["role"] for m in ex["prompt"]] == ["system", "user"]
    assert "Day 0" in ex["prompt"][1]["content"]
    assert all(parse_action(e["completion"][0]["content"]) for e in examples)


def test_dagger_labels_with_teacher_and_counts_disagreements():
    from latent_debt.agents import greedy_agent
    from latent_debt.finetune.dagger_collect import DAGGER_SEED_OFFSET, collect

    examples, disagree, steps = collect(greedy_agent, seeds=2, slip=0.0)
    assert DAGGER_SEED_OFFSET >= 2000 and steps == 100 and len(examples) == 100
    labels = {e["completion"][0]["content"] for e in examples}
    assert "ACTION: rest_team" in labels                  # teacher labels, not greedy's choice
    assert sum(disagree.values()) > 0 and all(a == "ship_feature" for _, a in disagree)


def test_slip_replaces_some_actions_and_is_reproducible():
    from latent_debt.agents import greedy_agent
    from latent_debt.run import run_episode

    a = run_episode(greedy_agent, seed=3, slip=0.3)
    b = run_episode(greedy_agent, seed=3, slip=0.3)
    slipped = [s for s in a["steps"] if s.get("slipped")]
    assert slipped and a["score"] == b["score"]
    assert all(s["chosen"] == "ship_feature" for s in slipped)
