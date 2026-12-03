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
