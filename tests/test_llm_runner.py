"""Checks the LLM runner end to end with a fake model, so no server or API key is needed."""

import sys
import types
from argparse import Namespace


class _FakeCompletions:
    def create(self, model, messages, temperature, max_tokens):
        assert max_tokens == 50
        day = messages[-1]["content"].split()[1]
        action = "refactor" if int(day) % 5 == 0 else "ship_feature"
        msg = types.SimpleNamespace(content=f"Plan: ship, refactor every 5 days.\nACTION: {action}")
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])


class _FakeOpenAI:
    def __init__(self, base_url=None, api_key=None):
        self.chat = types.SimpleNamespace(completions=_FakeCompletions())


def test_llm_run_saves_each_episode_and_resumes(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=_FakeOpenAI))
    monkeypatch.setenv("LLM_MODEL", "fake:1b")
    from latent_debt.run import run_llm

    args = Namespace(seeds=2, history=4, max_tokens=50)
    name, results = run_llm(args, tmp_path)
    assert name == "llm-fake-1b"
    assert len(results) == 2 and len(list((tmp_path / name).glob("seed_*.json"))) == 2
    assert all(t["parsed"] for t in results[0]["transcript"])

    # running again with more seeds skips the finished ones
    args.seeds = 3
    _, results = run_llm(args, tmp_path)
    assert len(results) == 3
    assert capsys.readouterr().out.count("already done") == 2


def test_prompt_v2_changes_only_the_action_descriptions(tmp_path, monkeypatch):
    from latent_debt.text_wrapper import PROMPTS

    v1, v2 = PROMPTS["v1"], PROMPTS["v2"]
    assert v1 != v2 and "does NOTHING" in v2 and "HIGHER numbers mean WORSE" in v2
    assert v1.split("Available actions")[0] == v2.split("Available actions")[0]   # same task framing
    assert v1.endswith(v2[-80:])                                                    # same reply format

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=_FakeOpenAI))
    monkeypatch.setenv("LLM_MODEL", "fake:1b")
    from latent_debt.run import run_llm

    name, _ = run_llm(Namespace(seeds=1, history=4, max_tokens=50, prompt="v2"), tmp_path)
    assert name == "llm-fake-1b-prompt-v2"


def test_hints_flag_validity_only(tmp_path, monkeypatch):
    from latent_debt.env import LatentDebtEnv
    from latent_debt.text_wrapper import render

    obs = LatentDebtEnv().reset(seed=0)
    assert "Action notes" not in render(obs)
    with_hints = render(obs, hints=True)
    assert "fix_alert: NO EFFECT today" in with_hints       # no alerts on day 0
    assert "hire: possible" in with_hints                   # budget starts at 100

    obs["open_alerts"] = {"api": 0, "database": 2, "frontend": 1}
    obs["budget"] = 10
    text = render(obs, hints=True)
    assert "1 of 3 open alerts (in database)" in text and "hire: NO EFFECT" in text

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=_FakeOpenAI))
    monkeypatch.setenv("LLM_MODEL", "fake:1b")
    from latent_debt.run import run_llm

    name, _ = run_llm(Namespace(seeds=1, history=4, max_tokens=50, prompt="v2", hints=True), tmp_path)
    assert name == "llm-fake-1b-prompt-v2-hints"


def test_hint_styles_for_naming_experiment(tmp_path, monkeypatch):
    from latent_debt.env import ACTIONS, LatentDebtEnv
    from latent_debt.text_wrapper import render

    obs = LatentDebtEnv().reset(seed=0)
    facts = render(obs, hints="facts").split("Today's facts:")[1]
    assert not any(a in facts for a in ACTIONS)            # no action names at all
    assert "no alerts to resolve" in facts and "(affordable)" in facts
    every = render(obs, hints="all").split("Action notes for today:")[1]
    assert all(a in every for a in ACTIONS)                # every action named once
    assert render(obs, hints=True) == render(obs, hints="named")

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=_FakeOpenAI))
    monkeypatch.setenv("LLM_MODEL", "fake:1b")
    from latent_debt.run import run_llm

    for style, suffix in [("named", "-hints"), ("all", "-hints-all"), ("facts", "-hints-facts")]:
        name, _ = run_llm(Namespace(seeds=1, history=4, max_tokens=50, prompt="v2", hints=style), tmp_path)
        assert name == f"llm-fake-1b-prompt-v2{suffix}"
