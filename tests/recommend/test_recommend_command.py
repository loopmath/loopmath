"""`loopmath recommend` end to end through the CLI: a fake fit and candidate generator pin the numbers;
the store, the workflows module's workflow files and the plans view are the real ones."""

from __future__ import annotations

import pathlib

import pytest


from recommend_fakes import IR, PIR, SOLO, TASK, FakeBelief, Num, cfg, solo

FIX = pathlib.Path(__file__).resolve().parents[1] / "fixtures" / "v0_1"

USUAL = cfg(IR, implement="opus", review="astra")
BASE = "No usual workflow; reference: the default workflow ("  # the text's baseline line without a habit
GOAL = cfg(PIR, plan="opusx", implement="opus", review="astra")
CHEAP = solo("luna")
COSTLY = solo("opusx")
MID = solo("sol")
FABLE = solo("fable")
ALL = [USUAL, GOAL, CHEAP, COSTLY, MID, FABLE]


def make_belief(**kw) -> FakeBelief:
    nums = {USUAL.id: Num(0.80, 2.00, score=2350.0), GOAL.id: Num(0.90, 3.00, score=2500.0),
            CHEAP.id: Num(0.55, 0.40, score=1900.0), COSTLY.id: Num(0.85, 5.00, score=2450.0),
            MID.id: Num(0.70, 1.50, score=2250.0), FABLE.id: Num(0.62, 0.80, score=2100.0)}
    gains = {CHEAP.id: {"usd": 0.30, "success_pp": 0.0, "cost_pct": -30.0, "score": -40.0},
             COSTLY.id: {"usd": 1.00, "success_pp": 6.0, "cost_pct": 4.0, "score": 60.0},
             MID.id: {"usd": 0.40, "success_pp": 2.0, "cost_pct": -5.0, "score": 10.0}}
    beats = {CHEAP.id: 0.3, COSTLY.id: 0.45, MID.id: 0.35}
    return FakeBelief(nums, gains, beats, **kw)


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A store home, a fake fit, a fake candidate generator and catalog."""
    home = tmp_path / "home"
    home.mkdir()
    state = {"belief": make_belief()}
    monkeypatch.setenv("LOOPMATH_HOME", str(home))
    import loopmath.belief.state as bs
    import loopmath.workflows.candidates as wc
    import loopmath.workflows.format as wf

    monkeypatch.setattr(bs, "load_latest", lambda h: state["belief"])
    monkeypatch.setattr(wc, "candidates",
                        lambda task, usual, allowed, user=(): [(c, "catalog") for c in ALL if c.id != usual.id]
                        + [(u, "user") for u in user])
    monkeypatch.setattr(wf, "catalog", lambda: {"solo": SOLO, "implement_review": IR, "plan_implement_review": PIR})
    return home, state


def conf_with(tmp_path, text: str):
    from loopmath.recommend.storeread import Conf

    home = tmp_path / "h"
    home.mkdir(exist_ok=True)
    (home / "config.toml").write_text(text)
    return Conf.load(home)


def test_allowed_settings_pass_the_configured_harnesses_in_the_workflows_shape(tmp_path):
    from loopmath.recommend.commands import allowed_settings

    conf = conf_with(tmp_path, 'models = { allowed = ["claude-opus-5-5", "gpt-6-astra"] }\n'
                               '[harnesses]\n"gpt-6-astra" = "custom-harness"\n')
    a = allowed_settings(conf, None)
    assert a == {"models": ["claude-opus-5-5", "gpt-6-astra"], "harnesses": {"gpt-6-astra": "custom-harness"}}
    assert "harness" not in a
    conf = conf_with(tmp_path, 'harnesses = ["codex"]\n')
    assert allowed_settings(conf, ["gpt-6-astra"]) == {"models": ["gpt-6-astra"], "harnesses": ["codex"]}
    assert allowed_settings(conf_with(tmp_path, ""), None) == {"models": []}


def test_a_harness_override_reaches_the_candidate_generator(tmp_path):
    """Against the workflows module's real candidate generator."""
    from loopmath.recommend.commands import allowed_settings
    from loopmath.workflows import candidates as wc

    conf = conf_with(tmp_path, 'models = { allowed = ["claude-opus-5-5", "gpt-6-astra"] }\n'
                               '[harnesses]\n"gpt-6-astra" = "custom-harness"\n')
    allowed = allowed_settings(conf, None)
    assert wc.allowed_from(allowed).harness_of["gpt-6-astra"] == "custom-harness"
    usual = cfg(IR, implement="opus", review="astra")
    pairs = wc.candidates(TASK, usual=usual, allowed=allowed)
    astra = [s for c, origin in pairs if origin == "catalog" for s in c.settings.values() if s.model == "gpt-6-astra"]
    assert astra and all(s.harness == "custom-harness" for s in astra)
