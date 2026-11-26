"""Recorded configurations, the reference workflow, honest numbers and `choices` (spec 05
section 1, spec 02 section 2 `loopmath.recommend/2`).

The RQ1 journey: a user brings designed runs (an imported experiment), fits, and asks `recommend`. Every
recorded workflow is a candidate, the baseline is named honestly, the rescue is shown, the median
sits beside the mean, a score target's chance carries its range, and an agent can show `choices`
and ask one question.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from loopmath.recommend import engine, gain
from loopmath.recommend.engine import predict_with_medians
from loopmath.types import Candidate, Configuration, Setting
from loopmath.workflows.ids import config_id

from recommend_fakes import IR, PIR, SOLO, TASK, FakeBelief, Num, cfg, solo

USUAL = cfg(IR, implement="opus", review="astra")
GOAL = cfg(PIR, plan="opusx", implement="opus", review="astra")
CHEAP = solo("luna")
COSTLY = solo("opusx")
MID = solo("sol")
FABLE = solo("fable")
ALL = [USUAL, GOAL, CHEAP, COSTLY, MID, FABLE]
def make_belief() -> FakeBelief:
    nums = {USUAL.id: Num(0.80, 2.00, score=2350.0), GOAL.id: Num(0.90, 3.00, score=2500.0),
            CHEAP.id: Num(0.55, 0.40, score=1900.0), COSTLY.id: Num(0.85, 5.00, score=2450.0),
            MID.id: Num(0.70, 1.50, score=2250.0), FABLE.id: Num(0.62, 0.80, score=2100.0)}
    gains = {CHEAP.id: {"usd": 0.30, "success_pp": 0.0, "cost_pct": -30.0, "score": -40.0},
             COSTLY.id: {"usd": 1.00, "success_pp": 6.0, "cost_pct": 4.0, "score": 60.0},
             MID.id: {"usd": 0.40, "success_pp": 2.0, "cost_pct": -5.0, "score": 10.0}}
    return FakeBelief(nums, gains, {CHEAP.id: 0.3, COSTLY.id: 0.45, MID.id: 0.35})


@pytest.fixture
def env(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    state = {"belief": make_belief(), "recorded": None}
    monkeypatch.setenv("LOOPMATH_HOME", str(home))
    import loopmath.belief.state as bs
    import loopmath.workflows.candidates as wc
    import loopmath.workflows.format as wf

    def fake_candidates(task, usual, allowed, user=(), recorded=()):
        state["recorded"] = [r.id for r in recorded]
        rec_ids = {r.id for r in recorded}
        return ([(c, "catalog") for c in ALL if c.id != usual.id and c.id not in rec_ids]
                + [(r, "recorded") for r in recorded] + [(u, "user") for u in user])

    monkeypatch.setattr(bs, "load_latest", lambda h: state["belief"])
    monkeypatch.setattr(wc, "candidates", fake_candidates)
    monkeypatch.setattr(wf, "catalog", lambda: {"solo": SOLO, "implement_review": IR, "plan_implement_review": PIR})
    return home, state


ARGV = ["recommend", "--type", "feature", "--repo", "acme/app"]


def test_medians_come_from_the_belief_s_simulated_runs():
    """With the fit's draws the median is exact (basis "draws"); a fake belief falls back to the interval."""
    fake = make_belief()
    preds = fake.predict_many(TASK, [CHEAP, MID], rescue_usd=1.0)

    class DrawBelief:
        def _predict_many(self, task, configs, rule, rescue_usd):
            return [(p, {"run": SimpleNamespace(sim_usd=np.array([1.0, 2.0, 9.0]) * (i + 1))})
                    for i, p in enumerate(preds)]

    out, med = predict_with_medians(DrawBelief(), TASK, [CHEAP, MID], None, engine.Rescue("redo_usual", 1.0, 0.0))
    assert out == preds and med == {CHEAP.id: (2.0, "draws"), MID.id: (4.0, "draws")}
    out, med = predict_with_medians(fake, TASK, [CHEAP, MID], None, engine.Rescue("redo_usual", 1.0, 0.0))
    assert med == {} and [p.config for p in out] == [CHEAP.id, MID.id]


def test_the_look_ahead_pool_is_the_best_by_ell_plus_the_screened():
    configs = [Configuration(config_id(SOLO, s := {"implement": Setting("codex", "gpt-6-luna", f"e{i}")}), SOLO, s)
               for i in range(gain.POOL_SIZE + 30)]
    b = FakeBelief({c.id: Num(0.5 + i / 1000, 1.0 + i / 100) for i, c in enumerate(configs)})
    seen = []
    b.lookahead = lambda task, explore, goal, candidates, rule=None, rescue_usd=None: (
        seen.append(len(candidates)) or SimpleNamespace(gain_per_run={"usd": 0.0}, p_beats_goal=0.0))
    cands = [Candidate(c, "catalog", (), b.predict(TASK, c, rescue_usd=2.0)) for c in configs]
    gain.explore(b, TASK, cands[0], cands, rescue_usd=2.0, screen_size=5)
    assert seen and set(seen) == {gain.POOL_SIZE}


def test_labels_name_the_width_so_a_recorded_shape_and_its_width_edits_read_apart():
    from loopmath.types import Control, Piece, Workflow
    from loopmath.workflows.ids import make_config

    def best(width):
        wf = Workflow(id="best_of_n", version=1, title="Implementers", pieces=(Piece("implement", "implementer",
                      width=width),), artifacts=("patch",), edges=(("implement", "patch"),), control=Control())
        return make_config(wf, {"implement": Setting("codex", "gpt-5.6-sol", "xhigh")})

    three, two = best(3), best(2)
    assert engine.wide_label(three) == "best_of_n: 3 x gpt-5.6-sol/xhigh"
    assert engine.wide_label(best(1)) == best(1).label() == "best_of_n: gpt-5.6-sol/xhigh"
    assert engine.shown_labels([three, two]) == {three.id: "best_of_n: 3 x gpt-5.6-sol/xhigh",
                                                 two.id: "best_of_n: 2 x gpt-5.6-sol/xhigh"}
