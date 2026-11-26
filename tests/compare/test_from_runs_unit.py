"""`check-change from-runs --unit case|run`: what is paired.

Runs of one case share its task, so for a claim about new cases they are not independent pairs. Under a score
rule, from-runs compares cases when any case has more than one run on an arm: one pair per case, each arm's
mean score. Acceptance rows stay paired run by run. JSON and text both say which unit was used and why.
"""

from __future__ import annotations

import pytest


RULE = ("--rule", "score:q")


def _score(i: int, j: int, arm: str) -> float:
    base = ((i + j) % 4) / 4
    return min(1.0, base + 0.25) if arm == "candidate" and i % 2 == 0 else base


def score_rows(cases: int, runs: int, *, usd=lambda i, j, arm: 0.3, score=_score):
    """Score rows, `runs` per arm per case, paired `case<i>#<j>` as plugin eval's rows are."""
    from loopmath import harness_runs as HR

    rows = ([], [])
    for i in range(cases):
        for j in range(runs):
            for k, arm in enumerate(("base", "candidate")):
                s = score(i, j, arm)
                rows[k].append(HR.row(f"case{i}", id=f"{arm}-{i}-{j}", arm=arm, pair=f"case{i}#{j + 1}",
                                      outcome=None if s is None else {"name": "q", "score": s, "scale": "fraction"},
                                      cost={"usd": usd(i, j, arm)}, agent="codex", model="fixture",
                                      started_at="2026-10-18T12:00:00-07:00", ended_at="2026-10-18T12:01:00-07:00"))
    return rows


def test_cases_stay_apart_when_an_experiment_name_holds_a_slash():
    """Experiment `a/b` with task `c` and experiment `a` with task `b/c` are two cases, though their runs have
    valid pair keys. Harness-runs rows refuse a path as an experiment name; other records may hold one."""
    from loopmath import compare
    from loopmath.compare import Observation, units

    runs = ([], [])
    for exp, task, lift in (("a/b", "c", 0.5), ("a", "b/c", 0.0)):
        for j in range(2):
            for k, arm in enumerate(("base", "cand")):
                runs[k].append(Observation(task=task, arm=arm, outcome=0.25 + 0.25 * j + (lift if k else 0.0),
                                           usd=0.3, run=f"{arm}-{exp}-{j}", pair=f"r{j + 1}", experiment=exp,
                                           started_at=f"2026-10-18T12:0{j if exp == 'a' else 5 - j}:00-07:00",
                                           scale="fraction"))
    ub, uc = units.by_case(*runs, rule="score:q")
    assert [(u.experiment, u.task) for u in ub] == [("a", "b/c"), ("a/b", "c")]
    assert [u.outcome for u in ub] == pytest.approx([0.375, 0.375])
    assert [u.outcome for u in uc] == pytest.approx([0.375, 0.875])
    assert len({u.run for u in ub + uc}) == 4 and units.most_runs(*runs) == 2
    res = compare.paired(ub, uc, rule="score:q", lookahead=False, max_pairs=6)
    assert res.n_pairs == 2
    assert sorted((p["base"], p["cand"]) for p in res.pairs) == [
        ('case:["a", "b/c"]#base', 'case:["a", "b/c"]#cand'), ('case:["a/b", "c"]#base', 'case:["a/b", "c"]#cand')]
