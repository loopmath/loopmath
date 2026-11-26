"""0.3.1: a check that stops before the evidence decides does not read as a rejection.

At the cap, with the budget spent or under one pair, or with the next pair worth less than its price, the check
keeps the base without a decision. The text says `not decided` and names the flag that goes on (`--n` or
`--tasks` for a check, `--max-pairs` for `from-runs`); `--json` keeps `verdict: reject` for existing scripts and
adds `comparison.decided`, true only when P(better) decided.
"""

from __future__ import annotations

from loopmath.compare import Observation, paired


def _arms(n: int, usd_b: float = 0.5, usd_c: float = 0.5, ok_c: bool = True):
    base = [Observation(f"t{i}", "base", True, usd_b, run=f"b{i}") for i in range(n)]
    cand = [Observation(f"t{i}", "cand", ok_c, usd_c, run=f"c{i}") for i in range(n)]
    return base, cand


def test_a_cap_stop_is_not_decided():
    c = paired(*_arms(2), rule="tests", max_pairs=2, seed=1)
    assert (c.verdict, c.stop, c.decided) == ("reject", "cap", False)
    cap = [r for r in c.reasons if r.startswith("the cap of 2 pairs is reached")][0]
    assert "keep the base, undecided" in cap and "max_pairs" not in cap
    assert c.to_dict()["decided"] is False


def test_a_decision_on_the_evidence_is_decided():
    adopt = paired(*_arms(12, usd_c=0.2), rule="tests", max_pairs=24, seed=1)
    assert (adopt.verdict, adopt.stop, adopt.decided) == ("adopt", "decided", True)
    reject = paired(*_arms(12, ok_c=False), rule="tests", max_pairs=24, seed=1)
    assert (reject.verdict, reject.stop, reject.decided) == ("reject", "decided", True)
    more = paired(*_arms(1), rule="tests", max_pairs=24, seed=1, lookahead=False)
    assert (more.verdict, more.stop, more.decided) == ("more", None, False)
