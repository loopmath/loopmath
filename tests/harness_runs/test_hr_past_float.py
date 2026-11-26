"""A harness-runs row whose score or dollars are an integer no float holds: `check_row` names the member, "an integer
past what a float holds", at each place it reads a number (a row's `outcome.score`, a flow row's
`outcome.judges[i].score`, `cost.usd` and `cost.partial_usd` of the row and of each stage), of either sign, with or
without a flow. So `flow record --rows` and `adapt harness-runs` refuse the row by name and write nothing. An integer
a float holds, `int(sys.float_info.max) + 1` too (it rounds to the largest float), reads as before."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from loopmath.harness_runs import rows as HRrows
from loopmath.store import fitjob

TOP = int(sys.float_info.max) + 1  # past the largest float, yet `float` rounds it to that float
EDGE = 2**1024 - 2**970  # the least integer `float` cannot convert
HELD = {"10**308": 10**308, "1e308": 1e308, "max+1": TOP}
# Each place `check_row` reads a number, and whether a row with no flow reaches it (`_check_judges` reads the judges
# of a row that names a flow only).
SITES = {"outcome.score": True, "outcome.judges.0.score": False, "cost.usd": True, "cost.partial_usd": True,
         "stages.0.cost.usd": True, "stages.0.cost.partial_usd": True}
CASES = [(site, flow) for site, no_flow in SITES.items() for flow in ((True, False) if no_flow else (True,))]
IDS = [f"{site}-{'flow' if flow else 'no-flow'}" for site, flow in CASES]


@pytest.fixture(autouse=True)
def fits(monkeypatch):
    calls: list[Path] = []
    monkeypatch.setattr(fitjob, "spawn_fit", lambda home, **kw: calls.append(Path(home)) or {"started": True, "pid": 0})
    return calls


def _tree(root: Path) -> dict[str, bytes]:
    if not root.exists():
        return {}
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*"))
            if p.is_file() and p.name != "lock"}


def test_the_least_integer_no_float_holds_is_past_it_of_either_sign():
    for sign in (1, -1):
        assert HRrows._past_float(sign * EDGE) and not HRrows._number(sign * EDGE)
        assert not HRrows._past_float(sign * (EDGE - 1)) and HRrows._number(sign * (EDGE - 1))
        assert not HRrows._past_float(sign * TOP) and HRrows._number(sign * TOP)
    for value in (True, 1.5, float("inf"), "1", None):
        assert not HRrows._past_float(value)
