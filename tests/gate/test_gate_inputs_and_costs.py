"""`loopmath gate` on real compare: input errors, unknown costs, mixed score directions and how the decision
reads. No evidence is an input error, never a replicate; an unknown cost is never a reason to reject."""

from __future__ import annotations

import importlib.util
import json

import pytest

from tests.store.store_helpers import finished_doc

needs_compare = pytest.mark.skipif(
    importlib.util.find_spec("loopmath.compare") is None,
    reason="loopmath.compare is not in this tree yet",
)
pytestmark = needs_compare

try:
    from loopmath.harness_record import EXT_KEY
except ImportError:  # the harness record module is not merged on this branch yet
    EXT_KEY = "dev.loopmath.harness"

ROWS = "loopmath.harness-runs/0.1"
BASE = "sha256:" + "a1" * 32
CAND = "sha256:" + "a2" * 32
GOOD = ((50.0, 60.0), (52.0, 61.0), (51.0, 59.0), (50.0, 62.0), (51.0, 60.0), (52.0, 61.0))


def _r(arm, j, score=None, *, usd=0.5, accepted=None, better=None, task="t1", name="judge"):
    out = {"accepted": accepted} if accepted is not None else {"name": name, "score": score}
    if better:
        out["better"] = better
    row = {"schema": ROWS, "id": f"{arm}-{task}-{j}", "task_id": task, "arm": arm, "experiment": "exp-1",
           "pair": f"{task}#{j}", "outcome": out, "started_at": f"2026-10-18T10:{j:02d}:00-07:00",
           "harness": {"schema": "loopmath.harness/0.1", "digest": BASE if arm == "base" else CAND,
                       "source": "hand", "factors": []}}
    if usd is not None:
        row["cost"] = {"usd": usd}
    return row


def _pairs(scores=GOOD, **kw):
    rows = []
    for j, (b, c) in enumerate(scores, 1):
        rows += [_r("base", j, b, **kw), _r("candidate", j, c, **kw)]
    return rows


def _file(tmp_path, rows, name="runs.jsonl"):
    p = tmp_path / name
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


# ---------------------------------------------------------------- no evidence is an input error


def test_decide_with_no_runs_still_starts_the_loop():
    from loopmath.gate import GatePolicy, decide

    def never(*a, **kw):
        raise AssertionError("compare is not asked with no runs")

    d = decide([], [], GatePolicy(), compare=never)
    assert d.action == "replicate" and d.n_more == 1
    d = decide([], [], GatePolicy(budget_usd=0), compare=never)  # a zero budget buys nothing: keep the base
    assert d.action == "reject" and d.stop == "budget"
    assert any("the budget is $0" in r for r in d.reasons)


# ---------------------------------------------------------------- an unknown cost


def test_an_unknown_cost_without_a_flag_never_rejects_in_decide():
    from loopmath.gate import GatePolicy, decide

    for rule, rows in (("score:judge", _pairs(GOOD[:3], usd=None)),
                       ("accept", [_r(a, j, accepted=a == "candidate", usd=None)
                                   for j in (1, 2, 3) for a in ("base", "candidate")])):
        d = decide([r for r in rows if r["arm"] == "base"], [r for r in rows if r["arm"] != "base"],
                   GatePolicy(rule=rule))
        assert d.action != "reject", (rule, d.reasons)
        assert d.stop not in ("cost", "value", "budget")


# ---------------------------------------------------------------- mixed score directions


def _mixed(tmp_path):
    rows = []
    for j in (1, 2, 3, 4):
        rows += [_r("base", j, 0.5, better="higher"), _r("candidate", j, 0.3, better="lower")]
    return rows
