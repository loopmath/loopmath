"""0.2.4 recommend fixes: the usual is the user's habit and does not switch after one run, small
costs follow the one rule, and the text keeps its summary and rec id when the lines run over. The store, fit and candidates are test_recommend_recorded's fakes."""

from __future__ import annotations

import json

import pytest

from loopmath.recommend import storeread
from loopmath.recommend.message import usd
from loopmath.views.common import fmt_usd, small_usd


from recommend_fakes import IR, MODELS, PIR, cfg, solo
from test_recommend_recorded import ARGV, CHEAP, GOAL, MID, env  # noqa: F401 (env is a fixture)

# more catalog workflows than the recorded fakes, so there are 5 alternatives and a full curve
EXTRA = ([solo(m) for m in ("opus", "astra")]
         + [cfg(IR, implement=a, review=b) for a in MODELS for b in ("astra", "sol", "luna")]
         + [cfg(PIR, plan=a, implement=b, review="astra") for a in ("opus", "sol") for b in ("luna", "sol", "fable")])


@pytest.mark.parametrize("source,habit", [("habit", True), ("usual", True), (None, True), ("", True),
                                          ("alternative", False), ("exploration", False), ("user_edit", False),
                                          ("designed", False)])
def test_which_sources_are_habit(tmp_path, source, habit):
    home = tmp_path / "home"
    (home / "runs").mkdir(parents=True)
    row = {"run": "run_1", "task_type": "feature", "repo": "acme/app", "config": GOAL.id, "source": source,
           "started_at": storeread.iso(storeread.now_local()), "state": "finished"}
    (home / "runs" / "index.jsonl").write_text(json.dumps(row) + "\n")
    assert storeread.is_habit(row) is habit
    assert storeread.usual_from_history(home, "feature", "acme/app") == ((GOAL.id, "repo") if habit else (None, None))


@pytest.mark.parametrize("value,text", [(0, "$0"), (0.0016, "$0.002"), (0.004, "$0.004"), (0.00004, "$0.00004"),
                                        (0.0096, "$0.01"), (0.01, "$0.01"), (0.5, "$0.50"), (12.5, "$12.50"),
                                        (-0.003, "-$0.003"), (-2.5, "-$2.50"), (1234.5, "$1,234.50")])
def test_the_small_cost_rule_in_the_recommend_text(value, text):
    assert usd(value) == text
    assert "under" not in usd(value) and (value == 0 or usd(value) != "$0.00")


def test_the_small_cost_rule_on_the_pages():
    assert fmt_usd(0) == "$0" and fmt_usd(0.0016) == "$0.002" and fmt_usd(0.05) == "$0.05" and fmt_usd(2.5) == "$2.50"
    assert small_usd(0.00123) == "$0.001" and small_usd(0.0099) == "$0.01"
