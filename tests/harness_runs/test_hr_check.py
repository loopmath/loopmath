"""`harness_runs.check_log`: the rules several rows of one run log must meet together, and each arm's summary
(spec/harness-runs.md section 5)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from loopmath import harness_runs as HR

EXAMPLES = Path(__file__).resolve().parents[2] / "spec" / "examples" / "harness-runs"
DIGEST_A, DIGEST_B = "sha256:" + "a" * 64, "sha256:" + "b" * 64


def _record(digest: str) -> dict:
    return {"schema": "loopmath.harness/0.1", "digest": digest, "factors": [], "layouts": []}


def _row(task: str = "t1", arm: str | None = "base", **over) -> dict:
    row = {"schema": HR.SCHEMA, "task_id": task, "tool": {"name": "runner", "run_id": f"r{next(_COUNT)}"}}
    if arm is not None:
        row["arm"] = arm
    row.update(over)
    assert HR.check_row(row) == [], HR.check_row(row)  # every row here is one `read` would accept
    return row


def _counter():
    n = 0
    while True:
        n += 1
        yield n


_COUNT = _counter()


def _only_arm(rows: list[dict]) -> dict:
    report = HR.check_log(rows)
    assert report["problems"] == [] and len(report["arms"]) == 1, report
    return report["arms"][0]


def test_an_empty_log_has_no_problem_and_no_arm():
    assert HR.check_log([]) == {"rows": 0, "problems": [], "arms": []}


@pytest.mark.parametrize("name", ["auto-research-loop", "plugin-evals", "hand-ab"])
def test_the_worked_examples_have_no_problem(name):
    rows = HR.read(EXAMPLES / f"{name}.jsonl")
    report = HR.check_log(rows)
    assert report["problems"] == [] and report["rows"] == len(rows)
    assert sum(arm["runs"] for arm in report["arms"]) == len(rows)


# ---------------------------------------------------------------- problems, each naming its rows
def test_two_rows_with_one_row_id_are_named():
    rows = [_row(id="run-7"), _row("t2"), _row(id="run-7")]
    assert HR.check_log(rows)["problems"] == [
        "rows 1 and 3: the same row id, 'run-7'; a run is written once, as one row"]


def test_the_same_row_written_twice_is_one_row_id():
    row = {"schema": HR.SCHEMA, "task_id": "t1", "arm": "base"}  # no id and no tool run id: the id is a hash
    problems = HR.check_log([row, dict(row)])["problems"]
    assert len(problems) == 1 and problems[0].startswith("rows 1 and 2: the same row id, 'sha256:")


def test_one_tool_run_id_in_two_experiments_is_two_rows():
    tool = {"name": "runner", "run_id": "r1"}
    rows = [_row(tool=tool, experiment="e1"), _row(tool=tool, experiment="e2")]
    assert HR.check_log(rows)["problems"] == []


def test_an_arm_with_two_harness_digests_is_named():
    rows = [_row(harness=_record(DIGEST_A)), _row("t2", harness=_record(DIGEST_A)), _row("t3", harness=_record(DIGEST_B)),
            _row(arm="cand", harness=_record(DIGEST_B))]
    assert HR.check_log(rows)["problems"] == [
        f"arm 'base': 2 harness identities, {DIGEST_A!r} (rows 1 and 2), {DIGEST_B!r} (row 3); "
        "an arm is one config and keeps one harness"]


def test_an_arm_with_two_harness_strings_is_named_with_its_experiment():
    rows = [_row(experiment="e1", harness="trees/a"), _row(experiment="e1", harness="trees/b")]
    assert HR.check_log(rows)["problems"] == [
        "arm 'base' of experiment 'e1': 2 harness identities, 'trees/a' (row 1), 'trees/b' (row 2); "
        "an arm is one config and keeps one harness"]


def test_a_record_and_a_string_are_two_identities():
    problems = HR.check_log([_row(harness=_record(DIGEST_A)), _row(harness=DIGEST_A + "/tree")])["problems"]
    assert len(problems) == 1 and "2 harness identities" in problems[0]


def test_an_arm_that_states_its_harness_on_only_some_rows_is_named():
    rows = [_row(harness="trees/a"), _row("t2"), _row("t3", harness="trees/a"), _row("t4", harness=None)]
    assert HR.check_log(rows)["problems"] == [
        "arm 'base': harness 'trees/a' (rows 1 and 3) and none on rows 2 and 4; "
        "an arm states its harness on every row or on none"]


def test_one_arm_name_in_two_experiments_is_two_arms():
    rows = [_row(experiment="e1", harness="trees/a"), _row(experiment="e2", harness="trees/b"), _row(harness="trees/c")]
    report = HR.check_log(rows)
    assert report["problems"] == []
    assert [(a["experiment"], a["harness"]) for a in report["arms"]] == [("e1", "trees/a"), ("e2", "trees/b"),
                                                                        (None, "trees/c")]


def test_rows_without_an_arm_may_differ_in_harness():
    assert HR.check_log([_row(arm=None, harness="trees/a"), _row(arm=None, harness="trees/b"),
                         _row(arm=None)])["problems"] == []


def test_two_rows_of_one_arm_on_one_pair_are_named():
    rows = [_row(pair="t1#1"), _row(arm="cand", pair="t1#1"), _row(pair="t1#1"), _row(pair="t1#2")]
    assert HR.check_log(rows)["problems"] == [
        "rows 1 and 3: arm 'base' 2 times on pair 't1#1'; a pair holds one run of each arm"]


def test_one_pair_key_in_two_experiments_is_two_pairs():
    rows = [_row(pair="t1#1", experiment="e1"), _row(pair="t1#1", experiment="e2"), _row(pair="t1#1")]
    assert HR.check_log(rows)["problems"] == []


def test_one_pair_key_on_two_tasks_is_named():
    rows = [_row("t1", pair="p1", experiment="e1"), _row("t2", arm="cand", pair="p1", experiment="e1"),
            _row("t1", arm="other", pair="p1", experiment="e1")]
    assert HR.check_log(rows)["problems"] == [
        "pair 'p1' of experiment 'e1': on 2 tasks, 't1' (rows 1 and 3), 't2' (row 2); a pair is one task"]


def test_a_problem_with_many_rows_lists_the_first_five():
    rows = [_row(harness="trees/a")] + [_row(f"t{n}") for n in range(8)]
    assert "and none on rows 2, 3, 4, 5, 6 and 3 more;" in HR.check_log(rows)["problems"][0]


def test_every_problem_of_a_log_is_given():
    rows = [_row(id="x", pair="p1", harness="trees/a"), _row("t2", id="x", pair="p1", harness="trees/b")]
    problems = HR.check_log(rows)["problems"]
    assert [p.split(":")[0] for p in problems] == ["rows 1 and 2", "arm 'base'", "rows 1 and 2", "pair 'p1'"]


# ---------------------------------------------------------------- the summary, a test per figure
def test_arms_come_per_experiment_and_arm_in_the_order_they_appear():
    rows = [_row(arm="cand", experiment="e2"), _row(experiment="e1"), _row(arm="cand", experiment="e2"), _row(arm=None)]
    arms = HR.check_log(rows)["arms"]
    assert [(a["experiment"], a["arm"], a["runs"]) for a in arms] == [("e2", "cand", 2), ("e1", "base", 1),
                                                                     (None, None, 1)]
    assert list(arms[0]) == ["experiment", "arm", "runs", "failed", "scored", "failed_unscored", "priced",
                             "mean_usd", "harness", "spread", "repeated_tasks"]


def test_failed_counts_the_runs_that_did_not_finish():
    arm = _only_arm([_row(status="failed"), _row(status="done"), _row()])
    assert (arm["runs"], arm["failed"]) == (3, 1)


def test_scored_counts_a_score_or_a_verdict_and_never_a_null_score():
    arm = _only_arm([_row(outcome={"score": 0.5}), _row(outcome={"accepted": False}), _row(outcome={"score": 0}),
                     _row(outcome={"score": None}), _row(outcome=None), _row()])
    assert arm["scored"] == 3


def test_a_row_naming_a_flow_is_scored_by_a_judges_score():
    flow = {"id": "review", "version": 1}
    stages = [{"role": "worker"}]
    arm = _only_arm([_row(flow=flow, stages=stages, outcome={"judges": [{"id": "j1", "score": 0.5}]}),
                     _row(flow=flow, stages=stages, outcome={"judges": [{"id": "j1", "score": None}]})])
    assert arm["scored"] == 1 and arm["spread"] is None


def test_failed_unscored_is_the_failed_runs_with_no_score():
    arm = _only_arm([_row(status="failed", outcome={"score": 0}),   # the config's failure: the floor
                     _row(status="failed"),                         # an outage: unscored
                     _row(status="failed", outcome={"score": None}), _row()])
    assert (arm["failed"], arm["failed_unscored"]) == (3, 2)


def test_priced_counts_complete_dollars_and_an_unknown_cost_is_never_zero():
    arm = _only_arm([_row(cost={"usd": 0.25}), _row(cost={"usd": 0.75, "complete": True}), _row(cost={"usd": 0}),
                     _row(cost={"complete": False, "partial_usd": 9.0}), _row(cost={"usd": None}), _row(cost=None),
                     _row()])
    assert arm["priced"] == 3 and arm["mean_usd"] == pytest.approx(1 / 3)


def test_mean_usd_is_null_when_no_run_is_priced():
    arm = _only_arm([_row(cost={"complete": False, "partial_usd": 1.0}), _row()])
    assert (arm["priced"], arm["mean_usd"]) == (0, None)


def test_harness_is_the_arms_one_identity_a_digest_or_a_string_or_null():
    assert _only_arm([_row(harness=_record(DIGEST_A)), _row(harness=_record(DIGEST_A))])["harness"] == DIGEST_A
    assert _only_arm([_row(harness="trees/a")])["harness"] == "trees/a"
    assert _only_arm([_row(), _row(harness=None)])["harness"] is None
    report = HR.check_log([_row(harness="trees/a"), _row(harness="trees/b")])
    assert report["problems"] and report["arms"][0]["harness"] is None


def test_spread_is_the_scores_pooled_deviation_within_tasks_run_twice_or_more():
    scores = {"t1": [0.5, 0.75], "t2": [1.0, 2.0, 6.0], "t3": [4.0]}
    arm = _only_arm([_row(task, outcome={"score": s}) for task, values in scores.items() for s in values])
    squares = (0.125 ** 2) * 2 + (4 + 1 + 9)  # about each task's own mean: 0.625, and 3.0
    assert arm["spread"] == pytest.approx(math.sqrt(squares / (5 - 2))) and arm["repeated_tasks"] == 2


def test_spread_is_null_when_no_task_was_scored_twice():
    arm = _only_arm([_row("t1", outcome={"score": 1}), _row("t2", outcome={"score": 5}), _row("t2")])
    assert (arm["spread"], arm["repeated_tasks"]) == (None, 0)


def test_spread_counts_a_verdict_as_one_or_zero_and_never_mixes_it_with_a_score():
    verdicts = _only_arm([_row(outcome={"accepted": True}), _row(outcome={"accepted": False})])
    assert verdicts["spread"] == pytest.approx(math.sqrt(0.5))
    mixed = _only_arm([_row(outcome={"accepted": True}), _row(outcome={"score": 40}),
                       _row(outcome={"score": 1, "name": "speed"})])
    assert (mixed["spread"], mixed["repeated_tasks"]) == (None, 0)


def test_spread_is_zero_when_a_task_always_scores_the_same():
    assert _only_arm([_row(outcome={"score": 3}), _row(outcome={"score": 3})])["spread"] == 0


def test_the_report_is_json_ready_and_takes_any_iterable():
    import json

    report = HR.check_log(iter([_row(outcome={"score": 1}, cost={"usd": 1}), _row(arm="cand")]))
    assert json.loads(json.dumps(report)) == report and report["rows"] == 2
