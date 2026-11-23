"""`harness_runs.check_log`: the rules several rows of one run log must meet together, and each arm's summary
(spec/harness-runs.md section 5)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

from loopmath import harness_runs as HR

EXAMPLES = Path(__file__).resolve().parents[2] / "spec" / "examples" / "harness-runs"
DIGEST_A, DIGEST_B = "sha256:" + "a" * 64, "sha256:" + "b" * 64
FLOW, STAGES = {"id": "review", "version": 1}, [{"role": "worker"}]  # a row that names a flow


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


def test_a_row_naming_a_flow_is_checked_under_its_flows_arm():
    """Three rows of one flow on one task and pair, none with an `arm` of its own: two ran the flow's arm `base`,
    on two harnesses, and one ran `cand`."""
    rows = [_row(arm=None, pair="t1#1", flow={**FLOW, "arm": "base"}, stages=STAGES, harness=_record(DIGEST_A)),
            _row(arm=None, pair="t1#1", flow={**FLOW, "arm": "base"}, stages=STAGES, harness=_record(DIGEST_B)),
            _row(arm=None, pair="t1#1", flow={**FLOW, "arm": "cand"}, stages=STAGES, harness=_record(DIGEST_B))]
    report = HR.check_log(rows)
    assert [(arm["arm"], arm["runs"]) for arm in report["arms"]] == [("base", 2), ("cand", 1)]
    assert report["problems"] == [
        f"arm 'base': 2 harness identities, {DIGEST_A!r} (row 1), {DIGEST_B!r} (row 2); "
        "an arm is one config and keeps one harness",
        "rows 1 and 2: arm 'base' 2 times on pair 't1#1'; a pair holds one run of each arm"]


def test_a_flow_row_that_states_no_arm_ran_base_and_a_plain_row_without_one_has_none():
    rows = [_row(arm=None, flow=FLOW, stages=STAGES),     # the flow's default
            _row(arm="base"),                             # a plain row of the same name: the same arm
            _row(arm=None),                               # a plain row without an arm stays in the null group
            _row(arm="cand", flow=FLOW, stages=STAGES)]   # the row's own arm when its flow states none
    report = HR.check_log(rows)
    assert report["problems"] == []
    assert [(arm["arm"], arm["runs"]) for arm in report["arms"]] == [("base", 2), (None, 1), ("cand", 1)]


def test_a_selection_names_its_rows_by_their_places_in_the_whole_log():
    rows = [_row(pair="t1#1"), _row(arm="cand", pair="t1#1"), _row(pair="t1#1")]
    assert HR.check_log(rows)["problems"] == ["rows 1 and 3: arm 'base' 2 times on pair 't1#1'; a pair holds one "
                                               "run of each arm"]
    picked = HR.check_log(rows, places=[4, 9, 12])
    assert picked["problems"] == ["rows 4 and 12: arm 'base' 2 times on pair 't1#1'; a pair holds one run of each arm"]
    assert picked["arms"] == HR.check_log(rows)["arms"] and picked["rows"] == 3
    with pytest.raises(ValueError):
        HR.check_log(rows, places=[4, 9])  # one place per row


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


def _stages(*costs) -> list[dict]:
    return [{"role": f"role-{n}", **({} if cost is None else {"cost": cost})} for n, cost in enumerate(costs)]


@pytest.mark.parametrize("over,usd", [
    ({"cost": {"usd": 0.75}}, 0.75),
    ({"cost": {"usd": 0}}, 0.0),
    ({"cost": {"complete": False, "partial_usd": 9.0}}, None),
    ({"cost": {"usd": None}}, None),
    ({}, None),
    ({"stages": _stages({"usd": 0.25}, {"usd": 0.5})}, 0.75),
    ({"stages": _stages({"usd": 0.25}, None)}, None),
    ({"stages": _stages({"usd": 0.25}, {"usd": None})}, None),
    ({"stages": _stages({"usd": 0.25}, {"complete": False, "partial_usd": 0.5})}, None),
    ({"stages": _stages({"usd": sys.float_info.max}, {"usd": sys.float_info.max})}, None),
], ids=["cost", "free", "incomplete", "null", "none", "all-stages-priced", "one-stage-unpriced", "one-stage-null",
        "one-stage-incomplete", "sum-past-a-float"])
def test_usd_of_is_the_complete_cost_else_every_stages_sum_and_the_gate_and_compare_read_it(over, usd):
    from loopmath import compare
    from loopmath.gate import inputs

    row = _row(**over)
    assert HR.usd_of(row) == usd and type(HR.usd_of(row)) is type(usd)  # unknown is None, never 0 and never a part
    assert inputs.usd_of(row) == usd and compare.observe(row).usd == usd


def test_a_staged_row_is_priced_when_every_stage_is():
    arm = _only_arm([_row(stages=_stages({"usd": 0.25}, {"usd": 0.5})), _row(stages=_stages({"usd": 0.25}, None)),
                     _row(cost={"usd": 0.25})])
    assert (arm["runs"], arm["priced"], arm["mean_usd"]) == (3, 2, 0.5)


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


def test_a_verdict_and_a_score_named_accepted_are_two_measures():
    arm = _only_arm([_row(outcome={"accepted": False}), _row(outcome={"score": 40, "name": "accepted"})])
    assert (arm["scored"], arm["spread"], arm["repeated_tasks"]) == (2, None, 0)


def test_one_score_name_on_two_scales_is_two_measures():
    arm = _only_arm([_row(outcome={"score": 0.7, "name": "x", "scale": "fraction"}),
                     _row(outcome={"score": 20, "name": "x", "scale": "log"})])
    assert (arm["scored"], arm["spread"], arm["repeated_tasks"]) == (2, None, 0)
    same = _only_arm([_row(outcome={"score": 1.0, "name": "x"}),   # no scale is linear, as the gate reads it
                      _row(outcome={"score": 3.0, "name": "x", "scale": "linear"})])
    assert same["spread"] == pytest.approx(math.sqrt(2)) and same["repeated_tasks"] == 1


def test_scores_of_two_names_do_not_pool_and_their_task_is_counted_once():
    rows = [_row(outcome={"score": score, "name": name})
            for name, scores in (("speed", [1.0, 3.0]), ("accuracy", [0.5, 0.75])) for score in scores]
    both = _only_arm(rows)
    assert (both["spread"], both["repeated_tasks"]) == (None, 1)
    speed = _only_arm(rows[:2])
    assert speed["spread"] == pytest.approx(math.sqrt(2)) and speed["repeated_tasks"] == 1


@pytest.mark.parametrize("unit", [1e200, 1e-200, 1.0, 5e-324], ids=["1e200", "1e-200", "1", "smallest"])
def test_spread_holds_at_both_ends_of_the_float_range(unit):
    arm = _only_arm([_row(outcome={"score": unit}), _row(outcome={"score": 2 * unit})])
    assert arm["spread"] == pytest.approx(unit * math.sqrt(0.5), rel=1e-12, abs=5e-324) and arm["spread"] > 0


def test_spread_is_null_when_it_is_past_what_a_float_holds():
    arm = _only_arm([_row(outcome={"score": 1.7e308}), _row(outcome={"score": -1.7e308})])
    assert (arm["spread"], arm["repeated_tasks"]) == (None, 1)
    near = _only_arm([_row(outcome={"score": 1.2e308}), _row(outcome={"score": -1.2e308})])
    assert near["spread"] == pytest.approx(1.2e308 * math.sqrt(2))


def test_mean_usd_of_the_largest_costs_is_their_mean():
    arm = _only_arm([_row(cost={"usd": 1e308}), _row(cost={"usd": 1e308})])
    assert (arm["priced"], arm["mean_usd"]) == (2, 1e308)
    three = _only_arm([_row(cost={"usd": 1e308}), _row(cost={"usd": 1.5e308}), _row(cost={"usd": 0.5e308})])
    assert three["mean_usd"] == pytest.approx(1e308)


def test_mean_usd_of_three_costs_at_the_largest_float_is_that_cost():
    big = sys.float_info.max
    arm = _only_arm([_row(cost={"usd": big}) for _ in range(3)])
    assert (arm["priced"], arm["mean_usd"]) == (3, big)
    assert json.loads(json.dumps(arm, allow_nan=False))["mean_usd"] == big


def test_spread_keeps_a_small_difference_beside_a_large_score():
    arm = _only_arm([_row(outcome={"score": 1e16}), _row(outcome={"score": 1e16 + 2})])
    assert arm["spread"] == math.sqrt(2)  # their mean, 1e16 + 1, is no float: the sums are exact


def test_spread_of_one_task_is_not_lost_beside_a_task_of_large_constant_scores():
    arm = _only_arm([_row("t1", outcome={"score": 1e200}), _row("t1", outcome={"score": 1e200}),
                     _row("t2", outcome={"score": 1.0}), _row("t2", outcome={"score": 2.0})])
    assert (arm["spread"], arm["repeated_tasks"]) == (0.5, 2)


def test_each_repeated_task_is_one_pass_however_many_repeats(monkeypatch):
    """A task run a thousand times costs one variance, not a sum per run."""
    from loopmath.harness_runs import check

    rows = [_row(outcome={"score": n % 2}) for n in range(1000)]
    calls, real = [], check.statistics.variance
    monkeypatch.setattr(check.statistics, "variance", lambda values: calls.append(1) or real(values))
    arm = check.check_log(rows)["arms"][0]
    monkeypatch.undo()
    assert len(calls) == 1 and arm["spread"] == pytest.approx(math.sqrt(250 / 999))


def test_spread_is_zero_when_a_task_always_scores_the_same():
    assert _only_arm([_row(outcome={"score": 3}), _row(outcome={"score": 3})])["spread"] == 0


def test_the_report_is_json_ready_and_takes_any_iterable():
    import json

    report = HR.check_log(iter([_row(outcome={"score": 1}, cost={"usd": 1}), _row(arm="cand")]))
    assert json.loads(json.dumps(report)) == report and report["rows"] == 2
