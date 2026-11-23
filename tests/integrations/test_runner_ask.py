"""`loopmath.integrations.runner.ask`: what to run next in one comparison of two arms of a run log."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import pytest

from loopmath import harness_runs as HR
from loopmath.gate import GatePolicy, decide
from loopmath.integrations.runner import SCHEMA, Refused, ask, plan

TASKS = ["t1", "t2", "t3", "t4"]


def _row(task, arm, n=1, score=0.5, **over):
    """One run of `arm` on repeat `n` of `task`, scored `score` (None: no outcome, as an outage leaves it)."""
    fields = {"arm": arm, "pair": f"{task}#{n}", "cost": {"usd": 0.1},
              "outcome": None if score is None else {"score": score},
              "tool": {"name": "test-runner", "run_id": f"{over.get('experiment')}.{arm}.{task}.{n}"}}
    row = HR.row(task, **{**fields, **over})
    assert HR.check_row(row) == []
    return row


def _draw(*key) -> float:
    digest = hashlib.sha256("/".join(map(str, key)).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2 ** 64


def _loop(skill, noise=0.1, rows=(), **kw):
    """Ask, write a row for each run asked for, ask again: (the last answer, every answer, the rows)."""
    rows, answers = list(rows), []
    for _ in range(20):
        answers.append(ask(rows, TASKS, "base", "cand", **kw))
        if answers[-1]["action"] != "run":
            return answers[-1], answers, rows
        for run in answers[-1]["runs"]:
            score = round(skill[run["arm"]] + noise * (_draw(run["arm"], run["pair"]) - 0.5), 3)
            rows.append(_row(run["task_id"], run["arm"], int(run["pair"].rsplit("#", 1)[1]), score))
    raise AssertionError("the loop did not end")


def _pairs(n, base=0.5, cand=0.8):
    """The rows of the first `n` planned pairs, both sides scored."""
    return [_row(task, arm, int(key.rsplit("#", 1)[1]), score + 0.01 * i)
            for i, (key, task) in enumerate(list(plan(TASKS, 8).items())[:n])
            for arm, score in (("base", base), ("cand", cand))]


def _side(task, arm, n=1):
    return {"task_id": task, "arm": arm, "pair": f"{task}#{n}"}


def test_the_module_reaches_the_gate_and_compare_inside_functions_only():
    """Importing the module loads no statistics: the gate and compare are imported where `ask` runs."""
    import loopmath.integrations.runner as module

    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    top = [node.module for node in tree.body if isinstance(node, ast.ImportFrom)]
    assert sorted(name for name in top if name != "__future__") == ["harness_runs", "harness_runs.check", "pathlib",
                                                                   "typing"]
    inside = {node.module for fn in ast.walk(tree) if isinstance(fn, ast.FunctionDef)
              for node in ast.walk(fn) if isinstance(node, ast.ImportFrom)}
    assert {"compare", "gate"} <= inside


# ---------------------------------------------------------------- the plan
def test_the_plan_runs_every_task_once_before_any_twice():
    assert plan(["a", "b", "c"], 7) == {"a#1": "a", "b#1": "b", "c#1": "c", "a#2": "a", "b#2": "b", "c#2": "c",
                                         "a#3": "a"}
    assert list(plan(["a"], 3)) == ["a#1", "a#2", "a#3"]


@pytest.mark.parametrize("tasks", [[], ["a", "a"], ["a", ""], ["a", 3]])
def test_tasks_are_ids_each_once(tasks):
    with pytest.raises(ValueError, match="tasks: one task id or more, each a string, each once"):
        ask([], tasks, "base", "cand")


# ---------------------------------------------------------------- what to run
def test_an_empty_log_asks_for_the_first_pair():
    answer = ask([], TASKS, "base", "cand")
    assert answer == {"schema": SCHEMA, "action": "run", "runs": [_side("t1", "base"), _side("t1", "cand")],
                      "why": "no pair is scored on both sides under the rule score:judge yet",
                      "pairs": {"planned": 8, "complete": 0, "scored": 0}, "arms": [], "gate": None, "veto": None}
    assert json.loads(json.dumps(answer)) == answer and SCHEMA == "loopmath.rows.next/1"


def test_stored_base_rows_are_reused():
    """A base run on every planned pair, from an earlier comparison: only the candidate's side is asked for."""
    stored = [_row(task, "base", int(key.rsplit("#", 1)[1])) for key, task in plan(TASKS, 8).items()]
    first = ask(stored, TASKS, "base", "cand")
    assert (first["action"], first["runs"]) == ("run", [_side("t1", "cand")])
    last, answers, rows = _loop({"base": 0.5, "cand": 0.8}, rows=stored)
    assert last["action"] == "adopt"
    assert [run["arm"] for answer in answers for run in answer["runs"]] == ["cand"] * last["pairs"]["complete"]
    assert sum(row["arm"] == "base" for row in rows) == 8  # no base run was bought


def test_a_missing_side_is_asked_for_once_and_alone():
    """The base's row of the first pair is in the log and the candidate's run ended before its row was written."""
    answer = ask([_row("t1", "base")], TASKS, "base", "cand")
    assert (answer["action"], answer["runs"]) == ("run", [_side("t1", "cand")])
    assert answer["pairs"] == {"planned": 8, "complete": 0, "scored": 0}
    # with two pairs asked for and a side of the second written, the others are still asked for, in order
    rows = _pairs(2) + [_row("t4", "cand")]
    answer = ask(rows, TASKS, "base", "cand")
    assert answer["gate"]["action"] == "replicate" and answer["gate"]["n_more"] == 2
    assert answer["runs"] == [_side("t3", "base"), _side("t3", "cand"), _side("t4", "base")]


def test_an_unscored_pair_is_asked_past_and_counts_toward_the_cap():
    outage = [_row("t1", "base", score=None), _row("t1", "cand")]
    answer = ask(outage, TASKS, "base", "cand")
    assert (answer["action"], answer["runs"]) == ("run", [_side("t2", "base"), _side("t2", "cand")])
    assert (answer["pairs"], answer["gate"]) == ({"planned": 8, "complete": 1, "scored": 0}, None)
    # at the cap: two planned pairs, both run, one scored. The gate has its final look and no run is asked for
    rows = [_row("t1", "base", 1, None), _row("t1", "cand", 1, 0.9), _row("t1", "base", 2, 0.5),
            _row("t1", "cand", 2, 0.9)]
    answer = ask(rows, ["t1"], "base", "cand", r_max=2)
    assert (answer["action"], answer["runs"], answer["gate"]["stop"]) == ("reject", [], "cap")
    assert answer["pairs"] == {"planned": 2, "complete": 2, "scored": 1}


def test_with_every_planned_pair_run_and_none_scored_the_answer_is_hold():
    rows = [_row("t1", arm, n, None) for n in (1, 2) for arm in ("base", "cand")]
    answer = ask(rows, ["t1"], "base", "cand", r_max=2)
    assert (answer["action"], answer["runs"], answer["gate"]) == ("hold", [], None)
    assert answer["why"] == ("no pair is scored on both sides under the rule score:judge yet; all 2 planned pairs "
                             "are run")


def test_a_clear_gain_adopts_and_equal_arms_reject():
    gain, answers, rows = _loop({"base": 0.5, "cand": 0.8})
    assert gain["action"] == "adopt" and gain["runs"] == [] and gain["gate"]["action"] == "adopt"
    assert [len(answer["runs"]) for answer in answers] == [2, 2, 4, 0]  # the gate's looks: 1, 2 and 4 pairs
    assert HR.check_log(rows)["problems"] == [] and gain["pairs"] == {"planned": 8, "complete": 4, "scored": 4}
    equal, answers, rows = _loop({"base": 0.5, "cand": 0.5})
    assert equal["action"] == "reject" and equal["runs"] == [] and len(rows) <= 16
    assert [arm["arm"] for arm in equal["arms"]] == ["base", "cand"]


def test_rows_outside_the_comparison_change_nothing():
    """Base rows no candidate row matches, a third arm, another experiment, runs off the plan and runs with no
    pair key: the answer is the one the comparison's own rows give."""
    mine = [_row(task, arm, 1, score, experiment="exp-1")
            for task in ("t1", "t2") for arm, score in (("base", 0.5), ("cand", 0.8))]
    others = [_row("t1", "base", 9, 0.0, experiment="exp-1"),            # past the planned repeats
              _row("t9", "base", 1, 0.0, experiment="exp-1"),            # not a planned task
              _row("t3", "base", 1, 0.0, experiment="exp-1", pair=None),  # no pair key
              _row("t3", "other", 1, 1.0, experiment="exp-1"),           # a third arm
              _row("t3", "cand", 1, 0.0, experiment="exp-2")]            # another experiment
    alone = ask(mine, TASKS, "base", "cand", experiment="exp-1")
    assert alone["action"] == "run" and alone["pairs"]["scored"] == 2
    for rows in (others + mine, mine[:2] + others + mine[2:], mine + others):
        assert ask(rows, TASKS, "base", "cand", experiment="exp-1") == alone


@pytest.mark.parametrize("n, cand", [(1, 0.8), (2, 0.8), (3, 0.8), (4, 0.8), (8, 0.8), (4, 0.5), (8, 0.5), (8, 0.2)])
def test_the_action_is_the_gates_on_the_rows_of_the_complete_pairs(n, cand):
    rows = _pairs(n, cand=cand)
    lone = [_row("t4", "base", 2, 0.0)] if n < 8 else []  # a side whose pair is not complete is not the gate's to read
    answer = ask(rows + lone, TASKS, "base", "cand")
    decision = decide([row for row in rows if row["arm"] == "base"], [row for row in rows if row["arm"] == "cand"],
                      GatePolicy(rule="score:judge", r_max=8))
    assert answer["gate"] == decision.to_json() and answer["why"] == "; ".join(decision.reasons)
    assert answer["action"] == {"replicate": "run"}.get(decision.action, decision.action)
    assert len({run["pair"] for run in answer["runs"]}) == decision.n_more


def test_the_rule_and_the_cap_are_the_gates():
    rows = [_row(task, arm, 1, outcome={"accepted": ok})
            for task in TASKS for arm, ok in (("base", False), ("cand", True))]
    answer = ask(rows, TASKS, "base", "cand", rule="accept", r_max=16)
    assert answer["gate"]["policy"]["rule"] == "accept" and answer["gate"]["policy"]["r_max"] == 16
    assert answer["pairs"] == {"planned": 16, "complete": 4, "scored": 4}
    lower = [_row(task, arm, 1, outcome={"score": ms, "name": "latency", "better": "lower"})
             for task in TASKS for arm, ms in (("base", 9.0), ("cand", 1.0))]
    assert ask(lower, TASKS, "base", "cand", rule="score:latency:lower")["pairs"]["scored"] == 4
    with pytest.raises(ValueError, match="use the rule score:latency:lower"):
        ask(lower, TASKS, "base", "cand", rule="score:latency")


# ---------------------------------------------------------------- the experiment
def test_without_an_experiment_the_arms_one_experiment_is_read():
    rows = [_row("t1", "base", experiment="exp-1"), _row("t1", "cand", experiment="exp-1"),
            _row("t1", "other", experiment="exp-9")]
    assert ask(rows, TASKS, "base", "cand") == ask(rows, TASKS, "base", "cand", experiment="exp-1")
    assert ask(rows, TASKS, "base", "cand")["pairs"]["complete"] == 1
    assert ask(rows, TASKS, "base", "cand", experiment="exp-2")["pairs"]["complete"] == 0  # a new one starts empty


def test_arms_in_two_experiments_need_one_named():
    rows = [_row("t1", "base", experiment="exp-1"), _row("t1", "cand", experiment="exp-1"), _row("t1", "base")]
    with pytest.raises(ValueError) as refused:
        ask(rows, TASKS, "base", "cand")
    assert str(refused.value) == ("arms 'base' and 'cand' have rows in 2 experiments ('exp-1', none): name the "
                                  "comparison's experiment")
    assert not isinstance(refused.value, Refused)


# ---------------------------------------------------------------- refusals
def test_a_problem_among_the_comparisons_rows_is_refused_by_its_place_in_the_log():
    rows = [_row("t1", "other"), _row("t1", "base"), _row("t9", "base"), _row("t1", "cand"),
            _row("t1", "base", tool={"name": "test-runner", "run_id": "again"})]
    with pytest.raises(Refused) as refused:
        ask(rows, TASKS, "base", "cand")
    assert refused.value.problems == ["rows 2 and 5: arm 'base' 2 times on pair 't1#1'; a pair holds one run of "
                                      "each arm"]
    assert str(refused.value) == refused.value.problems[0] and isinstance(refused.value, ValueError)


def test_a_problem_outside_the_comparison_is_not_this_comparisons():
    rows = _pairs(1) + [_row("t1", "other"), _row("t1", "other", tool={"name": "test-runner", "run_id": "again"})]
    assert HR.check_log(rows)["problems"] != []
    assert ask(rows, TASKS, "base", "cand")["pairs"]["complete"] == 1


def test_a_row_on_a_planned_pair_of_another_task_is_refused():
    rows = [_row("t1", "base"), _row("t2", "cand", pair="t1#1")]
    with pytest.raises(Refused) as refused:
        ask(rows, TASKS, "base", "cand")
    assert refused.value.problems == [
        "pair 't1#1': on 2 tasks, 't1' (row 1), 't2' (row 2); a pair is one task",
        "row 2: on pair 't1#1', which is planned on task 't1', and its task is 't2'; a planned pair is one task"]


def test_scores_the_rule_does_not_name_are_refused_and_an_outage_is_not():
    named = [_row("t1", arm, outcome={"score": 0.5, "name": "quality"}) for arm in ("base", "cand")]
    with pytest.raises(ValueError, match=r"no selected run has a score named judge; .*--rule score:quality"):
        ask(named, TASKS, "base", "cand")
    assert ask(named, TASKS, "base", "cand", rule="score:quality")["pairs"]["scored"] == 1
    outage = [_row("t1", arm, score=None) for arm in ("base", "cand")]
    assert ask(outage, TASKS, "base", "cand")["runs"] == [_side("t2", "base"), _side("t2", "cand")]


@pytest.mark.parametrize("kw, message", [
    ({"r_max": 1}, "r_max must be a whole number of pairs, 2 or more"),
    ({"r_max": True}, "r_max must be a whole number of pairs, 2 or more"),
    ({"r_max": 2.5}, "r_max must be a whole number of pairs, 2 or more"),
    ({"cand": "base"}, "base and cand are both 'base': a comparison is of two arms"),
])
def test_a_plan_that_cannot_be_made_is_refused(kw, message):
    with pytest.raises(ValueError, match=message):
        ask([], TASKS, **{"base": "base", "cand": "cand", **kw})


# ---------------------------------------------------------------- the veto
def _judged(a_gain, b_gain, n=4):
    """`n` pairs whose score is the mean of two judges: each judge's gain is fixed, with a little noise."""
    rows = []
    for i, (key, task) in enumerate(list(plan(TASKS, 8).items())[:n]):
        for arm, a, b in (("base", 0.5, 0.5), ("cand", 0.5 + a_gain, 0.5 + b_gain)):
            a, b = round(a + 0.01 * (i % 3), 4), round(b + 0.01 * (i % 2), 4)
            rows.append(_row(task, arm, int(key.rsplit("#", 1)[1]), round((a + b) / 2, 4),
                             outcome={"score": round((a + b) / 2, 4), "scores": {"judge_a": a, "judge_b": b}}))
    return rows


def test_the_mean_adopts_while_one_judges_gain_is_negative():
    rows = _judged(0.5, -0.1)
    plain = ask(rows, TASKS, "base", "cand")
    assert plain["action"] == "adopt" and plain["veto"] is None
    held = ask(rows, TASKS, "base", "cand", veto=("judge_a", "judge_b"))
    assert held["action"] == "hold" and held["runs"] == [] and held["gate"] == plain["gate"]
    assert held["veto"] == {"judge_a": pytest.approx(0.5), "judge_b": pytest.approx(-0.1)}
    assert held["why"] == "the judges split: the gain is +0.5 on judge_a, -0.1 on judge_b"
    assert ask(rows, TASKS, "base", "cand", veto=["judge_a"])["action"] == "adopt"  # the judge that gains


def test_judges_that_agree_leave_the_adopt_with_each_gain():
    answer = ask(_judged(0.3, 0.2), TASKS, "base", "cand", veto=("judge_a", "judge_b"))
    assert answer["action"] == "adopt"
    assert answer["veto"] == {"judge_a": pytest.approx(0.3), "judge_b": pytest.approx(0.2)}
    assert ask(_judged(0.3, 0.0), TASKS, "base", "cand", veto="judge_b")["action"] == "adopt"  # 0 is not below 0


def test_a_veto_score_no_row_has_holds_and_a_veto_is_asked_on_an_adopt_only():
    held = ask(_judged(0.3, 0.2), TASKS, "base", "cand", veto=("judge_a", "judge_c"))
    assert (held["action"], held["veto"]["judge_c"]) == ("hold", None)
    assert held["why"] == "the judges split: the gain is +0.3 on judge_a, missing on judge_c"
    for rows in (_judged(0.3, -0.2, n=1), _judged(0.0, 0.0, n=8)):
        answer = ask(rows, TASKS, "base", "cand", veto=("judge_a", "judge_b"))
        assert answer["action"] in ("run", "reject") and answer["veto"] is None
        assert answer == {**ask(rows, TASKS, "base", "cand"), "veto": None}
