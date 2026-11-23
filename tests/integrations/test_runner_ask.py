"""`loopmath.integrations.runner.ask`: what to run next in one comparison of two arms of a run log."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import warnings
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
    assert sorted(name for name in top if name != "__future__") == ["harness_runs", "harness_runs.check",
                                                                   "harness_runs.rows", "pathlib", "typing"]
    inside = {node.module for fn in ast.walk(tree) if isinstance(fn, ast.FunctionDef)
              for node in ast.walk(fn) if isinstance(node, ast.ImportFrom)}
    assert {"compare", "gate", "flows.check"} <= inside


# ---------------------------------------------------------------- the plan
def test_the_plan_runs_every_task_once_before_any_twice():
    assert plan(["a", "b", "c"], 7) == {"a#1": "a", "b#1": "b", "c#1": "c", "a#2": "a", "b#2": "b", "c#2": "c",
                                         "a#3": "a"}
    assert list(plan(["a"], 3)) == ["a#1", "a#2", "a#3"]


@pytest.mark.parametrize("tasks", [[], ["a", "a"], ["a", ""], ["a", " "], ["a", 3], ["a", ["b"]]])
def test_tasks_are_ids_each_once(tasks):
    with pytest.raises(ValueError, match="tasks: one task id or more, each a string, each once"):
        ask([], tasks, "base", "cand")


# ---------------------------------------------------------------- what to run
def test_an_empty_log_asks_for_the_first_pair():
    answer = ask([], TASKS, "base", "cand")
    assert answer == {"schema": SCHEMA, "action": "run", "runs": [_side("t1", "base"), _side("t1", "cand")],
                      "why": "no pair is scored on both sides under the rule score:judge yet",
                      "pairs": {"planned": 8, "complete": 0, "scored": 0}, "arms": [], "gate": None, "veto": None,
                      "margin": None}
    assert json.loads(json.dumps(answer, allow_nan=False)) == answer and SCHEMA == "loopmath.rows.next/1"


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


def test_a_row_off_the_plan_in_another_experiment_does_not_make_the_experiment_unclear():
    rows = [_row("t1", "base", experiment="exp-2"), _row("t1", "cand", experiment="exp-2"),
            _row("elsewhere", "base", experiment="exp-1")]  # an older run of the base, on a task the plan lacks
    assert ask(rows, TASKS, "base", "cand") == ask(rows, TASKS, "base", "cand", experiment="exp-2")
    assert ask(rows, TASKS, "base", "cand")["pairs"]["complete"] == 1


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
    ({"base": ""}, "base and cand: each the name of an arm, a non-empty string"),
    ({"cand": ""}, "base and cand: each the name of an arm, a non-empty string"),
    ({"base": None}, "base and cand: each the name of an arm, a non-empty string"),
    ({"experiment": "foo/bar"}, "experiment: 'foo/bar' is a path; give a stable name that is not one"),
    ({"experiment": "~runs"}, "experiment: '~runs' is a path"),
    ({"experiment": ""}, "experiment: a name, not empty, or none"),
    ({"experiment": 3}, "experiment: a name, not empty, or none"),
    ({"rule": "score:quality:typo"}, "rule 'score:quality:typo': score:NAME, score:NAME:lower or score:NAME:higher"),
    ({"rule": "score:"}, "rule 'score:': score:NAME"),
    ({"rule": ""}, "rule: accept, a rule name or short form"),
    ({"rule": "tests+"}, "bad acceptance rule 'tests\\+'"),
    ({"veto": [""]}, "veto '': the name of a score, with no colon; it is asked as the rule score:NAME"),
    ({"veto": ["review:lower"]}, "veto 'review:lower': the name of a score, with no colon"),
    ({"veto": [3]}, "veto 3: the name of a score, with no colon"),
    ({"margin": 0.05, "veto": ["judge_a"]}, "margin with a veto: a veto is on the gate's adopt"),
    ({"margin": 0.05, "rule": "accept"}, "margin goes with a score rule \\(score:NAME\\), and the rule is accept"),
    ({"margin": 0}, "margin 0: the score loss the candidate may have, a number above 0"),
    ({"margin": -0.1}, "margin -0.1: the score loss the candidate may have, a number above 0"),
    ({"margin": float("nan")}, "margin nan: the score loss"),
    ({"margin": float("inf")}, "margin inf: the score loss"),
    ({"margin": True}, "margin True: the score loss"),
    ({"margin": 10 ** 400}, "margin 1000000"),
    ({"margin": "0.05"}, "margin '0.05': the score loss"),
])
def test_what_cannot_be_asked_is_refused_before_the_first_pair(kw, message):
    """An arm or an experiment no row can carry, a rule or a veto name that does not parse, a margin that cannot
    be asked: each would buy runs the comparison can never use."""
    with pytest.raises(ValueError, match=message):
        ask([], TASKS, **{"base": "base", "cand": "cand", **kw})


# ---------------------------------------------------------------- the rule, and an outage
def _verdicts(n, base, cand, **over):
    """The first `n` planned pairs under the accept rule: each side a verdict, or None for an outage."""
    def side(task, arm, k, verdict):
        if verdict is None:
            return _row(task, arm, k, None, status="failed", **over)
        return _row(task, arm, k, outcome={"accepted": verdict}, **over)

    return [side(task, arm, int(key.rsplit("#", 1)[1]), verdict)
            for key, task in list(plan(TASKS, 8).items())[:n] for arm, verdict in (("base", base), ("cand", cand))]


@pytest.mark.parametrize("n, action, pairs_asked", [(4, "run", 1), (8, "hold", 0)])
def test_an_outage_is_not_a_rejection(n, action, pairs_asked):
    """Every base run failed with no verdict and every candidate run was accepted: no pair holds two verdicts."""
    answer = ask(_verdicts(n, None, True), TASKS, "base", "cand", rule="accept")
    assert (answer["action"], len(answer["runs"]), answer["gate"]) == (action, 2 * pairs_asked, None)
    assert answer["pairs"] == {"planned": 8, "complete": n, "scored": 0}  # each row still fills its planned side


def test_an_explicit_false_verdict_is_a_rejection_on_a_failed_run_too():
    for over in ({}, {"status": "failed"}):
        answer = ask(_verdicts(8, False, True, **over), TASKS, "base", "cand", rule="accept")
        assert (answer["action"], answer["pairs"]["scored"]) == ("adopt", 8)


def test_the_gate_is_given_outages_as_unscored_runs():
    rows = _verdicts(4, False, True) + _verdicts(8, None, True)[8:]  # pairs 5 to 8: the base had an outage
    answer = ask(rows, TASKS, "base", "cand", rule="accept")
    assert answer["pairs"] == {"planned": 8, "complete": 8, "scored": 4}
    assert answer["gate"]["inputs"]["base"] == {"n": 8, "scored": 4, "unscored": 4}
    counts = answer["gate"]["comparison"]["counts"]
    assert (counts["pairs_scored"], counts["failed"]["base"], counts["cells"]["neither"]) == (4, 4, 0)
    alone = decide(rows[0::2], rows[1::2], GatePolicy(rule="accept", r_max=8))  # compare's own reading: a rejection
    assert alone.to_json()["comparison"]["counts"]["pairs_scored"] == 8


def test_a_rule_the_rows_cannot_be_read_under_is_refused_with_scored_pairs_too():
    rows = _verdicts(8, False, True)
    with pytest.raises(ValueError, match="rule 'mystery-rule' is not a configured rule, and no selected run has its "
                                         "verdict mystery-rule; the rules that score these runs: accept"):
        ask(rows, TASKS, "base", "cand", rule="mystery-rule")
    assert ask(rows, TASKS, "base", "cand", rule="accepted")["action"] == "adopt"  # the verdict's own name is a rule
    assert ask([], TASKS, "base", "cand", rule="mystery-rule")["action"] == "run"  # no row to read it on yet


@pytest.mark.parametrize("n, action", [(3, "run"), (8, "hold")])
def test_a_score_a_row_declares_and_does_not_have_yet_is_waited_for(n, action):
    rows = [_row(task, arm, int(key.rsplit("#", 1)[1]), outcome={"score": 0.5, "scores": {"quality": None}})
            for key, task in list(plan(TASKS, 8).items())[:n] for arm in ("base", "cand")]
    answer = ask(rows, TASKS, "base", "cand", rule="score:quality")
    assert (answer["action"], answer["pairs"]["scored"], answer["gate"]) == (action, 0, None)
    own = [dict(row, outcome={"score": None, "name": "quality"}) for row in rows[:2]] + rows[2:]
    assert ask(own, TASKS, "base", "cand", rule="score:quality")["action"] == action  # the outcome's own, not in yet


def test_the_answer_is_strict_json_when_a_total_is_past_the_largest_float():
    rows = [_row("t1", arm, 1, score, cost={"usd": 1e308}) for arm, score in (("base", 0.5), ("cand", 0.6))]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # compare's cost model overflows on these dollars
        answer = ask(rows, TASKS, "base", "cand")
    assert answer["action"] == "run" and json.loads(json.dumps(answer, allow_nan=False)) == answer
    cost = answer["gate"]["cost"]
    assert [cost[name] for name in ("recorded_usd", "pair_usd", "spent_usd", "next_usd")] == [None] * 4
    assert cost["unrecorded"] == 0 and answer["arms"][0]["mean_usd"] == 1e308  # each run's own cost is known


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


def test_a_judge_that_loses_by_less_than_the_stated_gain_shows_still_vetoes():
    """The gate states a gain to six places; the veto reads its sign, not the rounded size."""
    rows = [_row(task, arm, int(key.rsplit("#", 1)[1]),
                 outcome={"score": (coarse + fine) / 2, "scores": {"coarse": coarse, "fine": fine}})
            for key, task in plan(TASKS, 8).items() for arm, coarse, fine in (("base", 0.1, 0.5),
                                                                              ("cand", 0.95, 0.4999999))]
    assert ask(rows, TASKS, "base", "cand", veto=["coarse"])["action"] == "adopt"
    held = ask(rows, TASKS, "base", "cand", veto=["coarse", "fine"])
    assert held["action"] == "hold" and held["veto"]["fine"] == 0 and math.copysign(1, held["veto"]["fine"]) == -1
    assert held["why"] == "the judges split: the gain is +0.85 on coarse, under 0 by less than 0.000001 on fine"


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


# ---------------------------------------------------------------- the margin
def _costed(n, cand_score=0.0, cand_usd=0.1, lost=(), staged=False):
    """The first `n` planned pairs: the base scores about 0.6 at about 20 cents a run, the candidate `cand_score`
    above it at about `cand_usd`. The candidate's runs on the pairs `lost` have no dollars; `staged` gives its
    dollars per stage."""
    rows = []
    for i, (key, task) in enumerate(list(plan(TASKS, 8).items())[:n]):
        score = 0.6 + 0.02 * (i % 3)
        for arm, value, usd in (("base", score, 0.2 + 0.01 * (i % 4)),
                                ("cand", score + cand_score, cand_usd + 0.01 * (i % 3))):
            cost = {"cost": None if arm == "cand" and i in lost else {"usd": round(usd, 4)}}
            if staged and arm == "cand":
                parts = [None if i in lost else {"usd": round(usd / 4, 4)}, {"usd": round(3 * usd / 4, 4)}]
                cost = {"cost": None, "stages": [{"role": role, **({"cost": part} if part else {})}
                                                 for role, part in zip(("planner", "worker"), parts)]}
            rows.append(_row(task, arm, int(key.rsplit("#", 1)[1]), round(value, 4), **cost))
    return rows


@pytest.mark.parametrize("staged", [False, True], ids=["cost", "stages"])
def test_cheaper_and_equal_adopts_at_the_cap_and_not_before(staged):
    for n in (2, 4, 7):
        early = ask(_costed(n, staged=staged), TASKS, "base", "cand", margin=0.05)
        assert (early["action"], early["margin"]["stop"], early["gate"]) == ("run", None, None)
    answer = ask(_costed(8, staged=staged), TASKS, "base", "cand", margin=0.05)
    assert (answer["action"], answer["runs"], answer["gate"], answer["veto"]) == ("adopt", [], None, None)
    assert answer["margin"] == {"loss": 0.05, "p_no_worse": pytest.approx(1, abs=1e-3),
                                "p_cheaper": pytest.approx(1, abs=1e-3), "threshold": 0.95, "stop": "decided"}
    assert answer["why"] == ("P(the score loss is under 0.05) is 1.000 and P(cheaper) is 1.000, on 8 of 8 pairs; "
                             "both are at least 0.95 at the final look")
    assert json.loads(json.dumps(answer, allow_nan=False)) == answer


def test_cheaper_and_worse_rejects_early():
    answer = ask(_costed(4, cand_score=-0.3), TASKS, "base", "cand", margin=0.05)
    assert (answer["action"], answer["runs"], answer["margin"]["stop"]) == ("reject", [], "decided")
    assert answer["margin"]["p_no_worse"] <= 0.05 and answer["margin"]["p_cheaper"] >= 0.95
    assert answer["why"].endswith(", on 4 of 8 pairs; one is at most 0.05, a reject at any look")


def test_dearer_rejects():
    answer = ask(_costed(4, cand_usd=0.4), TASKS, "base", "cand", margin=0.05)
    assert (answer["action"], answer["runs"], answer["margin"]["stop"]) == ("reject", [], "decided")
    assert answer["margin"]["p_cheaper"] <= 0.05 and answer["margin"]["p_no_worse"] >= 0.95


@pytest.mark.parametrize("staged", [False, True], ids=["cost", "stages"])
def test_an_unpriced_run_rejects_at_the_cap_and_never_adopts(staged):
    early = ask(_costed(6, lost=(5,), staged=staged), TASKS, "base", "cand", margin=0.05)
    assert (early["action"], early["margin"]["p_cheaper"]) == ("run", None)
    answer = ask(_costed(8, lost=(5,), staged=staged), TASKS, "base", "cand", margin=0.05)
    assert (answer["action"], answer["margin"]["stop"]) == ("reject", "cost unknown")
    assert answer["margin"]["p_cheaper"] is None
    assert answer["why"].endswith("P(cheaper) is not known, on 8 of 8 pairs; a run has no dollar cost, so the "
                                  "candidate cannot be shown cheaper: keep the base")


def test_under_a_margin_more_pairs_come_in_the_gates_batches():
    asked = {n: len({run["pair"] for run in ask(_costed(n), TASKS, "base", "cand", margin=0.05)["runs"]})
             for n in (0, 1, 2, 3, 4, 7)}
    assert asked == {0: 1, 1: 1, 2: 2, 3: 1, 4: 4, 7: 1} and GatePolicy(r_max=8).look_points() == [1, 2, 4, 8]


def test_under_a_margin_a_pair_unscored_at_the_cap_holds():
    rows = _costed(8)
    rows[3] = _row(rows[3]["task_id"], "cand", 1, None)  # its judge never answered
    answer = ask(rows, TASKS, "base", "cand", margin=0.05)
    assert (answer["action"], answer["runs"], answer["margin"]["stop"]) == ("hold", [], None)
    assert answer["pairs"]["scored"] == 7 and answer["why"].endswith("; all 8 planned pairs are run")


@pytest.mark.parametrize("n, cand_score, cand_usd", [(2, 0.0, 0.1), (4, -0.3, 0.1), (4, 0.0, 0.4), (8, 0.0, 0.1)])
def test_the_margin_answer_is_the_flow_checks_rule_on_compares(n, cand_score, cand_usd):
    from loopmath import compare
    from loopmath.flows import check

    rows = _costed(n, cand_score, cand_usd)
    c = compare.paired(rows[0::2], rows[1::2], rule="score:judge", loss_margin=0.05, max_pairs=8, lookahead=False)
    verdict, stop = check.decide(c.p_better, c.p_cheaper, check.look_state(n, 8, 0, False), check.THRESHOLD,
                                 rule="one_look_early_reject")
    answer = ask(rows, TASKS, "base", "cand", margin=0.05)
    assert answer["action"] == {"more": "run"}.get(verdict, verdict)
    assert answer["margin"] == {"loss": 0.05, "p_no_worse": c.p_better, "p_cheaper": c.p_cheaper,
                                "threshold": check.THRESHOLD, "stop": stop}


def _unscored(rows):
    """The same runs, each with its judge's score declared and not in yet."""
    return [dict(row, outcome={"score": None}) for row in rows]


@pytest.mark.parametrize("n", [4, 8], ids=["early", "at-the-cap"])
def test_a_dearer_candidate_is_rejected_while_its_scores_are_out(n):
    """The dollars are read on every complete pair, scored or not: a candidate at four times the base's cost is
    rejected on them, as the flow check's rule does on compare's P(cheaper), with no score to wait for."""
    rows = _unscored(_costed(n, cand_usd=0.8))
    answer = ask(rows, TASKS, "base", "cand", margin=0.05)
    assert (answer["action"], answer["runs"], answer["gate"]) == ("reject", [], None)
    assert answer["pairs"] == {"planned": 8, "complete": n, "scored": 0}
    assert answer["margin"]["p_no_worse"] is None and answer["margin"]["p_cheaper"] <= 0.001
    assert answer["margin"]["stop"] == "decided"
    assert answer["why"].startswith("P(the score loss is under 0.05) is not known and P(cheaper) is 0.00")
    assert answer["why"].endswith(f", on {n} of 8 pairs, 0 of them scored; one is at most 0.05, a reject at any look")
    plain = ask(rows, TASKS, "base", "cand")  # without a margin an unscored pair is waited for, as before
    assert (plain["action"], plain["margin"]) == ("run" if n < 8 else "hold", None)
    assert plain["why"].startswith("no pair is scored on both sides under the rule score:judge yet")


def test_with_no_score_yet_a_run_with_no_dollars_rejects_at_the_cap_only():
    early = ask(_unscored(_costed(6, cand_usd=0.8, lost=(5,))), TASKS, "base", "cand", margin=0.05)
    assert (early["action"], early["margin"]["p_cheaper"], early["margin"]["stop"]) == ("run", None, None)
    answer = ask(_unscored(_costed(8, cand_usd=0.8, lost=(5,))), TASKS, "base", "cand", margin=0.05)
    assert (answer["action"], answer["runs"], answer["margin"]["stop"]) == ("reject", [], "cost unknown")
    assert answer["why"].endswith(", on 8 of 8 pairs, 0 of them scored; a run has no dollar cost, so the candidate "
                                  "cannot be shown cheaper: keep the base")


def test_a_cheaper_candidate_with_no_score_yet_is_waited_for_in_the_gates_batches():
    """Cheap is not enough: with every score still out nothing adopts and nothing rejects. More pairs come in the
    batches a scored comparison gets, up to the gate's next look, and the cap ends in a hold."""
    for n, batch in {0: 1, 1: 1, 2: 2, 3: 1, 4: 4, 7: 1}.items():
        answer = ask(_unscored(_costed(n)), TASKS, "base", "cand", margin=0.05)
        assert (answer["action"], len({run["pair"] for run in answer["runs"]})) == ("run", batch)
        assert answer["margin"] == (None if n == 0 else {"loss": 0.05, "p_no_worse": None, "threshold": 0.95,
                                                         "p_cheaper": answer["margin"]["p_cheaper"], "stop": None})
    lone = ask(_unscored(_costed(1))[:1], TASKS, "base", "cand", margin=0.05)  # one side of a pair: no cost question
    assert (lone["action"], lone["runs"], lone["margin"]) == ("run", [_side("t1", "cand")], None)
    answer = ask(_unscored(_costed(8)), TASKS, "base", "cand", margin=0.05)
    assert (answer["action"], answer["runs"], answer["margin"]["stop"]) == ("hold", [], None)
    assert answer["margin"]["p_no_worse"] is None and answer["margin"]["p_cheaper"] >= 0.95
    assert answer["why"].endswith(", on 8 of 8 pairs, 0 of them scored; the candidate is adopted only at the final "
                                  "look, all 8 pairs scored and priced; all 8 planned pairs are run")


def _late_saving(n):
    """The first `n` planned pairs, every score still out: the base at $1.00 a run, the candidate at $1.60 on its
    first three runs and $0.50 from the fourth on. Three pairs alone look dear; four do not."""
    return [_row(task, arm, int(key.rsplit("#", 1)[1]), outcome={"score": None}, cost={"usd": usd})
            for i, (key, task) in enumerate(list(plan(TASKS, 8).items())[:n])
            for arm, usd in (("base", 1.0), ("cand", 1.6 if i < 3 else 0.5))]


def test_with_no_score_yet_the_margin_is_asked_at_the_gates_looks_only():
    """The looks are at 1, 2, 4 and 8 complete pairs. After pair 2 both missing pairs are asked for, so the loop
    never decides on three: there P(cheaper) dips under 0.05, and the fourth pair lifts it again."""
    after_two = ask(_late_saving(2), TASKS, "base", "cand", margin=0.05)
    assert (after_two["action"], after_two["runs"]) == ("run", [_side("t3", "base"), _side("t3", "cand"),
                                                                _side("t4", "base"), _side("t4", "cand")])
    after_four = ask(_late_saving(4), TASKS, "base", "cand", margin=0.05)
    assert (after_four["action"], after_four["margin"]["stop"]) == ("run", None)
    assert after_four["margin"]["p_cheaper"] > 0.05
    assert [run["pair"] for run in after_four["runs"][::2]] == ["t1#2", "t2#2", "t3#2", "t4#2"]
    off_plan = ask(_late_saving(3), TASKS, "base", "cand", margin=0.05)  # the look a full batch never stops at
    assert (off_plan["action"], off_plan["margin"]["stop"]) == ("reject", "decided")
    rows, looks = [], []
    for _ in range(9):  # the loop itself: launch what is asked, write the rows, ask again
        answer = ask(rows, TASKS, "base", "cand", margin=0.05)
        looks.append(answer["pairs"]["complete"])
        if answer["action"] != "run":
            break
        wanted = {(run["pair"], run["arm"]) for run in answer["runs"]}
        rows += [row for row in _late_saving(8) if (row["pair"], row["arm"]) in wanted]
    assert looks == [0, 1, 2, 4, 8] and (answer["action"], answer["pairs"]["scored"]) == ("hold", 0)


@pytest.mark.parametrize("ambient", ["one_look_early_reject", "one_look", "every_look"])
def test_the_margin_rule_is_one_rule_whatever_the_flow_check_is_set_to(monkeypatch, ambient):
    """`ask` names its rule: early reject, adopt at the final look only. The flow module's own setting, which a
    flow check reads, moves neither: no adopt at two of eight pairs, and a dearer candidate still goes early."""
    from loopmath.flows import check

    monkeypatch.setattr(check, "RULE", ambient)
    early = ask(_costed(2, cand_usd=0.02), TASKS, "base", "cand", margin=0.05)
    assert early["margin"]["p_no_worse"] >= 0.95 and early["margin"]["p_cheaper"] >= 0.95  # every_look would adopt
    assert (early["action"], early["margin"]["stop"]) == ("run", None)
    assert len({run["pair"] for run in early["runs"]}) == 2
    dear = ask(_costed(4, cand_usd=0.8), TASKS, "base", "cand", margin=0.05)
    assert dear["margin"]["p_cheaper"] <= 0.05  # one_look would wait for the cap
    assert (dear["action"], dear["runs"], dear["margin"]["stop"]) == ("reject", [], "decided")


def test_priced_runs_with_no_cost_range_are_not_called_unpriced():
    """One free run among the candidate's paid ones: every run has dollars, and compare states no cost range for
    them. The answer is the same reject, and `why` gives compare's reason, not a missing cost."""
    rows = _costed(8)
    rows[7] = _row(rows[7]["task_id"], "cand", 1, rows[7]["outcome"]["score"], cost={"usd": 0.0})
    answer = ask(rows, TASKS, "base", "cand", margin=0.05)
    assert [arm["priced"] for arm in answer["arms"]] == [8, 8]
    from loopmath import compare
    from loopmath.flows import check

    how = {"rule": "score:judge", "loss_margin": 0.05, "max_pairs": 8, "lookahead": False}
    lost = _costed(8, lost=(5,))  # the helper's own contract: a run with no dollars is not a missing cost range
    unpriced, ranged = compare.paired(lost[0::2], lost[1::2], **how), compare.paired(rows[0::2], rows[1::2], **how)
    assert unpriced.outcomes_only and unpriced.counts["no_cost"] == {"base": 0, "cand": 1}
    assert check.cost_range(unpriced) is None and check.cost_range(ranged).endswith(check.NO_RANGE)
    assert (answer["action"], answer["margin"]["stop"]) == ("reject", "cost unknown")
    assert answer["margin"]["p_cheaper"] is None and "no dollar cost" not in answer["why"]
    assert answer["why"].endswith(
        "P(cheaper) is not known, on 8 of 8 pairs; every run has a dollar cost, but the candidate's recorded costs "
        "mix $0 and priced runs (1 of 8 at $0); a $0 run among priced ones spreads the log costs far outside what "
        "the cost model reads, so no cost range is stated, and the candidate cannot be shown cheaper: keep the base")


def _two_scales(gain=0.3):
    """Eight pairs whose own scores are on two scales, the base's a fraction and the candidate's in points, each
    with one score of the same name beside it, `shared`, which rises from 0.2 to 0.9 on the base."""
    rows = []
    for i, (key, task) in enumerate(plan(TASKS, 8).items()):
        shared = round(0.2 + 0.1 * i, 1)
        for arm, own in (("base", {"score": 0.5, "scale": "fraction", "scores": {"shared": shared}}),
                         ("cand", {"score": 50.0, "scores": {"shared": round(shared + gain, 1)}})):
            rows.append(_row(task, arm, int(key.rsplit("#", 1)[1]), outcome=own))
    return rows


def test_a_named_score_is_asked_in_its_own_linear_units():
    """`outcome.scale` is the scale of the outcome's own score. A score in `outcome.scores` is linear, so the gate
    compares on it whatever the own scores' scales are, and the own scores on two scales are still refused."""
    answer = ask(_two_scales(), TASKS, "base", "cand", rule="score:shared")
    assert (answer["action"], answer["gate"]["unit"], answer["pairs"]["scored"]) == ("adopt", "linear", 8)
    assert answer["gate"]["comparison"]["gain"]["mean"] == pytest.approx(0.3, abs=0.01)
    assert ask(_two_scales(), TASKS, "base", "cand", rule="score:shared", margin=0.05)["margin"]["p_no_worse"] >= 0.95
    with pytest.raises(ValueError, match=r"mix score scales \(fraction: 8 base and 0 candidate runs; linear: 0 base "
                                         r"and 8 candidate runs\)"):
        ask(_two_scales(), TASKS, "base", "cand", rule="score:judge")


def test_a_margin_of_1_or_more_on_a_fraction_score_is_compares_refusal():
    rows = [dict(row, outcome={**row["outcome"], "scale": "fraction"}) for row in _costed(2)]
    with pytest.raises(ValueError, match="loss_margin 1: a fraction score moves by less than 1"):
        ask(rows, TASKS, "base", "cand", margin=1)
