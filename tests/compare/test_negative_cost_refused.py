"""A negative dollar cost, or a token count that is negative or not a whole number, is an input error.

Every reader of a run's cost for a decision passes through compare's run reader (`compare.observe`, and the
list reader under `compare.paired` and the gate): there such a
run is refused with a ValueError naming the run and the field, where before it was kept as a number, left out
of the cost model and not counted as unpriced, with no message. A NaN or infinite dollar cost is no dollar
cost, counted and named as one, on every input form (harness-runs rows already read it so). 0 is a cost.
The importers refuse these values before anything is written (the rows check and the OCP schema). Synthetic
runs only.
"""

from __future__ import annotations

import copy
import math

import pytest

from loopmath import compare
from loopmath.compare import Observation, paired
from loopmath.gate import core as gate_core
from tests.belief import simdata

NEG = "a negative dollar cost"
WHOLE = "a token count is a whole number"


# ---------------------------------------------------------------- inputs
def obs(arm, costs, *, ok=True, tokens=None):
    return [Observation(f"t{i}", arm, ok, u, tokens=None if tokens is None else tokens[i], run=f"{arm}{i}")
            for i, u in enumerate(costs)]


def row(arm, i, usd, score, *, tokens=None):
    return {"schema": compare.HARNESS_RUNS_SCHEMA, "id": f"{arm}-{i}", "task_id": f"t{i}", "arm": arm,
            "outcome": {"name": "judge", "score": score},
            "cost": {"usd": usd, "tokens": tokens or {"input": 600, "cache_read": 300, "output": 100}},
            "started_at": "2026-01-15T10:00:00-08:00", "ended_at": "2026-01-15T10:05:00-08:00"}


def rows(arm, costs, shift=0.0, **kw):
    return [row(arm, i, u, 50.0 + i + shift, **kw) for i, u in enumerate(costs)]


def doc(run_id, task_id, verdict, usd, *, arm=None, field="usd", every=False):
    d = copy.deepcopy(simdata.simulate(1, seed=11, prefix="run_d")[0][0])
    d["run"]["id"] = run_id
    d["run"]["task"]["id"] = task_id
    d["run"]["signals"] = [{"id": f"sig_{run_id}", "kind": "verdict", "name": "tests", "value": verdict,
                            "observed_at": "2026-01-15T11:00:00-08:00", "tier": "verified"}]
    if arm:
        d["run"]["labels"] = {"arm": arm}
    for a in d["attempts"]:
        a["status"] = "done"
        a["cost"] = {"usd": 1.0 / len(d["attempts"]), "basis": "measured"}
    for a in d["attempts"] if every else d["attempts"][:1]:  # the figure under test: the first attempt's, or all
        a["cost"][field] = usd
    return d


def docs(arm, costs, **kw):
    return [doc(f"run_{arm}{i}", f"t{i}", "pass", u, arm=arm, **kw) for i, u in enumerate(costs)]


def refused(match_run, field, why, f):
    with pytest.raises(ValueError) as exc:
        f()
    msg = str(exc.value)
    assert match_run in msg and field in msg and why in msg, msg
    return msg


# ---------------------------------------------------------------- compare.paired and observe
# every candidate cost at -1 (the first run read is refused), or one (that run is refused)
CANDS = pytest.mark.parametrize("costs,at", [([-1.0] * 4, 0), ([1.0, -1.0, 1.0, 1.0], 1)],
                                ids=["every-cand", "one-cand"])


@CANDS
def test_a_negative_dollar_cost_on_an_observation_is_refused_by_name(costs, at):
    refused(f"cand{at}", "usd", NEG, lambda: paired(obs("base", [1.0] * 4), obs("cand", costs), rule="accept"))


@CANDS
def test_a_negative_dollar_cost_on_a_row_is_refused_by_name(costs, at):
    msg = refused(f"candidate-{at}", "cost.usd", NEG,
                  lambda: paired(rows("base", [1.0] * 4), rows("candidate", costs, 10.0), rule="score:judge"))
    assert "-1" in msg


@CANDS
def test_a_negative_dollar_cost_on_an_ocp_attempt_is_refused_by_name(costs, at):
    refused(f"run_cand{at}", "attempts[0].cost.usd", NEG,
            lambda: paired(docs("base", [1.0] * 4), docs("cand", costs), rule="tests"))


def test_a_negative_attempt_inside_a_positive_run_total_is_refused_by_name():
    from loopmath.store.runs import run_cost

    cand = docs("cand", [1.0, -0.1, 1.0, 1.0])  # attempt 0 at -0.1, the other five at 1/6: the run's total is above 0
    assert run_cost(cand[1])["usd"] > 0
    refused("run_cand1", "attempts[0].cost.usd", NEG, lambda: paired(docs("base", [1.0] * 4), cand, rule="tests"))


def test_observe_refuses_a_negative_dollar_cost_on_each_input_form():
    refused("c0", "usd", NEG, lambda: compare.observe(Observation("t0", "cand", True, -0.5, run="c0")))
    refused("candidate-0", "cost.usd", NEG, lambda: compare.observe(row("candidate", 0, -0.5, 50.0), "score:judge"))
    refused("run_c0", "attempts[0].cost.usd", NEG, lambda: compare.observe(doc("run_c0", "t0", "pass", -0.5), "tests"))


@pytest.mark.parametrize("bad", [-5, 2.5, float("nan")], ids=["negative", "fraction", "nan"])
def test_a_token_count_that_is_negative_or_not_whole_is_refused_by_name(bad):
    good = [1000] * 4
    refused("cand2", "tokens", WHOLE, lambda: paired(obs("base", [1.0] * 4, tokens=good),
                                                    obs("cand", [1.0] * 4, tokens=[1000, 1000, bad, 1000]),
                                                    rule="accept"))
    toks = [None, None, {"input": bad, "output": 10}, None]
    cand = [row("candidate", i, 1.0, 60.0 + i, tokens=t) for i, t in enumerate(toks)]
    refused("candidate-2", "cost.tokens.input", WHOLE,
            lambda: paired(rows("base", [1.0] * 4), cand, rule="score:judge"))
    cand = docs("cand", [1.0] * 4)
    cand[2]["attempts"][1]["cost"]["output_tokens"] = bad
    refused("run_cand2", "attempts[1].cost.output_tokens", WHOLE,
            lambda: paired(docs("base", [1.0] * 4), cand, rule="tests"))


def test_a_negative_token_stream_inside_a_positive_total_is_refused_by_name():
    streams = {"input": -100, "output": 500}  # the total, 400, is a valid count; the input stream is not
    cand = obs("cand", [1.0] * 4, tokens=[1000] * 4)
    cand[1] = Observation("t1", "cand", True, 1.0, tokens=400, token_streams=streams, run="cand1")
    refused("cand1", "token_streams.input", WHOLE,
            lambda: paired(obs("base", [1.0] * 4, tokens=[1000] * 4), cand, rule="accept"))
    cand = [row("candidate", i, 1.0, 60.0 + i, tokens=dict(streams) if i == 1 else None) for i in range(4)]
    refused("candidate-1", "cost.tokens.input", WHOLE,
            lambda: paired(rows("base", [1.0] * 4), cand, rule="score:judge"))
    cand = docs("cand", [1.0] * 4)
    cand[1]["attempts"][1]["cost"].update(input_tokens=-100, output_tokens=500)
    refused("run_cand1", "attempts[1].cost.input_tokens", WHOLE,
            lambda: paired(docs("base", [1.0] * 4), cand, rule="tests"))


def test_a_whole_token_count_written_as_a_float_still_reads():
    cand = [row("candidate", i, 1.0, 60.0 + i, tokens={"input": 600.0, "output": 100}) for i in range(4)]
    c = paired(rows("base", [1.0] * 4), cand, rule="score:judge")
    assert c.counts["no_cost"] == {"base": 0, "cand": 0}


@pytest.mark.parametrize("make,rule", [(lambda a, c: obs(a, c), "accept"),
                                       (lambda a, c: rows(a, c, 10.0 if a == "candidate" else 0.0), "score:judge"),
                                       (lambda a, c: docs(a, c, every=True), "tests")], ids=["observation", "row", "ocp"])
def test_zero_stays_a_cost(make, rule):
    cand_arm = "candidate" if rule == "score:judge" else "cand"
    c = paired(make("base", [0.0] * 4), make(cand_arm, [0.0, 0.0, 0.0, 0.0]), rule=rule)
    assert c.counts["no_cost"] == {"base": 0, "cand": 0} and c.counts["cost_pairs"] == 4
    assert c.spent_usd == 0.0 and not c.outcomes_only


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")], ids=["nan", "inf", "-inf"])
@pytest.mark.parametrize("make,rule", [(lambda a, c: obs(a, c), "accept"),
                                       (lambda a, c: rows(a, c, 10.0 if a == "candidate" else 0.0), "score:judge"),
                                       (lambda a, c: docs(a, c), "tests")], ids=["observation", "row", "ocp"])
def test_a_nan_or_infinite_dollar_cost_is_no_dollar_cost_on_every_input_form(make, rule, bad):
    cand_arm = "candidate" if rule == "score:judge" else "cand"
    c = paired(make("base", [1.0] * 4), make(cand_arm, [1.0, bad, 1.0, 1.0]), rule=rule)
    assert c.counts["no_cost"] == {"base": 0, "cand": 1}
    assert c.outcomes_only and math.isfinite(c.spent_usd)
    assert any("1 candidate run has no dollar cost" in r for r in c.reasons), c.reasons
    assert compare.observe(make(cand_arm, [bad])[0], rule).usd is None


def test_check_rule_still_lists_the_rules_that_score_runs_with_a_negative_cost():
    """The rule check names what is there; a cost refusal comes from the comparison, not from that list."""
    with pytest.raises(ValueError) as exc:
        compare.check_rule("score:nope", docs("base", [-1.0]), docs("cand", [1.0]))
    assert "tests" in str(exc.value).split("the rules that score these runs:")[1].split(";")[0]


# ---------------------------------------------------------------- staged rows
def staged(arm, i, score, *, bad=None):
    """A harness-runs row whose cost is given per stage (no row cost); `bad` stands in for stage 1's cost."""
    r = row(arm, i, None, score)
    del r["cost"]
    r["stages"] = [{"role": "planner", "cost": {"usd": 0.01, "tokens": {"input": 1000, "output": 200}}},
                   {"role": "developer", "cost": bad or {"usd": 0.05, "tokens": {"input": 5000, "output": 900}}}]
    return r


def staged_rows(arm, shift=0.0, *, bad_at=None, bad=None):
    return [staged(arm, i, 50.0 + i + shift, bad=bad if i == bad_at else None) for i in range(4)]


@pytest.mark.parametrize("bad,field,why", [
    ({"usd": -0.05}, "stages[1].cost.usd", NEG),
    ({"usd": 0.05, "tokens": {"input": -100, "output": 500}}, "stages[1].cost.tokens.input", WHOLE),
    ({"usd": 0.05, "tokens": {"output": 2.5}}, "stages[1].cost.tokens.output", WHOLE)],
    ids=["usd", "tokens", "fraction"])
def test_a_bad_stage_cost_on_a_staged_row_is_refused_by_name(bad, field, why):
    base, cand = staged_rows("base"), staged_rows("candidate", 10.0, bad_at=1, bad=bad)
    refused("candidate-1", field, why, lambda: paired(base, cand, rule="score:judge"))
    refused("candidate-1", field, why, lambda: compare.observe(cand[1], "score:judge"))
    refused("candidate-1", field, why, lambda: gate_core.decide(base, cand))


def test_a_valid_staged_row_reads_its_stages_summed_dollars():
    from loopmath.harness_runs.rows import check_row

    base, cand = staged_rows("base"), staged_rows("candidate", 10.0)
    assert all(check_row(r) == [] for r in base + cand)
    c = paired(base, cand, rule="score:judge")
    assert c.counts["no_cost"] == {"base": 0, "cand": 0}
    # read as rows whose own cost is the stages' sum, with no token count
    whole = {"usd": math.fsum([0.01, 0.05])}
    summed = [{**r, "cost": whole} for r in rows("base", [None] * 4)]
    summed_cand = [{**r, "cost": whole} for r in rows("candidate", [None] * 4, 10.0)]
    assert c.to_dict() == paired(summed, summed_cand, rule="score:judge").to_dict()
    d = gate_core.decide(base, cand).to_json()
    assert d == gate_core.decide(summed, summed_cand).to_json()
    assert d["cost"]["recorded_usd"] == pytest.approx(8 * 0.06) and d["cost"]["unrecorded"] == 0
    # one stage with no known dollars (here NaN) leaves its whole row with none: unknown, never the smaller sum
    nan = staged_rows("candidate", 10.0, bad_at=1, bad={"usd": float("nan")})
    assert compare.observe(nan[1], "score:judge").usd is None and compare.observe(nan[0], "score:judge").usd == whole["usd"]
    assert paired(base, nan, rule="score:judge").counts["no_cost"] == {"base": 0, "cand": 1}
    assert gate_core.decide(base, nan).to_json()["cost"]["unrecorded"] == 1


# ---------------------------------------------------------------- the gate
@pytest.mark.parametrize("bad,field,why", [({"usd": -1.0}, "cost.usd", NEG),
                                           ({"tokens": {"input": -3, "output": 10}}, "cost.tokens.input", WHOLE)],
                         ids=["usd", "tokens"])
def test_gate_decide_refuses_a_negative_dollar_cost_or_token_count_by_name(bad, field, why):
    cand = rows("candidate", [1.0] * 4, 10.0)
    cand[1]["cost"].update(bad)
    refused("candidate-1", field, why, lambda: gate_core.decide(rows("base", [1.0] * 4), cand))
    # one arm with no scored run: compare is still asked, so the refusal still comes
    unscored = [dict(r, outcome=None) for r in rows("base", [1.0] * 4)]
    refused("candidate-1", field, why, lambda: gate_core.decide(unscored, cand))


@pytest.mark.parametrize("bad", [float("nan"), float("inf")], ids=["nan", "inf"])
def test_gate_decide_counts_a_nan_or_infinite_dollar_cost_as_unrecorded(bad):
    d = gate_core.decide(rows("base", [1.0] * 4), rows("candidate", [1.0, bad, 1.0, 1.0], 10.0)).to_json()
    assert d["cost"]["spent_usd"] is None and d["cost"]["recorded_usd"] == 7.0
    with pytest.raises(ValueError, match="budget_usd needs every run's dollar cost, and 1 of 8 runs has no dollar cost"):
        gate_core.decide(rows("base", [1.0] * 4), rows("candidate", [1.0, bad, 1.0, 1.0], 10.0),
                         gate_core.GatePolicy(budget_usd=100.0))
