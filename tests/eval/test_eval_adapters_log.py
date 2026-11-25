"""The lines of a log to and from the study tables, and the model on a study that came from a log.

The inputs are made by `contracts.builders.build_study`: plain lines with planted qualities, biases and noises.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from loopmath.contracts import builders, state
from loopmath.eval import contracts as C
from loopmath.eval import engine_laplace
from loopmath.eval import fit as FT
from loopmath.eval import model as M
from loopmath.eval.adapters import log as A

PLANTED = builders.Study(
    arms={"base": {"style": 0.4, "facts": 0.5}, "next": {"style": 0.6, "facts": 0.7}},
    inputs={"in 1": -0.1, "in 2": 0.0, "in 3": 0.1},
    judges={"ana": builders.Reader(noise=0.02, by="person", calls=2, minutes=3.0),
            "m1": builders.Reader(noise=0.05, bias=0.1, calls=2, usd=0.01)})
AT = "2026-12-30T00:00:00+00:00"
ITEM = {"schema": C.SCHEMA_ITEMS, "id": "i", "input": "in 1", "component": "style"}


class World:
    """A study as a log holds it: its definition, its run documents and its readings."""

    def __init__(self, planted=PLANTED, seed=0, more=()):
        built = builders.build_study(planted, seed)
        built.lines += more
        self.lines, self.study, self.definition = built.lines, planted.id, builders.study_definition(planted)
        self.documents = {d["run"]["ext"][state.LOG_KEY]["run"]: d for d in builders.to_documents(built)}

    @property
    def readings(self):
        return [r for d in self.documents.values() for r in state.readings_of(d) if r.get("study") == self.study]

    def tables(self, readings=None):
        return A.tables(self.study, self.definition, self.documents, self.readings if readings is None else readings)


def scores(world):
    return [x for x in world.lines if x.get("kind") == "score"]


# Lines to tables.

def test_every_reading_is_a_row_with_what_its_line_says():
    world = World()
    found = world.tables()
    assert found.not_used == [] and len(found.scores) == len(scores(world)) == 48
    given = {x["id"]: x for x in scores(world)}
    for row in found.scores:
        line = given[row["id"]]
        assert (row["run"], row["judge"], row["component"], row["value"], row["rubric"], row["observed_at"]) == tuple(
            line[m] for m in ("run", "judge", "name", "value", "rubric", "at"))
        assert row["step"] == C.FINAL and row.get("cost_usd") == line.get("cost", {}).get("usd")
    assert {(r["input"], r["arm"]) for r in found.runs} == {(i, a) for i in PLANTED.inputs for a in PLANTED.arms}


def test_the_answer_does_not_depend_on_the_order_of_the_readings():
    world = World()
    one, two = world.tables(), world.tables(list(reversed(world.readings)))
    assert one == two


def test_a_call_of_a_judge_on_a_run_is_a_call_of_the_study():
    rows = World().tables().scores
    calls: dict = {}
    for row in rows:
        calls.setdefault(row["call"], set()).add((row["judge"], row["run"], row["step"]))
    assert all(len(where) == 1 for where in calls.values()) and len(calls) == 24  # each call read two components


def test_a_run_that_is_no_run_of_a_study_gives_no_row_and_its_readings_are_named():
    world = World()
    run = scores(world)[0]["run"]
    world.documents[run]["run"].pop("configuration")
    world.documents[run]["run"]["labels"].pop("arm")
    found = world.tables()
    lost = {x["id"] for x in scores(world) if x["run"] == run}
    assert {e["id"] for e in found.not_used} == lost and {e["reason"] for e in found.not_used} == {A.NO_RUN_ROW}
    assert run not in {r["run"] for r in found.runs} and len(found.scores) == 48 - len(lost)


def test_what_a_component_cannot_take_is_named():
    base = {**scores(World())[0], "at": AT}
    more = [{**base, "id": "none", "value": None}, {**base, "id": "linear", "scale": "linear", "range": [0, 5]},
            {**base, "id": "low", "better": "lower"}]
    assert {e["id"]: e["reason"] for e in World(more=more).tables().not_used} == {
        "none": A.NO_SCORE, "linear": A.SCALE, "low": A.DIRECTION}


def test_a_comparison_names_its_runs_by_their_lines():
    world = World()
    first = scores(world)[0]
    a, b = first["run"], next(x["run"] for x in scores(world) if x["run"] != first["run"])
    pair = {"schema": C.SCHEMA_PAIRS, "id": "p1", "a": a, "b": b, "component": "style", "judge": "m1", "call": "pc1",
            "shown_first": "a", "verdict": "b", "rubric": first["rubric"], "observed_at": AT}
    line = {**first, "id": "p1", "judge": "m1", "value": None, "raw": pair, "at": AT}
    found = World(more=[line]).tables()
    assert found.not_used == [] and [(p["a"], p["b"], p["verdict"]) for p in found.pairs] == [(a, b, "b")]


def test_a_broken_record_is_named_with_what_is_wrong():
    first = scores(World())[0]
    raw = {"schema": C.SCHEMA_SCORES, "id": "x", "run": first["run"], "component": "style", "judge": "m1"}
    found = World(more=[{**first, "id": "broken", "value": None, "raw": raw, "at": AT}]).tables()
    assert [e["id"] for e in found.not_used] == ["broken"] and "missing member" in found.not_used[0]["reason"]


# Tables to lines, and back.

def through(given, study="s"):
    """Tables to lines and back, with the runs made by a log and a store."""
    lines = A.to_lines(study, given)
    built = builders.Built([*lines.runs, *lines.scores])
    documents = {d["run"]["ext"][state.LOG_KEY]["run"]: d for d in builders.to_documents(built)}
    readings = [r for d in documents.values() for r in state.readings_of(d)]
    return lines, A.tables(study, lines.definition, documents, readings)


def test_tables_to_lines_and_back_are_the_same():
    given = World().tables()
    _, back = through(given)
    assert back == given


def test_a_study_on_a_log_that_has_its_runs_writes_none_again():
    world = World()
    given = world.tables()
    assert A.to_lines("s", given, None, world.documents).runs == []
    changed = copy.deepcopy(given)
    changed.runs[0]["arm"] = "another"
    made = A.to_lines("s", changed, None, world.documents).runs
    assert [r["id"] for r in made] == [A.line_id("s", "run", changed.runs[0]["run"])]


def row(given, **more):
    return {**given.scores[0], "observed_at": AT, **more}


def test_ids_that_a_log_cannot_hold_and_times_it_does_not_read_go_whole_under_raw():
    given = World().tables()
    odd = [row(given, id="x" * 300, call="c1"), row(given, id="tab\tid", call="c2"),
           row(given, id="short time", call="c3", observed_at="2026-12-30T00:00+00:00"),
           row(given, id="long call", call="c" * 2000)]
    given.scores += [C.validate_score(r) for r in odd]
    lines, back = through(given)
    raw = {line["raw"]["id"] for line in lines.scores if "raw" in line}
    assert raw == {r["id"] for r in odd} and all(len(line["id"]) <= A.MAX_ID for line in lines.scores)
    assert back.not_used == [] and {r["id"]: r for r in back.scores} == {r["id"]: r for r in given.scores}


def test_a_correction_that_a_log_would_refuse_goes_whole_under_raw():
    given = World().tables()
    old = given.scores[0]
    other = next(r for r in given.scores if r["judge"] != old["judge"])
    fine = row(given, id="fine", call="c1", replaces=old["id"])
    crossed = row(given, id="crossed", call="c2", replaces=other["id"])
    given.scores += [fine, crossed]
    lines, back = through(given)
    held = {A.own_id("s", "score", line["id"]): line for line in lines.scores}
    assert held["fine"]["replaces"] == A.line_id("s", "score", old["id"]) and "raw" not in held["fine"]
    assert held["crossed"]["raw"]["replaces"] == other["id"] and held["crossed"]["value"] is None
    assert {r["id"]: r for r in back.scores} == {r["id"]: r for r in given.scores}


def test_two_studies_never_share_a_line():
    names = {(study, kind, ident): A.line_id(study, kind, ident) for study in ("a", "a/score", "a%2Fscore", "a/b")
             for kind in ("run", "score", "pair") for ident in ("x", "score/x", "b/score/x")}
    assert len(set(names.values())) == len(names)
    for (study, kind, ident), name in names.items():
        assert A.own_id(study, kind, name) == ident
    assert A.own_id("a", "score", "b/score/x") is None


@pytest.mark.parametrize("change, said", [
    (lambda d: d.pop("rubric"), 'missing member "rubric"'), (lambda d: d.pop("judges"), 'missing member "judges"'),
    (lambda d: d.update(runs={}), "not a list"), (lambda d: d["rubric"].update(components=[]), "rubric"),
    (lambda d: d.update(items=[ITEM, ITEM]), "given twice")])
def test_a_broken_definition_is_refused(change, said):
    definition = copy.deepcopy(World().definition)
    change(definition)
    with pytest.raises(C.ContractError) as info:
        A.definition_of(definition)
    assert said in str(info.value)
    with pytest.raises(C.ContractError):
        A.definition_of([])


def test_a_run_or_an_item_with_other_content_is_refused():
    given = World().tables()
    before = A.to_lines("s", given).definition
    given.runs[0] = {**given.runs[0], "cost_usd": 4.0}
    with pytest.raises(C.ContractError, match="already with other content"):
        A.to_lines("s", given, before)


# The model on a study of a log.

def study_of(found):
    return C.Study(Path("."), found.runs, found.scores, found.pairs, found.items)


def test_the_design_of_a_study_of_a_log_counts_what_it_holds():
    found = World().tables()
    design = M.build(study_of(found), found.rubric, found.judges)
    assert design.counts["readings_used"] == design.counts["readings"] == 48 and design.notes == []
    states = {(t["term"], t["judge"], t["dimension"]): t["count"] for t in design.terms}
    assert states["sigma", "m1", "final/style"] == 6 and states["tau", "m1", "final/style"] == 6


def test_the_fit_of_a_study_of_a_log_finds_what_was_planted():
    planted = builders.Study(arms={"base": {"style": 0.40}, "next": {"style": 0.60}},
                             inputs={f"in {n}": 0.04 * (n % 5 - 2) for n in range(20)}, run_sd=0.05,
                             judges={"ana": builders.Reader(noise=0.03, by="person"),
                                     "m1": builders.Reader(noise=0.05, bias=0.10, calls=2)})
    found = World(planted, seed=3).tables()
    design = M.build(study_of(found), found.rubric, found.judges)
    _, draws = FT.fit_design(design, seed=0, engine="laplace")
    for a, name in enumerate(("base", "next")):
        mean, sd = draws["mu"][:, a, 0].mean(), draws["mu"][:, a, 0].std()
        assert abs(mean - planted.arms[name]["style"]) < 3 * sd and sd < 0.05
    bias = draws["bias"][:, design.index["judges"].index("m1"), 0]
    assert abs(bias.mean() - 0.10) < 3 * bias.std() and np.all(draws["bias"][:, 0, 0] == 0.0)
