"""Readings: where they come from, which are used, and the way to a signal and back."""

import random

import pytest

from loopmath.contracts import readings as rd
from loopmath.contracts import testing
from loopmath.contracts.testing import a_row, a_score, an_experiment

LINEAR = {"scoring": [{"name": "quality", "scale": "linear", "range": [1, 5], "better": "higher"},
                      {"name": "speed", "scale": "fraction"}], "goal": {"kind": "best_under_cost", "score": "quality"},
          "judges": [{"id": "j1", "by": "model", "score": "quality"}, {"id": "ana", "by": "person"},
                     {"id": "outcome", "by": "program"}]}


def linear(**more):
    return an_experiment(**{**LINEAR, **more})


def reading(ident="s-1", run="r-1", **more):
    held = {k: v for k, v in a_score(ident, run).items() if k not in ("schema", "kind")}
    return {**held, "scale": "linear", "range": [1, 5], "value": 3, **more}


def why(experiment, **more):
    used, skipped = rd.select([reading(**more)], experiment)
    assert len(used) + len(skipped) == 1
    return skipped[0]["why"] if skipped else None


# A row's outcome.


def outcome(held, experiment=None, **more):
    row = a_row("r-1", experiment="exp-1", arm="old", ended_at=testing.AT, outcome=held, **more)
    return [{k: v for k, v in r.items() if k in ("judge", "name", "value", "scale", "range", "better")}
            for r in rd.from_outcome(row, experiment or linear())]


@pytest.mark.parametrize("held, wanted", [
    ({"accepted": True}, [("outcome", "quality", 1, "fraction", None)]),
    ({"accepted": False, "by": "tests"}, [("tests", "quality", 0, "fraction", None)]),
    ({"accepted": None}, []),
    ({"score": 4}, [("outcome", "quality", 4, "linear", [1, 5])]),
    ({"score": None}, [("outcome", "quality", None, "linear", [1, 5])]),
    ({"score": 0.4, "scale": "fraction", "judge": "j1"}, [("j1", "quality", 0.4, "fraction", None)]),
    ({"score": 4, "name": "quality", "scores": {"quality": 4, "speed": 0.5}},
     [("outcome", "quality", 4, "linear", [1, 5]), ("outcome", "speed", 0.5, "fraction", None)]),
    ({"judges": [{"id": "j1", "score": 2}, {"id": "ana", "score": None}]},
     [("j1", "quality", 2, "linear", [1, 5]), ("ana", "quality", None, "linear", [1, 5])]),
    ({"accepted": True, "by": "tests", "score": 4, "judge": "j1", "judges": [{"id": "ana", "score": 5}]},
     [("tests", "quality", 1, "fraction", None), ("j1", "quality", 4, "linear", [1, 5]),
      ("ana", "quality", 5, "linear", [1, 5])]),
    ({}, []),
])
def test_a_row_gives_readings(held, wanted):
    assert [(r["judge"], r["name"], r["value"], r.get("scale"), r.get("range")) for r in outcome(held)] == wanted


def test_the_id_the_time_and_the_judge_of_a_reading_on_the_row():
    row = a_row("r-1", experiment="exp-1", arm="old", started_at="2026-11-01T00:00:00+00:00",
                ended_at="2026-11-01T01:00:00+00:00",
                outcome={"score": 4, "judge": "j1", "judges": [{"id": "ana", "score": 5,
                                                                "observed_at": "2026-11-05T00:00:00+00:00"}]})
    found = rd.from_outcome(row, linear())
    assert [(r["id"], r["at"]) for r in found] == [("r-1#outcome/j1/quality", "2026-11-01T01:00:00+00:00"),
                                                   ("r-1#outcome/ana/quality", "2026-11-05T00:00:00+00:00")]
    assert rd.from_outcome({**row, "experiment": None}, None) == []


def test_a_judge_that_is_twice_on_a_row_gives_two_readings():
    def item(value, day, judge="j1"):
        return {"id": judge, "score": value, "observed_at": f"2026-11-{day:02d}T00:00:00+00:00"}

    def read(outcome):
        row = a_row("r-1", experiment="exp-1", arm="old", ended_at=testing.AT, outcome=outcome)
        return rd.from_outcome(row, an_experiment())

    for days in ((2, 3), (3, 2)):
        found = read({"judges": [item(0.2, days[0]), item(0.8, days[1])]})
        assert [(r["id"], r["value"]) for r in found] == [("r-1#outcome/j1/quality", 0.2),
                                                          ("r-1#outcome/j1/quality/0002", 0.8)]
        used, skipped = rd.select(found, an_experiment())
        assert [u["value"] for u in used] == [0.8 if days[1] == 3 else 0.2]
        assert [s["why"] for s in skipped] == [rd.REPEAT]
        assert [rd.from_signal(rd.to_signal(r)) for r in found] == found
    many = read({"score": 0.1, "judge": "j1", "judges": [{"id": "j1", "score": n / 100} for n in range(12)]})
    assert len({r["id"] for r in many}) == len(many) == 13
    assert rd.select(many, an_experiment())[0][0]["value"] == 0.11, "of those at one time, the last in the row"
    odd = read({"judges": [{"id": "j1/quality", "score": 0.1}, {"id": "j1", "score": 0.2}, {"id": "j1", "score": 0.3},
                           {"id": "j1/quality", "score": 0.4}]})
    assert len({r["id"] for r in odd}) == 4
    assert read({"judges": [item(0.4, 2)]})[0]["id"] == "r-1#outcome/j1/quality", "one alone has the plain id"


def test_the_direction_comes_from_the_row_then_from_the_experiment():
    lower = linear(scoring=[{"name": "quality", "scale": "linear", "range": [1, 5], "better": "lower"}])
    assert outcome({"score": 4}, lower)[0]["better"] == "lower"
    assert outcome({"score": 4, "better": "higher"}, lower)[0]["better"] == "higher"


# Which readings are used.


def test_a_reading_that_is_used():
    used, skipped = rd.select([reading(sd=0.4)], linear())
    assert not skipped and used == [{"run": "r-1", "judge": "j1", "by": "model", "name": "quality", "value": 0.5,
                                     "sd": 0.1, "at": testing.AT, "ids": ["s-1"], "criteria": {}, "partial": False,
                                     "rubric": None, "call": None}]


@pytest.mark.parametrize("more, says", [
    ({"study": "st-1"}, rd.STUDY), ({"judge": "bob"}, rd.JUDGE), ({"name": "tone"}, rd.NAME),
    ({"name": "speed", "scale": "fraction", "range": None, "value": 0.5}, rd.OTHER),
    ({"scale": "fraction", "range": None, "value": 0.5}, rd.SCALE), ({"range": [1, 10]}, rd.SCALE),
    ({"better": "lower"}, rd.DIRECTION), ({"value": None}, rd.NULL), ({"value": 9}, rd.OUTSIDE),
])
def test_a_reading_that_is_not_used_says_why(more, says):
    assert why(linear(), **more) == says


def test_a_study_never_feeds_an_experiment():
    app = _app()
    rows = [a_row(f"r-{i}", experiment="exp-1", arm="old", pair=f"t{i}#1", task_id=f"t{i}") for i in (1, 2)]
    assert app.log.append([*rows, a_score("s-1", "r-1", study="st-1", value=1.0), a_score("s-2", "r-2", value=0.2)]).ok
    from loopmath.contracts import pipeline

    seen = pipeline.look(app, "exp-1")
    assert seen.state.scored == {"r-2"} and [s["why"] for s in seen.state.skipped] == [rd.STUDY]


def _app():
    from loopmath.app import build
    from loopmath.contracts import builders

    app = build({n: "fake" for n in ("log", "store", "engine", "policy", "scorer", "designer", "describer")})
    testing.define(app, testing.a_truth(), builders.Plan())
    return app


@pytest.mark.parametrize("call", [None, "2"])
def test_the_newest_of_a_call_and_the_rest_listed(call):
    more = {"call": call} if call else {}
    given = [reading("s-1", at="2026-11-02T00:00:00+00:00", value=1, **more), reading("s-2", value=2,
             at="2026-11-02T03:00:00+02:00", **more), reading("s-3", value=5, at="2026-11-01T23:00:00+00:00", **more)]
    for _ in range(6):
        random.Random(_).shuffle(given)
        used, skipped = rd.select(given, linear())
        assert [(u["ids"], u["call"]) for u in used] == [(["s-2"], call)]
        assert [(s["id"], s["why"]) for s in skipped] == [("s-1", rd.REPEAT), ("s-3", rd.REPEAT)]


def test_each_call_and_each_version_of_the_rubric_is_an_item_of_its_own():
    """Stage 3: what a judge said of a run in each call reaches the scorer, with the version of the rubric it read
    under. The scorer averages the calls, and takes two versions for two judges."""
    late = "2026-11-02T05:00:00+00:00"
    given = [reading("s-1", value=1), reading("s-2", call="2", value=2), reading("s-3", call="2", value=5, at=late),
             reading("s-4", call="2", rubric="r@2", value=3), reading("s-5", rubric="r@2", value=4),
             reading("s-6", call="3", value=1, replaces="s-1", at=late)]
    for _ in range(6):
        random.Random(_).shuffle(given)
        used, skipped = rd.select(given, linear())
        assert [(u["ids"], u["rubric"], u["call"], u["value"]) for u in used] == [
            (["s-3"], None, "2", 1.0), (["s-6"], None, "3", 0.0), (["s-5"], "r@2", None, 0.75), (["s-4"], "r@2", "2", 0.5)]
        assert [(s["id"], s["why"]) for s in skipped] == [("s-1", rd.REPLACED), ("s-2", rd.REPEAT)]


def test_a_correction_is_used_in_place_of_what_it_replaces():
    given = [reading("s-1", value=1), reading("s-2", value=5, replaces="s-1", at="2026-11-01T00:00:00+00:00")]
    used, skipped = rd.select(given, linear())
    assert used[0]["ids"] == ["s-2"] and skipped[0]["why"] == rd.REPLACED


def test_a_correction_in_a_study_replaces_nothing_of_the_experiment():
    later = reading("s-2", value=1, replaces="s-1", study="st-1", at="2026-11-03T00:00:00+00:00")
    given = [reading("s-1", value=5), later]
    for order in (given, given[::-1]):
        used, skipped = rd.select(order, linear())
        assert used[0]["ids"] == ["s-1"] and [(s["id"], s["why"]) for s in skipped] == [("s-2", rd.STUDY)]
    other = [reading("s-1", "r-1"), reading("s-2", "r-2", replaces="s-1")]
    assert len(rd.select(other, linear())[0]) == 2, "a reading of another run is another reading"


def test_two_judges_are_two_readings():
    used, skipped = rd.select([reading("s-1"), reading("s-2", judge="ana", by="person")], linear())
    assert [u["judge"] for u in used] == ["ana", "j1"] and not skipped


def test_criteria_make_a_total():
    given = [reading("s-1", criterion="tone", value=5, sd=0.4), reading("s-2", criterion="facts", value=1, sd=0.8)]
    used, _ = rd.select(given, linear())
    assert used[0]["value"] == 0.5 and used[0]["criteria"] == {"facts": 0.0, "tone": 1.0} and not used[0]["partial"]
    assert used[0]["sd"] == pytest.approx((0.25 * 0.01 + 0.25 * 0.04) ** 0.5)
    used, _ = rd.select(given, linear(criteria={"tone": 3, "facts": 1}))
    assert used[0]["value"] == 0.75


def test_a_judge_that_gave_some_of_the_criteria():
    weighed = linear(criteria={"tone": 3, "facts": 1, "length": 4})
    used, skipped = rd.select([reading("s-1", criterion="tone", value=5), reading("s-2", criterion="facts", value=1)],
                              weighed)
    assert used[0]["value"] == 0.75 and used[0]["partial"] and not skipped
    assert "criteria_partial" in {w["code"] for w in rd.skipped_warnings(skipped, used)}


def test_criteria_of_no_weight_give_no_quality():
    weighed = linear(criteria={"tone": 1, "facts": 0})
    for given in ([reading("s-1", criterion="facts", value=5)], [reading("s-1", criterion="length", value=5)]):
        used, skipped = rd.select(given, weighed)
        assert not used and [s["why"] for s in skipped] == [rd.WEIGHT]
        assert [w["code"] for w in rd.skipped_warnings(skipped, used)] == ["reading_skipped"]
    used, skipped = rd.select([reading("s-1", criterion="facts", value=5), reading("s-2", criterion="tone", value=1)],
                              weighed)
    assert used[0]["value"] == 0.0 and used[0]["criteria"] == {"facts": 1.0, "tone": 0.0} and not skipped


def test_a_total_is_used_in_place_of_its_criteria():
    used, skipped = rd.select([reading("s-1", value=4), reading("s-2", criterion="tone", value=1)], linear())
    assert used[0]["ids"] == ["s-1"] and used[0]["value"] == 0.75 and used[0]["criteria"] == {"tone": 0.0}
    assert [s["why"] for s in skipped] == [rd.TOTAL]


def test_lower_is_better():
    lower = linear(scoring=[{"name": "quality", "scale": "linear", "range": [1, 5], "better": "lower"}])
    used, _ = rd.select([reading(value=2, better="lower", sd=0.4)], lower)
    assert used[0]["value"] == 0.75 and used[0]["sd"] == 0.1


def test_a_run_every_judge_gave_null_has_no_score_and_is_not_waited_for():
    from loopmath.contracts import pipeline

    app = _app()
    assert app.log.append([a_row("r-1", experiment="exp-1", arm="old", pair="t1#1"),
                           a_row("r-2", experiment="exp-1", arm="new", pair="t1#1"),
                           a_score("s-1", "r-1", value=None)]).ok
    state = pipeline.look(app, "exp-1").state
    assert state.no_score == {"r-1"} and state.waiting() == ["r-2"]


def test_where_values_of_a_group_are_listed_is_a_reason_a_person_can_read():
    for text in (rd.STUDY, rd.JUDGE, rd.NAME, rd.OTHER, rd.SCALE, rd.DIRECTION, rd.OUTSIDE, rd.REPLACED, rd.NULL,
                 rd.REPEAT, rd.TOTAL):
        assert " " in text and text == text.strip()


# A reading as a signal.


READINGS = [
    reading(), reading(sd=0.3, by="person", criterion="tone", rubric="r@2", call="1", step="draft", item="i-1",
                       assignment="a-1", cost={"usd": 0.004, "minutes": 3}, study="st-1", better="lower"),
    reading(value=None), reading(value=0.1 + 0.2, scale="fraction", range=None),
    reading(raw={"kind": "comparison", "runs": ["r-1", "r-2"], "said": "first"}, ext={"x": 1}, colour="blue"),
    reading("x" * 900), reading(at=None), {k: v for k, v in reading().items() if k != "better"},
    reading(at="2026-11-02T03:00:00.123456+05:30"), reading("r-1#outcome/j1/quality"),
]


@pytest.mark.parametrize("given", READINGS)
def test_a_signal_gives_the_reading_back(given):
    given = {k: v for k, v in given.items() if v is not None or k in ("value", "at")}
    assert rd.from_signal(rd.to_signal(given)) == given


def test_a_signal_of_another_is_no_reading():
    assert rd.from_signal({"id": "s", "kind": "score", "name": "quality", "value": 1}) is None
    assert rd.from_signal({"id": "s", "ext": {"dev.loopmath.judge": {"range": [0, 1]}}}) is None
    assert rd.from_signal(None) is None


def signal(**more):
    return {"id": "g-1", "kind": "score", "name": "quality", "value": 4, "scale": "linear", "better": "higher",
            "observed_at": testing.AT, "tier": "reported", "source": {"kind": "judge", "ref": "j1"},
            "ext": {"dev.loopmath.judge": {"range": [1, 5]}}, **more}


def test_a_judges_score_on_a_document_is_a_reading():
    found = rd.from_signal(signal(), "r-7", linear())
    assert found == {"id": "g-1", "run": "r-7", "judge": "j1", "name": "quality", "value": 4, "at": testing.AT,
                     "better": "higher", "scale": "linear", "range": [1, 5]}
    assert rd.select([found], linear())[0][0]["value"] == 0.75
    bare = {k: v for k, v in signal().items() if k not in ("scale", "better", "ext")}
    assert rd.from_signal(bare, "r-7", linear()) == found, "what it does not say is the experiment's"
    person = rd.from_signal(signal(source={"kind": "user", "ref": "ana"}), "r-7", linear())
    assert person["by"] == "person" and person["judge"] == "ana"
    ours = rd.to_signal({**found, "run": "r-1"})
    assert rd.from_signal(ours, "r-7", linear())["run"] == "r-7", "the run is the one whose line names the document"


@pytest.mark.parametrize("more", [{"kind": "verdict", "value": "accept"}, {"source": {"kind": "ci", "ref": "j1"}},
                                  {"source": {"kind": "judge"}}, {"source": {"kind": "judge", "ref": ""}},
                                  {"source": None}, {"value": "4"}, {"value": True}])
def test_another_signal_of_a_document_is_no_reading(more):
    assert rd.from_signal(signal(**more), "r-7", linear()) is None
