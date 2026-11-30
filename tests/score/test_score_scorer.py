"""The scorer: the contract class, the same numbers as the judge fit, planted judges over 20 seeds, the cut to the range,
the fallback, and runs with few readings."""

import math

import numpy as np
import pytest

from loopmath.app import build
from loopmath.contracts import builders, pipeline, testing
from loopmath.contracts import state as st
from loopmath.contracts.interfaces import ScoreInput
from loopmath.contracts.lines import outcome_id
from loopmath.flows import judges
from loopmath.score import JudgeScorer
from loopmath.score.scorer import ROUNDING
from tests.flows.test_flow_judges import corpus, flow_folder

EXPERIMENT = testing.an_experiment()


class TestJudgeScorer(testing.ScorerContract):
    def make(self):
        return JudgeScorer()


def run(ident, arm="a", task="t", block=None):
    return {"id": ident, "arm": arm, "task": task, "block": block}


def reading(run, judge, value, sd=None, by="model"):
    """A used reading, as `contracts.readings.select` gives it."""
    return {"run": run, "judge": judge, "by": by, "name": "quality", "value": value, "sd": sd, "at": testing.AT,
            "ids": [f"s-{run}-{judge}"], "criteria": {}, "partial": False}


def score(runs, readings):
    return JudgeScorer().score(ScoreInput(EXPERIMENT, tuple(runs), tuple(readings)))


def carried(runs, readings):
    """The estimate and sd of each run as the judge fit gives them, with nothing cut."""
    fit = judges.fit_readings(runs, readings, "quality")
    return {ident: (row["unpooled"], row["unpooled_sd"]) for ident, row in fit["runs"].items()}


def codes(result):
    return [w["code"] for w in result.warnings]


# The numbers.


def test_the_numbers_are_those_of_the_flow_fit(tmp_path):
    folder = flow_folder(tmp_path / "lit-brief")
    docs = corpus(folder, 1)
    fit = judges.fit(folder.flow, docs)
    runs, readings = [], []
    for doc in docs:
        held = doc["run"]
        runs.append(run(held["id"], held["flow"]["arm"], held["task"]["id"]))
        for s in held["signals"]:
            if s.get("kind") == "score" and s.get("name") == "quality" and s["source"]["kind"] in ("judge", "user"):
                readings.append(reading(held["id"], s["source"]["ref"], s["value"],
                                        by="person" if s["source"]["kind"] == "user" else "model"))
    assert fit["calibrated"] and len(fit["runs"]) == len(runs) == 200
    result = score(runs, readings)
    inside = [i for i, row in fit["runs"].items() if 0 <= row["unpooled"] <= 1]
    assert len(inside) > 100 and set(result.quality) == set(fit["runs"])
    for ident, row in fit["runs"].items():
        value, sd = result.quality[ident]
        assert value == min(1.0, max(0.0, row["unpooled"])) and sd == row["unpooled_sd"]
    assert set(result.cut) == set(fit["runs"]) - set(inside)
    assert result.judges == {row["id"]: {"bias": row["bias"], "noise": row["noise"], "readings": row["n"]}
                             for row in fit["judges"]}


def test_planted_biases_and_noises_are_covered():
    """Over seeds 1 to 20 each of the five planted values is in the fit's 90% interval in at least 16. The scorer gives
    that fit's mean of each, and the average of those is close to the planted value."""
    people = {"j1": builders.Reader(bias=0.05, noise=0.08), "j2": builders.Reader(bias=-0.03, noise=0.12),
              "ana": builders.Reader(noise=0.03, by="person", share=0.3)}
    truth = builders.Truth(arms={"old": builders.Arm(0.5, base=True), "new": builders.Arm(0.55)},
                           tasks=builders.task_shifts([f"t{k}" for k in range(10)], 0.05, 1), judges=people, run_sd=0.1)
    planted = {("j1", "bias"): 0.05, ("j2", "bias"): -0.03, ("j1", "noise"): 0.08, ("j2", "noise"): 0.12,
               ("ana", "noise"): 0.03}
    held, middle = dict.fromkeys(planted, 0), {key: [] for key in planted}
    for seed in range(1, 21):
        app = build()
        assert builders.build_log(truth, builders.Plan(blocks=5), seed).put(app.log).ok
        pipeline.refresh(app)
        found = app.store.experiment("exp-1")
        state = st.loop_state(app.store, found)
        runs = [run(i, r.arm, r.task, state.counted[i].block) for i, r in state.runs.items()]
        result = JudgeScorer().score(ScoreInput(found, tuple(runs), tuple(state.used)))
        fit = {row["id"]: row for row in judges.fit_readings(runs, state.used, "quality")["judges"]}
        for (judge, what), value in planted.items():
            lo, hi = fit[judge][f"{what}_90"]
            held[judge, what] += lo <= value <= hi
            middle[judge, what].append(result.judges[judge][what])
            assert result.judges[judge][what] == fit[judge][what]
        assert result.judges["ana"]["bias"] == 0.0
    assert all(n >= 16 for n in held.values()), held
    assert all(abs(np.mean(middle[key]) - value) < 0.02 for key, value in planted.items())


# The range.


def test_a_quality_outside_the_range_is_cut_and_keeps_its_sd():
    runs = [run(f"r{i}") for i in range(7)]
    readings = [reading(f"r{i}", judge, value) for i in range(6) for judge, value in (("j1", 0.2), ("j2", 0.8))]
    readings.append(reading("r6", "j1", 1.0))
    value, sd = carried(runs, readings)["r6"]
    assert value == pytest.approx(1.27, abs=0.005)
    result = score(runs, readings)
    assert result.quality["r6"] == (1.0, sd) and result.cut == ("r6",)
    assert codes(result) == ["quality_cut"] and result.warnings[0]["count"] == 1
    for ident, pair in carried(runs, readings).items():
        assert ident == "r6" or result.quality[ident] == pair


def test_below_the_range_is_cut_too():
    runs = [run(f"r{i}") for i in range(7)]
    readings = [reading(f"r{i}", judge, value) for i in range(6) for judge, value in (("j1", 0.2), ("j2", 0.8))]
    readings.append(reading("r6", "j2", 0.0))
    assert carried(runs, readings)["r6"][0] < -0.2
    result = score(runs, readings)
    assert result.quality["r6"][0] == 0.0 and result.cut == ("r6",)


def moved_to(monkeypatch, real=judges.fit_readings, **values):
    """The judge fit, with the estimates of some runs moved to the values given."""

    def moved(*given):
        fit = real(*given)
        for ident, value in values.items():
            fit["runs"][ident]["unpooled"] = value
        return fit

    monkeypatch.setattr(judges, "fit_readings", moved)


@pytest.mark.parametrize("off", [0.0, 2.2204460492503131e-16, 1e-12, 1e-9, 1e-3])
def test_every_run_that_is_cut_by_more_than_rounding_is_listed(monkeypatch, off):
    moved_to(monkeypatch, r0=1.0 + off, r1=-off)
    result = score([run("r0"), run("r1")], [reading("r0", "j1", 1.0), reading("r1", "j1", 0.0)])
    assert (result.quality["r0"][0], result.quality["r1"][0]) == (1.0, 0.0)
    cut = off > ROUNDING
    assert result.cut == (("r0", "r1") if cut else ()) and codes(result) == (["quality_cut"] if cut else [])


def test_a_quality_one_float_step_past_the_range_is_not_called_cut(monkeypatch):
    """Found at integration: the order of the runs moves the fit's last digit, so a judge that reads 1.0 gave a quality
    of 1.0000000000000002 in some plays and a warning with it."""
    readings = [reading("r0", "j1", 1.0), reading("r1", "j1", 0.0)]
    for high, low in ((1.0 + 1e-15, -1e-15), (1.0000000000000002, -5e-324)):
        moved_to(monkeypatch, r0=high, r1=low)
        result = score([run("r0"), run("r1")], readings)
        assert (result.quality["r0"][0], result.quality["r1"][0]) == (1.0, 0.0)
        assert result.cut == () and "quality_cut" not in codes(result)
    moved_to(monkeypatch, r0=1.2, r1=-1e-15)
    result = score([run("r0"), run("r1")], readings)
    assert result.quality["r0"][0] == 1.0 and result.cut == ("r0",)
    assert codes(result) == ["quality_cut"] and result.warnings[0]["count"] == 1


def test_a_quality_within_rounding_of_an_end_is_put_on_it(monkeypatch):
    """Found by the kit: the fit gave 1.0 in one play and a float step less in another, from the same readings, and the
    engine read the two as different evidence. A quality twice `ROUNDING` from an end is left as it is."""
    near = {"r0": float(np.nextafter(1.0, 0.0)), "r1": 1.0 - 2 ** -52, "r2": float(np.nextafter(1.0, 2.0)),
            "r3": 5e-324, "r4": 2 ** -52, "r5": -5e-324, "r6": 1.0 - 2 * ROUNDING, "r7": 2 * ROUNDING}
    moved_to(monkeypatch, **near)
    result = score([run(r) for r in near], [reading(r, "j1", 0.5) for r in near])
    got = {r: result.quality[r][0] for r in near}
    assert got == {"r0": 1.0, "r1": 1.0, "r2": 1.0, "r3": 0.0, "r4": 0.0, "r5": 0.0, "r6": near["r6"], "r7": near["r7"]}
    assert all(type(value) is float for value in got.values()) and result.cut == () and codes(result) == []


def test_a_quality_a_hair_below_the_range_is_put_on_it_and_not_called_cut():
    runs = [run(f"r{i}") for i in range(7)]
    readings = [reading(f"r{i}", judge, value) for i in range(6) for judge, value in (("j1", 1e-9), ("j2", 0.0))]
    readings.append(reading("r6", "j1", 0.0))
    fitted, sd = carried(runs, readings)["r6"]
    assert -1e-9 < fitted < 0
    result = score(runs, readings)
    assert result.quality["r6"] == (0.0, sd) and result.cut == () and codes(result) == []


# The fallback.


def many(count, value=lambda k, j: 0.4 + 0.01 * j + 0.1 * k):
    """Two runs read by `count` judges, and a third read by the first judge alone."""
    readings = [reading(f"r{k}", f"j{j:02d}", value(k, j)) for k in range(2) for j in range(count)]
    return [run("r0"), run("r1", task="u"), run("r2")], readings


def test_fourteen_judges_take_the_fallback():
    runs, readings = many(14)
    readings += [reading("r2", "j00", 0.3, sd=0.2)]
    assert judges.fit_readings(runs, readings)["refused"] == "too-many-judges:14"
    result = score(runs, readings)
    assert codes(result) == ["judge_fit_refused"] and "14 judges" in result.warnings[0]["text"]
    values = [0.4 + 0.01 * j for j in range(14)]
    spread = max(float(np.std(values, ddof=1)), 0.05)
    assert result.quality["r0"] == pytest.approx((np.mean(values), spread / math.sqrt(14)))
    assert result.quality["r1"] == pytest.approx((np.mean(values) + 0.1, spread / math.sqrt(14)))
    assert result.quality["r2"] == (0.3, 0.2) and result.cut == ()
    assert result.judges["j00"] == {"bias": None, "noise": None, "readings": 3} and len(result.judges) == 14


def test_the_sd_of_the_fallback_is_the_spread_when_that_is_larger_and_never_zero():
    runs, readings = many(14, lambda k, j: (j % 2) * 1.0 if k else 0.5)
    readings += [reading("r2", "j00", 0.3)]
    result = score(runs, readings)
    assert result.quality["r1"] == pytest.approx((0.5, float(np.std([0.0, 1.0] * 7, ddof=1)) / math.sqrt(14)))
    assert result.quality["r0"] == pytest.approx((0.5, 0.05 / math.sqrt(14)))
    assert result.quality["r2"] == pytest.approx((0.3, 0.05))


def test_thirteen_judges_are_fitted():
    runs, readings = many(13)
    result = score(runs, readings)
    assert "judge_fit_refused" not in codes(result) and all(j["bias"] is not None for j in result.judges.values())


# Few readings.


def test_one_run_alone_is_fitted_and_not_refused():
    for value in (0.0, 0.7, 1.0):
        result = score([run("r0")], [reading("r0", "j1", value)])
        fitted, sd = carried([run("r0")], [reading("r0", "j1", value)])["r0"]
        assert result.quality["r0"] == (fitted if 0 < value < 1 else value, sd)
        assert fitted == pytest.approx(value) and sd > 0.05
        assert "judge_fit_refused" not in codes(result) and result.cut == (() if 0 <= fitted <= 1 else ("r0",))
        assert result.judges["j1"]["readings"] == 1 and result.judges["j1"]["bias"] == 0.0


def test_a_run_with_one_judge_of_two_has_a_quality_and_the_second_reading_changes_it():
    rng = np.random.default_rng(4)
    runs = [run(f"r{i}", "ab"[i % 2], f"t{i // 2}") for i in range(10)]
    readings = [reading(r["id"], j, float(np.clip(0.5 + rng.normal(0, 0.1) + b, 0, 1)))
                for r in runs for j, b in (("j1", 0.05), ("j2", -0.05))]
    late = readings.pop()
    assert late["run"] == "r9" and late["judge"] == "j2"
    late = {**late, "value": 0.2}
    before, after = score(runs, readings), score(runs, [*readings, late])
    assert "r9" in before.quality and before.judges["j2"]["readings"] == 9
    assert after.quality["r9"][0] < before.quality["r9"][0] - 0.02
    assert after.judges["j2"]["readings"] == 10


def test_a_person_anchors_the_scale_from_six_runs():
    runs = [run(f"r{i}", "ab"[i % 2], f"t{i // 2}") for i in range(12)]
    quality = [0.4 + 0.02 * i for i in range(12)]
    readings = [reading(f"r{i}", "j1", quality[i] + 0.2) for i in range(12)]
    people = [reading(f"r{i}", "ana", quality[i], by="person") for i in range(6)]
    assert score(runs, [*readings, *people[:5]]).judges["ana"]["bias"] != 0.0
    result = score(runs, [*readings, *people])
    assert result.judges["ana"]["bias"] == 0.0 and result.judges["j1"]["bias"] == pytest.approx(0.2, abs=0.02)
    assert result.quality["r11"][0] == pytest.approx(quality[11], abs=0.05)


# In the application.


def rows(truth, plan):
    """An application with the scorer and the rows of every planned run in its log, and what was drawn for each."""
    app = build(use={"scorer": JudgeScorer})
    testing.define(app, truth, plan)
    drawn = [builders.draw_run(truth, plan, r, 0, 3 * i) for i, r in enumerate(builders.planned(truth, plan))]
    assert app.log.append([d.row for d in drawn]).ok
    return app, drawn


def test_the_pipeline_takes_it_and_says_each_warning_once():
    truth = testing.a_truth(judges={"j1": builders.Reader(), "j2": builders.Reader()})
    app, drawn = rows(truth, builders.Plan(blocks=2))
    made = [d.row["id"] for d in drawn]
    lines = [testing.a_score(f"s-{i}-{judge}", ident, judge=judge, value=value)
             for i, ident in enumerate(made[:-1]) for judge, value in (("j1", 0.2), ("j2", 0.8))]
    assert app.log.append([*lines, testing.a_score("s-last", made[-1], judge="j1", value=1.0)]).ok
    seen = pipeline.look(app, "exp-1")
    assert seen.scores.cut == (made[-1],) and seen.scores.quality[made[-1]][0] == 1.0
    assert [w["code"] for w in seen.state.warnings].count("quality_cut") == 1
    runs = [run(i, r.arm, r.task, seen.state.counted[i].block) for i, r in sorted(seen.state.runs.items())]
    assert seen.scores == JudgeScorer().score(ScoreInput(seen.experiment, tuple(runs), tuple(seen.state.used)))
    answer = pipeline.next_answer(app, "exp-1")
    assert [w["code"] for w in answer["warnings"]].count("quality_cut") == 1


def test_fourteen_judges_give_an_answer_with_the_warning():
    truth = testing.a_truth(judges={f"j{k:02d}": builders.Reader(noise=0.1) for k in range(14)})
    app, drawn = rows(truth, builders.Plan(blocks=2))
    assert app.log.append([s for d in drawn for s in d.scores]).ok
    answer = pipeline.next_answer(app, "exp-1")
    assert [w["code"] for w in answer["warnings"]].count("judge_fit_refused") == 1


def test_the_order_of_what_is_given_changes_nothing():
    runs, readings = many(3)
    assert score(runs, readings) == score(runs[::-1], readings[::-1])


@pytest.mark.parametrize("value", [0.0, 1.0])
def test_a_direct_result_and_a_binary_judge_reading_have_different_weights(value):
    said = reading("r", "check", value)
    judged = score([run("r")], [said])
    assert judged.quality["r"] == carried([run("r")], [said])["r"]
    assert judged.quality["r"][1] > 0
    direct = score([run("r")], [dict(said, origin="direct_outcome")])
    assert direct.quality["r"] == (value, 0.0)
    assert not direct.judges


def test_direct_results_do_not_calibrate_the_judges_and_count_once():
    runs = [run("both"), run("judged"), run("direct")]
    judged = [reading("both", "j", 0.1), reading("judged", "j", 1.0)]
    alone = score(runs, judged)
    direct = [dict(reading("both", "check", 1.0), origin="direct_outcome"),
              dict(reading("direct", "check", 0.0), origin="direct_outcome")]
    together = score(runs, [*judged, *direct])
    assert together.quality == {"both": (1.0, 0.0), "direct": (0.0, 0.0), "judged": alone.quality["judged"]}
    assert together.judges == alone.judges
    assert together.warnings == alone.warnings


def test_a_mixed_log_keeps_the_source_when_the_judge_name_and_value_are_the_same():
    app = build(use={"scorer": JudgeScorer})
    testing.define(app, testing.a_truth(judges={"check": builders.Reader()}), builders.Plan())
    outcomes = {"pass": {"accepted": True, "by": "check"}, "fail": {"accepted": False, "by": "check"},
                "grade": {"score": 1, "judge": "check"}, "panel": {"judges": [{"id": "check", "score": 0}]}}
    rows = [testing.a_row(ident, experiment="exp-1", arm="old", outcome=outcome) for ident, outcome in outcomes.items()]
    assert app.log.append(rows).ok
    look = pipeline.look(app, "exp-1")
    assert {r["run"]: r["origin"] for r in look.state.used} == {
        "pass": "direct_outcome", "fail": "direct_outcome", "grade": "row_score", "panel": "judge"}
    assert look.scores.quality["pass"] == (1.0, 0.0)
    assert look.scores.quality["fail"] == (0.0, 0.0)
    for ident, value in [("grade", 1.0), ("panel", 0.0)]:
        quality, sd = look.scores.quality[ident]
        assert quality == value and sd > 0
    assert look.scores.judges["check"]["readings"] == 2

    correction = testing.a_score("second", "pass", judge="check", value=0, origin="direct_outcome",
                                 replaces=outcome_id("pass", "check", "quality"))
    assert app.log.append([correction]).ok
    revised = pipeline.look(app, "exp-1").scores
    quality, sd = revised.quality["pass"]
    assert quality == 0.0 and sd > 0
    assert revised.quality["fail"] == (0.0, 0.0)


def test_real_and_fake_feed_one_observed_pass_and_count_one_judge_grade():
    for scorer in ("real", "fake"):
        app = build(use={"scorer": scorer})
        testing.define(app, testing.a_truth(judges={"j1": builders.Reader()}), builders.Plan())
        row = testing.a_row("both", experiment="exp-1", arm="old", outcome={
            "accepted": True, "by": "j1", "observed_at": testing.AT})
        assert app.log.append([row, testing.a_score("grade", "both", value=0)]).ok
        look = pipeline.look(app, "exp-1")
        assert look.scores.quality == {"both": (1.0, 0.0)}, scorer
        assert look.scores.judges["j1"]["readings"] == 1
        assert [(r.run, r.quality, r.quality_sd) for r in look.state.rows] == [("both", 1.0, 0.0)]
