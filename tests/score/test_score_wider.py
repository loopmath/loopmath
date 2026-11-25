"""The wider scorer: repeats of a judge, a stated sd, two versions of a rubric, and one judge per run."""

import json
import math

import numpy as np
import pytest

from loopmath import cmd
from loopmath.app import build
from loopmath.contracts import builders, testing
from loopmath.contracts.interfaces import ScoreInput
from loopmath.flows import judges
from loopmath.score import NOISE_UNKNOWN, JudgeScorer, told_apart

EXPERIMENT = testing.an_experiment()


def run(ident, arm="a", task="t"):
    return {"id": ident, "arm": arm, "task": task, "block": None}


def reading(run, judge, value, sd=None, rubric=None, call=None):
    out = {"run": run, "judge": judge, "by": "model", "name": "quality", "value": value, "sd": sd, "at": testing.AT,
           "ids": [f"s-{run}-{judge}-{call}"], "criteria": {}, "partial": False}
    out.update({k: v for k, v in (("rubric", rubric), ("call", call)) if v is not None})
    return out


def score(runs, readings):
    return JudgeScorer().score(ScoreInput(EXPERIMENT, tuple(runs), tuple(readings)))


def world(seed, n_judges, run_sd, noise=0.05, arms=(0.50, 0.55), tasks=40, shift=0.1, some_two=0):
    """Runs, readings with no stated sd, and each run's true quality. `some_two` tasks have a second judge."""
    rng = np.random.default_rng(seed)
    shifts = rng.normal(0, shift, tasks)
    runs, readings, truth = [], [], {}
    for a, mean in enumerate(arms):
        for t in range(tasks):
            ident = f"r{a}-{t}"
            truth[ident] = mean + shifts[t] + rng.normal(0, run_sd)
            runs.append(run(ident, f"a{a}", f"t{t}"))
            for j in range(2 if t < some_two else n_judges):
                readings.append(reading(ident, f"j{j + 1}", truth[ident] + rng.normal(0, noise)))
    return runs, readings, truth


def said(result, code):
    return [w for w in result.warnings if w["code"] == code]


# Repeats.


def test_repeats_of_a_judge_on_a_run_are_averaged_before_the_fit_with_a_note():
    runs, readings, _ = world(1, 2, 0.1)
    twice = readings + [{**r, "value": r["value"] + 0.04} for r in readings if r["judge"] == "j1"][:10]
    made = {(r["run"], r["judge"]): [] for r in twice}
    for r in twice:
        made[r["run"], r["judge"]].append(r["value"])
    means = [{"run": run_, "judge": judge, "by": "model", "value": math.fsum(v) / len(v)}
             for (run_, judge), v in made.items()]
    fit = judges.fit_readings(runs, means, "quality")
    result = score(runs, twice)
    for ident, row in fit["runs"].items():
        assert result.quality[ident] == (pytest.approx(min(1.0, max(0.0, row["unpooled"])), abs=1e-12),
                                         pytest.approx(row["unpooled_sd"], abs=1e-12))
    note, = said(result, "repeats_averaged")
    assert note["judge"] == "j1" and note["count"] == 10 and "averaged" in note["text"]
    assert result.judges["j1"]["readings"] == sum(r["judge"] == "j1" for r in twice)
    assert result.judges["j2"]["readings"] == 80


def test_the_order_of_repeats_changes_nothing():
    runs, readings, _ = world(2, 1, 0.1)
    twice = readings + [{**r, "value": r["value"] - 0.01} for r in readings]
    assert score(runs, twice) == score(runs, twice[::-1])


def test_no_repeat_and_no_version_says_nothing_and_changes_nothing():
    runs, readings, _ = world(3, 2, 0.1)
    result = score(runs, readings)
    assert not said(result, "repeats_averaged") and not said(result, "rubric_versions")
    assert result == score(runs, [{**r, "rubric": "r@1"} for r in readings])
    for ident, row in judges.fit_readings(runs, readings, "quality")["runs"].items():
        assert result.quality[ident] == (min(1.0, max(0.0, row["unpooled"])), row["unpooled_sd"])


# A stated sd.


def test_a_stated_sd_is_used_where_the_fit_cannot_tell_the_noise():
    runs, readings, _ = world(4, 1, 0.1)
    plain = score(runs, readings)
    stated = score(runs, [{**r, "sd": 0.08} if i < 30 else r for i, r in enumerate(readings)])
    for i, r in enumerate(readings):
        value, sd = plain.quality[r["run"]]
        assert stated.quality[r["run"]] == (value, 0.08 if i < 30 else sd)


def test_a_stated_sd_is_not_used_where_the_fit_tells_the_noise():
    for n_judges, some_two in ((2, 0), (1, 5)):
        runs, readings, _ = world(5, n_judges, 0.1, some_two=some_two)
        assert score(runs, readings) == score(runs, [{**r, "sd": 0.3} for r in readings])


def test_the_sd_of_an_average_comes_from_its_readings():
    runs = [run("r0"), run("r1", task="u")]
    both = [reading("r0", "j1", 0.4, sd=0.3, call="1"), reading("r0", "j1", 0.6, sd=0.4, call="2")]
    result = score(runs, [*both, reading("r1", "j1", 0.5, sd=0.2)])
    assert result.quality["r0"] == (pytest.approx(0.5), pytest.approx(0.25)) and result.quality["r1"][1] == 0.2
    result = score(runs, [both[0], {**both[1], "sd": None}, reading("r1", "j1", 0.5, sd=0.2)])
    assert result.quality["r0"][1] not in (0.25, 0.15, 0.3)  # one of the two states none, so it is the fit's


# Two versions of a rubric.


def test_two_versions_of_a_rubric_are_two_judges_with_a_warning():
    runs, readings, truth = world(6, 1, 0.02, noise=0.02, arms=(0.4, 0.5), shift=0.05)
    twice = [reading(r["run"], "j1", r["value"] + 0.2, rubric="r@2") for r in readings if int(r["run"][3:]) % 2]
    twice += [reading(r["run"], "j1", r["value"], rubric="r@1") for r in readings if not int(r["run"][3:]) % 2]
    both = [reading(r["run"], "j1", r["value"], rubric="r@1") for r in readings if int(r["run"][3:]) % 8 == 1]
    result = score(runs, twice + both)
    warning, = said(result, "rubric_versions")
    assert "j1" in warning["text"] and "rubric" in warning["text"] and "r@1, r@2" in warning["text"]
    held = result.judges["j1"]
    assert held["bias"] is None and held["noise"] is None and held["readings"] == len(twice) + len(both)
    assert [p["rubric"] for p in held["rubrics"]] == ["r@1", "r@2"]
    assert [p["readings"] for p in held["rubrics"]] == [50, 40]
    assert held["rubrics"][1]["bias"] - held["rubrics"][0]["bias"] == pytest.approx(0.2, abs=0.03)
    pooled = score(runs, [{k: v for k, v in r.items() if k != "rubric"} for r in twice])
    spread = [np.std([result_.quality[i][0] - truth[i] for i in truth]) for result_ in (result, pooled)]
    assert spread[0] < 0.5 * spread[1]


def test_a_reading_that_names_no_rubric_is_no_version_of_its_own():
    runs, readings, _ = world(7, 1, 0.1)
    some = [{**r, "rubric": "r@1"} if i % 2 else r for i, r in enumerate(readings)]
    assert score(runs, some) == score(runs, readings)
    three = [{**r, "rubric": ("r@1", "r@2", None)[i % 3]} for i, r in enumerate(readings)]
    result = score(runs, three)
    assert [p["rubric"] for p in result.judges["j1"]["rubrics"]] == ["r@1", "r@2", None]
    assert "none named" in said(result, "rubric_versions")[0]["text"]


# One judge per run.


def test_what_tells_the_noise_from_the_spread():
    one, two = reading("r0", "j1", 0.5), reading("r1", "j2", 0.5)
    assert not told_apart([]) and not told_apart([one, two]) and not told_apart([one, {**one, "call": "2"}])
    assert told_apart([one, two, reading("r1", "j1", 0.4)])
    assert told_apart([{**one, "rubric": "r@1"}, {**one, "rubric": "r@2"}])
    assert not told_apart([{**one, "rubric": "r@1"}, one])


class Shell:
    """Runs commands in this process and reads what they print."""

    def __init__(self, app, capsys):
        self.app, self.capsys = app, capsys

    def __call__(self, *argv):
        self.capsys.readouterr()
        assert cmd.main([str(a) for a in argv], self.app) == 0
        return self.capsys.readouterr().out

    def json(self, *argv):
        return json.loads(self(*argv, "--json"))


def shown(tmp_path, capsys, people):
    shell = Shell(build(use={"scorer": JudgeScorer}, home=tmp_path / "home"), capsys)
    truth = testing.a_truth(judges=people)
    assert builders.build_log(truth, builders.Plan(blocks=3), 1).put(shell.app.log).ok
    return shell.json("score", "show"), shell("score", "show")


def test_score_show_says_the_noise_of_one_judge_cannot_be_told(tmp_path, capsys):
    payload, text = shown(tmp_path, capsys, {"j1": builders.Reader(noise=0.05)})
    row, = payload["judges"]
    assert row["noise"] is None and row["noise_why"] == NOISE_UNKNOWN and row["bias"] == 0.0 and row["readings"] > 0
    line, = [line for line in text.splitlines() if line.startswith("judge ")]
    assert "noise unknown" in line and "spread between runs" in line and "second judge on some of the runs" in line


def test_score_show_gives_the_noise_with_a_second_judge_on_a_few_runs(tmp_path, capsys):
    payload, text = shown(tmp_path, capsys, {"j1": builders.Reader(noise=0.05),
                                             "j2": builders.Reader(noise=0.05, share=0.2)})
    few, many = payload["judges"][1], payload["judges"][0]
    assert 0 < few["readings"] < many["readings"] and few["noise"] > 0 and many["noise"] > 0
    assert few["noise_why"] is None and many["noise_why"] is None and "spread between runs" not in text


def test_two_judges_that_share_no_run_are_not_told_apart_either(tmp_path, capsys):
    shell = Shell(build(use={"scorer": JudgeScorer}, home=tmp_path / "home"), capsys)
    truth = testing.a_truth(judges={"j1": builders.Reader(), "j2": builders.Reader()})
    built = builders.build_log(truth, builders.Plan(blocks=2), 1)
    first = {line["id"] for line in built.lines if "arm" in line and line["arm"] == "old"}
    built.lines = [x for x in built.lines if x.get("kind") != "score" or (x["judge"] == "j1") == (x["run"] in first)]
    assert built.put(shell.app.log).ok
    rows = shell.json("score", "show")["judges"]
    assert [r["noise"] for r in rows] == [None, None] and all(r["readings"] for r in rows)


def test_a_second_judge_on_five_tasks_of_forty_makes_the_stated_sd_right():
    """Point 5a of the plan: the stated sd of a run is the true error, about 0.05, once a second judge read a few."""
    sds, errors = [], []
    for seed in range(6):
        runs, readings, truth = world(seed, 1, 0.1, some_two=5)
        for ident, (value, sd) in score(runs, readings).quality.items():
            sds.append(sd)
            errors.append(value - truth[ident])
    assert np.mean(sds) == pytest.approx(math.sqrt(np.mean(np.square(errors))), rel=0.25)


def test_a_refused_fit_says_the_stated_sds_of_the_readings():
    runs = [run(f"r{k}", task=f"t{k}") for k in range(3)]
    for stated, sd in ((0.01, 0.05 / math.sqrt(14)), (0.4, 0.4 / math.sqrt(14)), (None, 0.05 / math.sqrt(14))):
        readings = [reading(r["id"], f"j{k:02d}", 0.5, sd=stated) for r in runs for k in range(14)]
        result = score(runs, readings)
        assert said(result, "judge_fit_refused")
        assert {q for q, _ in result.quality.values()} == {0.5}
        assert all(got == pytest.approx(sd) for _, got in result.quality.values())
    # a run whose readings state an sd in part, and one with no spread at all in its readings
    mixed = [reading("r0", f"j{k:02d}", 0.5, sd=0.4 if k < 7 else None) for k in range(14)]
    result = score(runs, [*mixed, *(reading("r1", f"j{k:02d}", 0.5) for k in range(14)),
                          *(reading("r2", f"j{k:02d}", 0.5) for k in range(14))])
    assert result.quality["r0"][1] == pytest.approx(math.sqrt(7 * 0.16 + 7 * 0.0025) / 14)


def test_repeats_and_versions_reach_the_scorer_through_the_log(tmp_path, capsys):
    """Two calls of one judge on one run are averaged, with the sd of the average, and a third call under another
    version of the rubric is of another judge."""
    shell = Shell(build(use={"scorer": JudgeScorer}, home=tmp_path / "home"), capsys)
    truth = testing.a_truth(judges={"j1": builders.Reader(noise=0.05)})
    built = builders.build_log(truth, builders.Plan(blocks=1), 1)
    scores = [x for x in built.lines if x.get("kind") == "score"]
    twice = [{**s, "id": f"{s['id']}-{call}", "call": call, "value": value, "sd": sd, "rubric": "r@1"}
             for s in scores for call, value, sd in (("1", 0.2, 0.3), ("2", 0.8, 0.4))]
    built.lines = [x for x in built.lines if x.get("kind") != "score"] + twice
    assert built.put(shell.app.log).ok
    shown = shell.json("score", "show")
    runs = {r["id"]: r for r in shown["runs"] if r["quality"] is not None}
    assert runs and all(r["quality"] == pytest.approx(0.5) and r["sd"] == pytest.approx(0.25) for r in runs.values())
    assert {w["code"] for w in shown["warnings"]} >= {"repeats_averaged"}
    assert [j["rubric"] for j in shown["judges"]] == [None]

    third = [{**s, "id": f"{s['id']}-3", "call": "3", "value": 0.5, "rubric": "r@2"} for s in scores[:4]]
    assert shell.app.log.append(third).ok
    shown = shell.json("score", "show")
    assert [w["code"] for w in shown["warnings"]].count("rubric_versions") == 1
    assert [(j["id"], j["rubric"]) for j in shown["judges"]] == [("j1", "r@1"), ("j1", "r@2")]


@pytest.mark.parametrize("first, sd", [(0.40, 0.01932), (0.01, None)])
def test_a_refused_fit_keeps_the_stated_sd_of_a_repeat_beside_one_that_states_none(first, sd):
    """Fourteen judges agree. One read the run twice and stated an sd once; the others state 0.05."""
    runs = [run(f"r{k}") for k in range(3)]
    readings = [reading(r["id"], f"j{k:02d}", 0.5, sd=0.05) for r in runs for k in range(1, 14)]
    readings += [reading("r0", "j00", 0.5, sd=s, call=str(n)) for n, s in enumerate((first, None))]
    readings += [reading(r["id"], "j00", 0.5) for r in runs[1:]]
    result = score(runs, readings)
    assert said(result, "judge_fit_refused")
    floor = 0.05 / math.sqrt(14)  # the spread counts as no less than the middle of what the fit expects of a judge
    by_hand = math.sqrt((first ** 2 + 0.05 ** 2) / 4 + 13 * 0.05 ** 2) / 14
    assert result.quality["r0"][1] == pytest.approx(max(by_hand, floor))
    assert result.quality["r0"][1] == pytest.approx(sd or floor, abs=5e-6)
    assert result.quality["r1"][1] == pytest.approx(floor)


def test_a_refused_fit_of_repeats_that_state_no_sd_is_as_before():
    runs = [run(f"r{k}") for k in range(3)]
    readings = [reading(r["id"], f"j{k:02d}", 0.5, call=str(n)) for r in runs for k in range(14) for n in range(2)]
    assert score(runs, readings).quality["r0"][1] == pytest.approx(0.05 / math.sqrt(14))


def test_a_refused_fit_of_one_judge_on_a_run_keeps_the_sd_of_a_repeat():
    runs = [run(f"r{k}") for k in range(15)]
    readings = [reading(r["id"], f"j{k:02d}", 0.5) for r in runs[:2] for k in range(14)]
    readings += [reading("r2", "j00", 0.5, sd=s, call=str(n)) for n, s in enumerate((0.40, None))]
    result = score(runs[:3], readings)
    assert said(result, "judge_fit_refused")
    assert result.quality["r2"][1] == pytest.approx(math.sqrt(0.40 ** 2 + 0.05 ** 2) / 2)


def test_a_refused_fit_says_nothing_of_the_spread(tmp_path, capsys):
    payload, text = shown(tmp_path, capsys, {f"j{k:02d}": builders.Reader(noise=0.1) for k in range(14)})
    assert all(r["noise"] is None and r["noise_why"] is None for r in payload["judges"])
    assert "spread between runs" not in text
