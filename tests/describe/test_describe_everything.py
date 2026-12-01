"""The report with no experiment: every config in the log with its quality, its cost and its support, from an engine over
everything. The engine here is the fake, as the main belief is behind the same interface."""

import math
from dataclasses import replace

import numpy as np
import pytest

from loopmath.app import INTERFACES, build
from loopmath.contracts import answers, builders, fakes, pipeline, render, testing
from loopmath.contracts.builders import Plan
from loopmath.contracts.state import overview
from loopmath.describe import FullDescriber
from loopmath.describe.text import more

TRUTH = builders.with_arm(
    builders.with_arm(builders.with_arm(testing.a_truth(), "free", quality=0.4, usd=0.0, parts={"m": "x"}),
                      "unpriced", quality=0.7, usd=None, parts={"m": "y"}), "twin", quality=0.6, usd=1.0, parts={"m": "z"})


class Pools(fakes.FakeDesigner):
    """A designer that gives `twin` the key of `new`."""

    def design(self, experiment, observed):
        plain = super().design(experiment, observed)
        return replace(plain, keys={**plain.keys, "twin": "new"}, listed=tuple(n for n in plain.listed if n != "twin"))


class Says(fakes.FakeEngine):
    def misfit(self, key):
        return "its scores are in two groups" if key == "unpriced" else None

    def notes(self):
        return ["a part was not fitted"]


def an_app(**use):
    app = build({**dict.fromkeys(INTERFACES, "fake"), "describer": FullDescriber, **use})
    assert builders.build_log(testing.a_truth(), Plan(blocks=2), 1).put(app.log).ok
    return app


def over_everything(truth=TRUTH, plan=Plan(id="all", blocks=2), runs=True, **use):
    """An engine that holds the belief of every config, as the main belief would: built on a log of its own."""
    app = build({**dict.fromkeys(INTERFACES, "fake"), **use})
    if runs:
        assert builders.build_log(truth, plan, 2).put(app.log).ok
    else:
        testing.define(app, truth, plan)
    return pipeline.look(app, plan.id).engine


def report_on(app, engine):
    pipeline.refresh(app)
    report = app.describer.describe(None, engine, overview(app.store))
    assert not answers.describe_problems(report)
    return report


def entries(report):
    return {c["name"]: c for c in report["candidates"]}


def test_every_config_is_shown_with_its_quality_its_cost_and_its_support():
    engine = over_everything()
    report = report_on(an_app(), engine)
    held = entries(report)
    assert list(held) == ["free", "new", "old", "twin", "unpriced"] and set(held) == set(engine.keys)
    mean, cov = engine.normal(list(held))
    lo, hi = engine.c_interval(list(held), 0.9)
    for i, (name, c) in enumerate(held.items()):
        half = 1.6448536269514722 * math.sqrt(cov[i][i])
        assert (c["quality"]["mean"], c["quality"]["lo"], c["quality"]["hi"]) == \
            (pytest.approx(mean[i]), pytest.approx(max(0.0, mean[i] - half)), pytest.approx(min(1.0, mean[i] + half)))
        assert c["support"] == engine.support(name) and c["own_runs"] == c["support"]["own_runs"] == 6
        assert c["priced_runs"] == c["support"]["own_priced_runs"]
        if name != "unpriced":
            assert c["cost_usd"] == {"mean": pytest.approx(engine.c([name])[0]), "lo": pytest.approx(lo[i]),
                                     "hi": pytest.approx(hi[i])}
        assert c["parts"] == dict(engine.design.parts[name])
    assert [x for x in more(report).splitlines() if x.startswith("support ")] == [
        f"support     {name}: 6 runs of its own, {c['priced_runs']} with dollars, {c['support']['part_runs']} of others that "
        "share a part" for name, c in held.items()]
    assert [x.split()[1] for x in render(report).splitlines() if x.startswith("candidate ")] == list(held)


def test_a_missing_cost_is_unknown_and_never_0():
    report = report_on(an_app(), over_everything())
    held, text = entries(report), render(report)
    assert held["unpriced"]["cost_usd"] is None and held["unpriced"]["priced_runs"] == 0
    assert held["free"]["cost_usd"] == {"mean": 0.0, "lo": 0.0, "hi": 0.0}
    blocks = {x.split()[0]: x.splitlines() for x in text.split("candidate   ")[1:]}
    assert "  cost      unknown" in blocks["unpriced"] and "  cost      0 USD (0 USD to 0 USD)" in blocks["free"]
    assert not any(" 0 USD" in x for x in blocks["unpriced"] if not x.startswith("spent"))


def test_with_no_run_no_cost_is_known():
    report = report_on(an_app(), over_everything(runs=False))
    held = entries(report)
    assert len(held) == 5 and all(c["cost_usd"] is None and c["own_runs"] == 0 for c in held.values())
    assert all(c["support"]["prior_only"] for c in held.values()) and more(report).count(", a prior alone\n") == 5


def test_nothing_is_said_of_who_is_the_best():
    report = report_on(an_app(), over_everything())
    assert all(c["sure"] is None and c["base"] is False for c in report["candidates"])
    assert "verdict" not in render(report) + more(report) and set(report["numbers"]) == {"experiments", "runs", "was_right"}


def test_names_that_share_a_key_are_one_config():
    report = report_on(an_app(), over_everything(designer=Pools))
    held = entries(report)
    assert "support     new: 12 runs of its own" in more(report) and ", one with twin\n" in more(report)
    assert list(held) == ["free", "new", "old", "unpriced"] and held["new"]["pooled_with"] == ["twin"]
    assert held["new"]["own_runs"] == 12 and held["old"]["pooled_with"] == []


def test_what_the_engine_says_and_what_it_does_not_fit_is_shown():
    report = report_on(an_app(), over_everything(engine=Says))
    assert entries(report)["unpriced"]["misfit"] == "its scores are in two groups"
    texts = [w["text"] for w in report["warnings"]]
    assert any("a part was not fitted" in t for t in texts) and any("two groups" in t for t in texts)


def test_the_experiments_and_the_runs_are_shown_with_an_engine_too():
    app = an_app()
    plain, held = (report_on(app, e) for e in (None, over_everything()))
    assert plain["numbers"] == held["numbers"] and [e["id"] for e in held["numbers"]["experiments"]] == ["exp-1"]
    assert plain["candidates"] == [] and plain["rests_on"]["experiments"] == held["rests_on"]["experiments"]


class Empty(fakes.FakeEngine):
    @property
    def keys(self):
        return []

    @keys.setter
    def keys(self, _):
        pass

    def normal(self, keys, tasks=None):
        raise AssertionError("there is nothing to ask about")


def test_an_engine_with_no_config_gives_an_empty_list():
    engine = over_everything()
    empty = Empty.__new__(Empty)
    empty.__dict__.update({k: v for k, v in engine.__dict__.items() if k != "keys"})
    assert report_on(an_app(), empty)["candidates"] == []


def test_asking_twice_gives_the_same_report_and_changes_nothing():
    app, engine = an_app(), over_everything()
    stamp, first = app.log.stamp(), report_on(app, engine)
    first["candidates"][0]["support"].clear()
    again = report_on(app, engine)
    assert again["candidates"][0]["support"] and app.log.stamp() == stamp
    assert report_on(app, engine) == again


def test_every_number_is_plain():
    def walk(value):
        if isinstance(value, dict):
            for held in value.values():
                yield from walk(held)
        elif isinstance(value, (list, tuple)):
            for held in value:
                yield from walk(held)
        else:
            yield value

    assert not [x for x in walk(report_on(an_app(), over_everything())) if isinstance(x, (np.generic, np.ndarray))]


def test_the_application_gives_no_engine_yet():
    """Today `pipeline.describe_answer` hands the describer none, and the report is whole without it."""
    app = an_app()
    report = pipeline.describe_answer(app, None)
    assert report["candidates"] == [] and report["numbers"]["experiments"] and more(report) == ""


def test_one_run_shows_a_quality_interval_inside_the_scale():
    truth = testing.a_truth(tasks={"one": 0.0})
    engine = over_everything(truth, Plan(id="all", blocks=1))
    keys = sorted(engine.keys)
    means = np.array([0.855, 0.145])
    engine.normal = lambda keys: (means, np.eye(len(keys)) * (0.325 / 1.6448536269514722) ** 2)
    held = entries(report_on(an_app(), engine))
    for name, lo, hi, mean in zip(keys, (0.53, 0.0), (1.0, 0.47), means):
        assert held[name]["own_runs"] == 1
        assert held[name]["quality"] == pytest.approx({"mean": mean, "lo": lo, "hi": hi})
