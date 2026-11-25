"""A generator from outside: it joins through the plugin host of the contracts, as ours could, and meets the same rules."""

import pytest

from loopmath.app import build
from loopmath.contracts import fakes, testing
from loopmath.contracts.experiment import Candidate
from loopmath.generate import Edits, Grid, Screen


class Outside:
    """A generator that somebody else wrote: the base with a part set to the first value that is new."""

    def propose(self, experiment, report, options):
        base = experiment.candidate(experiment.base)
        for part, values in (options.get("parts") or {"tool": ["theirs"]}).items():
            for value in values:
                if base.parts.get(part) != value:
                    return [Candidate(f"outside {part} {value}", {**base.parts, part: value})]
        return []


class TestOutside(testing.GeneratorContract):
    def make(self):
        return Outside()


@pytest.mark.parametrize("make", [Outside, Grid, Edits, Screen])
def test_a_generator_joins_through_the_plugin_host(make):
    host = fakes.FakePluginHost()
    host.add_generator("mine", make)
    with pytest.raises(ValueError, match="there already"):
        host.add_generator("mine", make)
    factory = host.added["generator", "mine"]
    assert callable(factory().propose)


@pytest.mark.parametrize("make", [Outside, Grid, Edits, Screen])
def test_an_application_takes_any_of_them(make):
    app = build({"generator": make})
    testing.define(app, testing.a_truth(), testing.builders.Plan())
    from loopmath.contracts import pipeline

    seen = pipeline.look(app, "exp-1")
    report = app.describer.describe(seen.experiment, seen.engine, seen.state)
    got = app.generator.propose(seen.experiment, report, {"parts": {"tool": ["t9"]}, "count": 5})
    assert "t9" in {c.parts.get("tool") for c in got}
