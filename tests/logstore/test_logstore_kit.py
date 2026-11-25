"""The kit's scenarios, with this store and the other fakes."""

import pytest

from logstore_helpers import ALL_FAKE
from loopmath import app as application
from loopmath import kit
from loopmath.kit import scenario
from loopmath.kit.thin import run
from loopmath.kit.thin.matrix import Scenario
from loopmath.kit.thin.seam import build, core
from loopmath.logstore import LogStore

USE = {**ALL_FAKE, "store": LogStore}
STORIES = ["planted_gain", "planted_null", "late_score"]


@pytest.mark.parametrize("name", STORIES)
def test_a_story_holds(name, tmp_path):
    result = kit.run(kit.load(name), application.build(USE), tmp_path)
    assert result.ok, result.problems
    assert result.answers and (tmp_path / "home" / "store" / "current").is_file()
    fake = kit.run(kit.load(name), application.build(ALL_FAKE), tmp_path / "fake")
    assert [scenario.words(a) for a in fake.answers] == [scenario.words(a) for a in result.answers]


@pytest.mark.parametrize("given", [{}, {"dollars": "tokens"}, {"scores": "two_judges"}, {"scores": "correction"},
                                   {"machines": "two"}, {"fault": "torn_last_line"}, {"fault": "new_price_table"}],
                         ids=lambda g: "-".join(g.values()) or "base")
def test_a_scenario_holds_and_every_answer_is_that_of_the_fake_store(given, tmp_path):
    ends = []
    for name, use in (("real", USE), ("fake", ALL_FAKE)):
        played = run.run(Scenario(**given), lambda scratch, use=use: build(use, scratch), tmp_path / name, kills=False)
        assert not played.problems, [str(p) for p in played.problems]
        assert not played.skipped and played.unbuilt <= {"record check", "record repair", "score show"}
        ends.append(core(played.final.data))
    assert ends[0] == ends[1]
