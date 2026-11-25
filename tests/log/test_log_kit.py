"""The dry test kit on the log in folders, with a fake for every other station."""

import pytest

from loopmath import kit
from loopmath.app import INTERFACES, build
from loopmath.kit import scenario
from loopmath.kit.thin import matrix, run, seam
from loopmath.log import FolderLog

USE = {**dict.fromkeys(INTERFACES, "fake"), "log": FolderLog}


@pytest.mark.parametrize("name", ["planted_gain", "planted_null", "late_score"])
def test_a_scenario_passes(name, tmp_path):
    result = kit.run(kit.load(name), build(USE), tmp_path)
    assert result.ok, result.problems
    assert list((tmp_path / "home" / "log").glob("*.jsonl"))


@pytest.mark.parametrize("fault", sorted(scenario.FAULTS))
def test_a_gain_is_found_whatever_goes_wrong(fault, tmp_path):
    result = kit.run(kit.load("planted_gain").with_(faults=(fault,)), build(USE), tmp_path)
    assert result.ok, result.problems


@pytest.mark.parametrize("fault", ["torn_last_line", "broken_middle_line", "score_wrong_scale", "score_unknown_run",
                                   "same_id_other_content", "kill_restart"])
def test_the_thin_tier_holds_where_it_meets_the_log(fault, tmp_path):
    """Nothing is skipped: these scenarios write files of their own into the log folder, and use every `record` command."""
    played = run.run(matrix.Scenario(fault=fault), lambda scratch: seam.build(USE, scratch), tmp_path)
    assert played.problems == [] and not played.skipped
    assert not {c for c in played.unbuilt if c.startswith("record")}
