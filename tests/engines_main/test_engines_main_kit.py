"""The dry test kit on the main engine, with a fake for every other station, and with the real ones."""

import json

import pytest
from main_world import put

from loopmath import cmd, kit
from loopmath.app import INTERFACES, build
from loopmath.contracts.builders import Arm, Truth
from loopmath.decide import ThinPolicy
from loopmath.describe import ThinDescriber
from loopmath.engines.main import MainEngine
from loopmath.experiment import PlainDesigner
from loopmath.log import FolderLog
from loopmath.logstore import LogStore
from loopmath.score import JudgeScorer

USE = {**dict.fromkeys(INTERFACES, "fake"), "engine": MainEngine}
REAL = {"log": FolderLog, "store": LogStore, "scorer": JudgeScorer, "designer": PlainDesigner, "policy": ThinPolicy,
        "describer": ThinDescriber, "engine": MainEngine}


@pytest.mark.parametrize("name", ["planted_gain", "planted_null", "late_score"])
def test_a_scenario_passes(name, tmp_path):
    result = kit.run(kit.load(name), build(USE), tmp_path)
    assert result.ok, result.problems


def test_the_commands_work_on_it_with_the_real_stations(tmp_path, capsys):
    """Two candidates that are names alone, 0.2 apart: the report finds the better one, in text and in JSON."""
    app = build(REAL, home=tmp_path / "home")
    truth = Truth(arms={"old": Arm(0.5, 1.0, base=True), "new": Arm(0.7, 0.4)},
                  tasks={"t1": -0.05, "t2": 0.0, "t3": 0.05})
    put(app, truth, seed=2, blocks=8)

    def said(*argv):
        assert cmd.main([*argv, "--experiment", "exp-1"], app=app) == 0
        return capsys.readouterr().out

    found = json.loads(said("describe", "--json"))
    assert found["fit"] == {"engine": "main", "kind": "quick"}
    rows = {row["name"]: row for row in found["candidates"]}
    assert rows["new"]["quality"]["mean"] - rows["old"]["quality"]["mean"] == pytest.approx(0.2, abs=0.07)
    assert rows["new"]["cost_usd"]["mean"] == pytest.approx(0.4, rel=0.25) and rows["new"]["sure"] > 0.99
    assert "fit         main, quick" in said("describe")
    stop = json.loads(said("next", "--json"))["stop"]
    assert (stop["verdict"], stop["candidate"]) == ("adopt", "new") and "verdict     adopt" in said("next")
