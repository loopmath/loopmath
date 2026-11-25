"""The tests of this folder run on the fakes of the other stations, also when there are real ones."""

import test_decide_cmd
import test_decide_contract
import test_decide_rates
from decide_ways import Loop

from loopmath import app
from loopmath.contracts import fakes


def refuse(*given, **more):
    raise AssertionError("a registered station was used")


class Own(fakes.FakeEngine):
    """An engine that a test asks for."""


def test_no_registered_station_is_used_and_an_engine_that_a_test_names_is(monkeypatch, tmp_path, capsys):
    for name in app.INTERFACES:
        monkeypatch.setitem(app.REAL, name, refuse)
    assert type(Loop().look().engine) is fakes.FakeEngine
    assert test_decide_rates.verdicts(0.30, 1) == {"adopt": 1}
    test_decide_contract.TestThinPolicy().test_a_planted_gain_is_adopted()
    made = [Loop().app, test_decide_contract.TestThinPolicy().app(), test_decide_cmd.Shell(capsys, tmp_path).app]
    assert all(refuse not in found.use.values() for found in made)
    assert type(Loop(engine=Own).look().engine) is Own
    assert test_decide_contract.TestThinPolicy().app(engine=Own).engine is Own
