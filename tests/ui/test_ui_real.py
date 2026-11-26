"""The pages and the builder on the application as it is wired, with nothing fake: the store on disk, the real describer
and the live belief of the main engine."""

import json

from loopmath.app import build
from loopmath.builder.context import build_session, context_payload
from loopmath.contracts import builders, testing
from loopmath.contracts.builders import Plan
from loopmath.ui import live
from loopmath.views.common import extract_data

from tests.ui._ui_helpers import Shell, options


def test_the_pages_and_the_builder_on_the_real_application(capsys, tmp_path):
    shell = Shell(build({}, home=tmp_path / "home"), capsys)
    plan = Plan(blocks=2, budget={"runs": 40, "usd": 100.0})
    assert builders.build_log(testing.a_truth(), plan, 1).put(shell.app.log).ok
    for page, more in (("belief", ("--experiment", plan.id)), ("report", ())):
        said = shell.json("describe", *more)
        shown = shell.json("ui", page, *more)
        assert shown["data"] == said
        assert extract_data(open(shown["path"], encoding="utf-8").read()) == said
    runs = shell.json("ui", "runs", "--experiment", plan.id)["data"]["runs"]
    assert len(runs) == len(shell.app.store.runs(plan.id)) > 0
    assert json.loads(shell("ui", "experiment", "--json"))["data"]["experiment"]["id"] == plan.id
    given = live(shell.app)
    assert type(given.belief).__name__ == "MainLiveBelief" and given.own_runs == len(runs)
    session, code = build_session(options(), given)
    assert code == 0 and context_payload(session)["reference"]["from"] == "recorded"
