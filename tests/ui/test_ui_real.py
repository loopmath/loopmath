"""The pages and the builder on the application as it is wired, with nothing fake: the store on disk, the real describer
and the live belief of the main engine."""

import json

from loopmath.app import build
from loopmath.builder.context import build_session, context_payload, rec_config, within_bands
from loopmath.builder.predict import predict
from loopmath.contracts import builders, testing
from loopmath.contracts.builders import Plan
from loopmath.recommend import engine
from loopmath.recommend.storeread import config_from_any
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


def test_the_builder_shows_the_live_beliefs_draws(tmp_path):
    """The rescue cost and the bands the builder shows, on its first page and for an edited configuration, are those of
    the live belief's joint draws (`predict_with_draws`), read as `recommend` reads a fit's."""
    app = build({}, home=tmp_path / "home")
    assert builders.build_log(testing.a_truth(), Plan(blocks=2, budget={"runs": 40, "usd": 100.0}), 1).put(app.log).ok
    given = live(app)
    session, code = build_session(options(), given)
    assert code == 0
    rec, task, rule, belief = session.rec, session.task, session.rule, given.belief
    payload = context_payload(session)
    rescuer = rec_config(rec, rec.rescue.config)
    (chance, drawn), = belief.predict_with_draws(task, [rescuer], rule)
    usd, _, _ = engine.retry_rescue(*engine.retry_draws(None, task, rule, rescuer, chance, drawn),
                                    decay=rec.rescue.decay, max_attempts=rec.rescue.max_attempts)
    assert payload["rescue"]["usd"] == usd

    def drawn_bands(config):
        (_, drawn), = belief.predict_with_draws(task, [config_from_any(config)], rule, rescue_usd=rec.rescue.usd)
        return within_bands(engine.band_set(drawn["g"], drawn["run"].sim_usd, drawn["ell"]), rec.rescue)

    reference, first = payload["reference"], payload["candidates"][0]
    for shown in (reference, first):
        bands = drawn_bands(shown["config"])
        assert set(bands["run_cost_usd"]) == {"50", "80", "90", "95"}
        assert shown["numbers"]["bands"] == bands
    edited = predict(session, {"config": first["config"]})  # the reference has a setting the page cannot send back
    assert edited["ok"], edited
    assert edited["numbers"]["bands"] == drawn_bands(first["config"])
