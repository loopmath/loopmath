"""The pages and the builder on the application as it is wired, with nothing fake: the store on disk, the real describer
and the live belief of the main engine."""

import json
import math
import shutil
import subprocess

import pytest

from loopmath.app import build
from loopmath.builder import server
from loopmath.builder.context import build_session, context_payload, rec_config, within_bands
from loopmath.builder.predict import predict
from loopmath.contracts import builders, testing
from loopmath.contracts.builders import Plan
from loopmath.recommend import engine
from loopmath.recommend.storeread import config_from_any
from loopmath.ui import live
from loopmath.views.common import extract_data

from tests.ui._ui_helpers import CHROME, PROBE, Shell, options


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


@pytest.fixture(scope="module")
def rescue_off(tmp_path_factory):
    """The two block fixture with seed 1 on the real application, with no rescue in `config.toml`, and the builder's
    session on its live belief."""
    home = tmp_path_factory.mktemp("rescue-off") / "home"
    app = build({}, home=home)
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.toml").write_text('[rescue]\nkind = "none"\n', encoding="utf-8")
    assert builders.build_log(testing.a_truth(), Plan(blocks=2, budget={"runs": 40, "usd": 100.0}), 1).put(app.log).ok
    given = live(app)
    session, code = build_session(options(), given)
    assert code == 0 and session.rec.rescue.kind == "none"
    return given, session


def recommended(given, session):
    """The recommended option's number on the page, its numbers on the first page, and the live belief's chance."""
    payload = context_payload(session)
    goal = payload["goal_config_id"]
    option = next(c["option"] for c in payload["choices"] if c["key"] == "goal")
    shown = next(c for c in payload["candidates"] if c["config"]["id"] == goal)["numbers"]
    chance = given.belief.predict(session.task, rec_config(session.rec, goal), session.rule).p_success.mean
    return option, shown, chance


def test_with_rescue_off_the_first_page_holds_the_beliefs_chance(rescue_off):
    """With no rescue the page cannot read a chance from the rescue cost, so a candidate on the first page carries the
    belief's own chance, as an edited prediction does, and the page never reads it from the middle of a band."""
    option, shown, chance = recommended(*rescue_off)
    lo, hi = shown["bands"]["chance"]["50"]
    assert round(100 * chance) != round(50 * (lo + hi))  # the fixture is still one where the middle is wrong
    assert shown["chance"]["mean"] == engine.r6(chance)


CARD = r"""(async () => {
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const until = async f => {
    for (let i = 0; i < 200; i++) { try { if (f()) return true; } catch (e) { /* not yet */ } await sleep(100); }
    return false;
  };
  const q = s => document.querySelector(s);
  await until(() => q('#chart circle[data-o="OPTION"]'));
  q('#chart circle[data-o="OPTION"]').dispatchEvent(new MouseEvent('click', { bubbles: true }));
  await until(() => q('#tapcard .nums'));
  return { title: q('#tapcard .t').textContent, nums: q('#tapcard .nums').textContent };
})()"""


def test_with_rescue_off_the_recommended_card_shows_the_beliefs_chance(rescue_off, tmp_path):
    """The card of the recommended option, tapped on the page in headless Chrome, says the live belief's chance."""
    node = shutil.which("node")
    if not node or not CHROME.exists():
        pytest.skip("node or Google Chrome not found; the in-page check did not run")
    given, session = rescue_off
    option, _, chance = recommended(given, session)
    script = tmp_path / "card.js"
    script.write_text(CARD.replace("OPTION", str(option)), encoding="utf-8")
    srv, thread = server.start(session, 0)
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    try:
        done = subprocess.run([node, str(PROBE), url, str(script)], capture_output=True, text=True, timeout=120,
                              stdin=subprocess.DEVNULL)
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=10)
    assert done.returncode == 0, done.stderr[-800:]
    got = json.loads(done.stdout.strip().splitlines()[-1])
    assert got["exceptions"] == [] and got["console_errors"] == [], got
    assert all(u.startswith(url) for u in got["network"]), got["network"]
    card = got["result"]
    assert card["title"].startswith(f"Option {option} (recommended)"), card
    assert card["nums"].startswith(f"{math.floor(100 * chance + 0.5)}% chance"), (card, chance)  # `pct` in builder.js
