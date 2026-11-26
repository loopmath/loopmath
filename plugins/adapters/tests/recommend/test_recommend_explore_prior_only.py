"""A prior-only store offers an exploration pair on every fit (spec 04 section 6, spec 05 section 4).

The store is the skill dry run's onboard fixture: a fresh task on a store with no runs of its own, where a
success logit's variance is about 10. There a Newton step on the success head, linearized at the mean, lowered
every related candidate's expected chance after the simulated run by about 6 points; that outweighed the gain of
trying anything, so G clipped to 0 and no pair was offered on about one fit in six. The fits below were four that
lost it when a fit's draws were seeded by its id; since 0.2.1 they are seeded by the fit's `seed_key`, a hash of
its input rows, so each id gets its own pinned clock (and its own onboard and store): four clocks, four sets of
rows, four seeds. The success update is now exact over the draws. The seeds leave out the shipped prior's repo
salt (`salt_free_key`), so a rebuild of the prior with a new salt does not reseed them. Every test runs under
both levels (`belief.level`): 0.3.5's `shared` and the default, `store`.

From loopmath's tests/recommend: the store is made by onboarding, which left with the adapters plugin, so
`loopmath adapters onboard` makes it here, in a process that loads the plugin from its entry point.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime as dt
import importlib.util
import io
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import adapters_cli
from loopmath.belief import fit as F
from loopmath.belief import lookahead as L
from loopmath.belief import state as S
from loopmath.cli import main
from loopmath.recommend import gain as G

_spec = importlib.util.spec_from_file_location(
    "onboard_fixture_for_explore", adapters_cli.REPO / "tests" / "onboard" / "onboard_fixture.py")
fixture = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = fixture  # its dataclasses look their module up while the class is built
_spec.loader.exec_module(fixture)

LOST = ("fit_20260924205028", "fit_20260924205053", "fit_20260924210158", "fit_20260924210206")
# The fixture's sessions are dated from its clock, and the draws follow the data (seed_key), so each fit's clock
# is pinned, one minute apart: four seeds, the same every time.
CLOCK = dt.datetime(2026, 9, 20, 12, tzinfo=dt.timezone.utc)
CLOCKS = {fit_id: CLOCK + dt.timedelta(minutes=i) for i, fit_id in enumerate(LOST)}
MANY_DRAWS = 8000
# How many times the floor (1% of the goal's cost per accepted result) the pair's gain must clear. This depends on
# the shipped prior, not on its repo salt (`salt_free_key`). On the 0.2.2 prior the four fits cleared it 18.5 to
# 19.6 times. On 0.2.3's the goal is a claude-sonnet-5 and gpt-6-luna workflow at about $0.036 per accepted result,
# so the floor fell about 6x (0.0022 to about 0.00036) and the gain more: the four fits clear it 3.6 to 8.5 times
# and 8000 draws 4.2, the same with the bundle's repos hashed under another salt (4.3 to 7.3 and 4.4 while the
# salt still reseeded them), so 5, the bar before, sat inside that spread.
# Under the store level (the default from 0.4.0) the prior-only store's chances are lower and wider, so the goal
# moves to a stronger and costlier workflow ($0.034 to $2.42 per accepted result on the second fit): the floor
# rises about 71x and the pair's gain about 32x. The four fits clear it 1.54 to 3.92 times at 400 draws, and the
# first 2.15 times at 8000.
PAIR_MARGIN = {"shared": 3, "store": 1.25}
MANY_MARGIN = {"shared": 3, "store": 2}
# TB-anchored costs change the screened cohort under the store level: across
# the four clocks its median success variance is 7.61 to 7.82 (formerly 8.11
# to 8.12). The success posterior is identical for fixed candidates. Keep a
# broad high-variance check, and test the exact update below on every candidate.
SCREEN_VARIANCE_RANGE = {"shared": (8.0, 13.0), "store": (7.0, 13.0)}
LABELER = """\
import json, sys
req = json.load(sys.stdin)
print(json.dumps({"labels": [{"id": it["id"], "type": "bug_fix", "subtype": None, "confidence": 0.8,
                              "features": {"size": "s", "lang": "python"}, "title": "Fix the crash"}
                             for it in req["items"]]}))
"""
RECOMMEND = ("recommend", "--type", "bug_fix", "--repo", "acme/app", "--title", "Fix the crash on empty input",
             "--feature", "size=s", "--feature", "lang=python", "--json")
# The prior build hashes each non-public repo with a salt drawn per build (`priors/reduce.py`, `repo_hash`), and a
# fit's `seed_key` hashes every row, the shipped rows included, so each rebuild of the prior reseeded these fits
# and moved the margin above even with the same runs.
SALTED_REPO = re.compile(r"repo_[0-9a-f]{12}")
INPUT_KEY = F.input_key


def salt_free_key(heads_rows: dict, specs: list, settings: dict) -> str:
    """The fit's `seed_key` over its rows with every salted repo hash blanked: the same key for any salt. It fails
    when it blanks nothing, so a new `repo_hash` format cannot quietly bring the salt back into the seeds."""
    blanked = 0

    def blank(term: tuple) -> tuple:
        nonlocal blanked
        out = []
        for x in term:
            if isinstance(x, str):
                x, n = SALTED_REPO.subn("repo_salted", x)
                blanked += n
            out.append(x)
        return tuple(out)

    rows = {name: dataclasses.replace(hr, rows=[type(row)(blank(t) for t in row) for row in hr.rows])
            for name, hr in heads_rows.items()}
    assert blanked, f"no {SALTED_REPO.pattern} in the fit's rows: has the prior's repo_hash format changed?"
    return INPUT_KEY(rows, specs, settings)


def recommend_on(env: dict, fit_id: str, draws: int | None = None) -> dict:
    """Refit the store under `fit_id` (unless it is the latest already), recommend in process, and take the
    look-ahead of every screened candidate against the pool the recommendation used."""
    with pytest.MonkeyPatch.context() as mp:
        for k in ("HOME", "LOOPMATH_HOME", "LOOPMATH_CACHE_DIR"):
            mp.setenv(k, env[k])
        store = Path(env["LOOPMATH_HOME"])
        if not (store / "fits" / fit_id).is_dir():
            mp.setattr(F, "new_fit_id", lambda fits, now: fit_id)
            mp.setattr(F, "input_key", salt_free_key)  # this fit only: no other fit runs in recommend_on
            F.fit(store)
        if draws is not None:
            mp.setattr(S, "N_DRAWS", draws)
            mp.setattr(L, "N_DRAWS", draws)
        seen: dict = {}
        scores = G.lookahead_scores

        def spy(belief, task, goal, screened, pool, rule, rescue_usd):
            seen.update(belief=belief, task=task, goal=goal, screened=screened, pool=pool, rule=rule, rescue=rescue_usd)
            return scores(belief, task, goal, screened, pool, rule, rescue_usd)

        mp.setattr(G, "lookahead_scores", spy)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert main(list(RECOMMEND)) == 0
        rec = json.loads(out.getvalue())
        assert rec["fit"]["id"] == fit_id
        state, task, rule = seen["belief"], seen["task"], seen["rule"]
        pool = [c.config for c in seen["pool"]]
        outcomes = [L._outcomes(state, task, c.config, seen["goal"].config, pool, rule, seen["rescue"])
                    for c in seen["screened"]]
        variance = L._prepare(state, task, [c.config for c in seen["screened"]], rule).success.var
    floor = G.QUALIFY_SHARE * seen["goal"].prediction.ell.usd.mean
    return {"rec": rec, "outcomes": outcomes, "variance": variance, "floor": floor, "seed_key": state.seed_key}


def onboarded(tmp_path_factory, clock: dt.datetime, level: str) -> dict:
    """Onboard the fixture dated from `clock` into a new store, as the dry run does, under `level` (the default
    unless `shared`); the environment to use it."""
    tmp = tmp_path_factory.mktemp("prior_only")
    hist = fixture.build_history(tmp, now=clock)
    home = tmp / "home"
    home.mkdir()
    (home / ".claude").symlink_to(hist.logs)
    (home / ".codex").symlink_to(hist.logs)
    (tmp / "labeler.py").write_text(LABELER, encoding="utf-8")
    env = {"PATH": "/usr/bin:/bin", "HOME": str(home), "LOOPMATH_HOME": str(tmp / "store"),
           "LOOPMATH_CACHE_DIR": str(tmp / "cache"), "PYTHONPATH": adapters_cli.path(), "PYTHONDONTWRITEBYTECODE": "1",
           "NO_COLOR": "1", "PYTHON_COLORS": "0", "LANG": "en_US.UTF-8", "LOOPMATH_NO_UPDATE_CHECK": "1"}
    res = subprocess.run([sys.executable, "-c", adapters_cli.LAUNCH, "onboard", "--labeler",
                          f"command:{sys.executable} {tmp / 'labeler.py'}", "--since", "3650d", "--yes", "--json"],
                         env=env, cwd=tmp, text=True, capture_output=True, stdin=subprocess.DEVNULL, timeout=180)
    assert res.returncode == 0, res.stderr[-800:]
    if level == "shared":
        assert main(["config", "set", "belief.level", "shared", "--home", env["LOOPMATH_HOME"]]) == 0
    return env


@pytest.fixture(scope="module", params=["shared", "store"])
def runs(request, tmp_path_factory):
    """Onboard the fixture at each lost fit's clock and recommend on that fit, and on the first at MANY_DRAWS too,
    under each level."""
    out = {"level": request.param}
    for fit_id in LOST:
        env = onboarded(tmp_path_factory, CLOCKS[fit_id], request.param)
        out[fit_id] = recommend_on(env, fit_id)
        if fit_id == LOST[0]:
            out["many"] = recommend_on(env, fit_id, MANY_DRAWS)
    return out


def pair_pick(run: dict) -> dict:
    rec = run["rec"]
    assert "pair" in [c["key"] for c in rec["choices"]]
    pick = rec["exploration"]["best_value"]
    assert "candidate" in pick, pick
    return pick


def test_the_four_fits_have_four_seeds(runs):
    assert len({runs[fit_id]["seed_key"] for fit_id in LOST}) == len(LOST)


@pytest.mark.parametrize("fit_id", LOST)
def test_a_fit_that_lost_its_pair_offers_one(runs, fit_id):
    run = runs[fit_id]
    assert run["rec"]["goal"]["config"]
    assert pair_pick(run)["gain_per_run"]["usd"] > PAIR_MARGIN[runs["level"]] * run["floor"]


@pytest.mark.parametrize("fit_id", LOST)
def test_the_success_update_is_exact_where_the_logit_variance_is_about_10(runs, fit_id):
    """For every screened candidate: each configuration's g after the simulated verdict, averaged over it, is its
    g now to float precision, and the gain before its clip at 0 is not negative."""
    run = runs[fit_id]
    low, high = SCREEN_VARIANCE_RANGE[runs["level"]]
    assert low < float(np.median(run["variance"])) < high
    for o in run["outcomes"]:
        np.testing.assert_allclose(o.pz @ o.g_after, o.g_now, rtol=1e-9, atol=0)
        assert o.raw_gain() >= -1e-12
    # The cost screen can include useful contenders below the pair's qualifying
    # floor. Every screened gain stays positive; the pair-pick tests above still
    # require the selected pick to clear PAIR_MARGIN times that same floor.
    minimum = run["floor"] if runs["level"] == "shared" else 0.0
    assert min(o.raw_gain() for o in run["outcomes"]) > minimum


def test_the_pair_is_the_same_with_many_more_draws(runs):
    """Selection noise: the best of 50 draw-based gains does not clear the floor by chance. With 8000 draws
    the pair is offered, with the same pick under `shared`, and every screened gain is still positive. Under the
    store level the first fit's pick is a near tie (a gpt-6.1-sol/xhigh reviewer at 400 draws, all gpt-6-luna/max
    at 8000), so the picks are not compared."""
    few, many = runs[LOST[0]], runs["many"]
    pick = pair_pick(many)
    if runs["level"] == "shared":
        assert pick["candidate"]["config"] == pair_pick(few)["candidate"]["config"]
    assert pick["gain_per_run"]["usd"] > MANY_MARGIN[runs["level"]] * many["floor"]
    for o in many["outcomes"]:
        np.testing.assert_allclose(o.pz @ o.g_after, o.g_now, rtol=1e-9, atol=0)
        assert o.raw_gain() > 0
