"""The onboard journey of loopmath's skill, synthetic: the commands it tells an agent to type, in their order.

Start here: `status --json` sends an empty store to onboarding. The dry run offers each labeller this machine can
run with its cost, then onboarding with the chosen labeller writes the runs, the usual rows and the first fit, and
the results page follows. From loopmath's tests/scenarios/test_skill_journeys.py, which keeps the other journeys and
whose environment this uses: the onboard tests' synthetic history as this machine's logs, a `claude` CLI that is
never run and no `codex`. `onboard` runs `loopmath adapters onboard`; the rest are loopmath's own commands.
"""

from __future__ import annotations

import contextlib
import io
from pathlib import Path

import pytest

from adapters_cli import main
from tests.scenarios.test_skill_journeys import as_json, page_of
from tests.scenarios.test_skill_journeys import skill_env as core_env


@contextlib.contextmanager
def skill_env(root: Path):
    """loopmath's journey environment, with the plugin's repo caches emptied."""
    with core_env(root) as fx:
        from loopmath_adapters.onboard import history

        for cache in (history._repo_cache, history._top_cache, history._origin_cache):
            cache.clear()
        yield fx


def call(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = main(list(argv))
        except SystemExit as exc:  # --help
            code = exc.code
    return code, out.getvalue(), err.getvalue()


@pytest.fixture(scope="module")
def onboard(tmp_path_factory):
    root = tmp_path_factory.mktemp("onboard")
    with skill_env(root):
        steps = {"home": root / "home"}
        steps["status_before"] = call("status", "--json")
        steps["dry"] = call("onboard", "--dry-run", "--json")
        steps["runs_after_dry"] = sorted((root / "home" / "runs").glob("*.ocp.json"))
        steps["onboard"] = call("onboard", "--labeler", "none", "--yes", "--json")
        steps["page"] = call("posterior", "--html")
        steps["status_after"] = call("status", "--json")
        yield steps


def test_start_here_sends_an_empty_store_to_onboarding(onboard):
    status = as_json(onboard["status_before"])
    assert status["exists"] is False and status["counts"]["runs"] == 0
    assert status["fit"]["latest"] is None and status["open_runs"] == []


def test_onboard_dry_run_offers_each_labeller_with_its_cost(onboard):
    dry = as_json(onboard["dry"])
    assert dry["ok"] is True  # one object with `ok` under --json (review round 1)
    options = dry["labeler"]["options"]
    assert [o["spec"].split(":")[0] for o in options] == ["claude", "none"]  # no codex on PATH
    assert options[0]["expected"]["usd"] > 0 and options[-1]["expected"]["usd"] == 0
    assert dry["groups"]["to_label"] == 2
    assert onboard["runs_after_dry"] == []


def test_onboard_writes_the_runs_the_usual_and_the_first_fit(onboard):
    obj = as_json(onboard["onboard"])
    assert obj["ok"] is True and obj["runs"]["written"] == 2
    assert obj["usual"] and obj["fit"]["error"] is None
    assert (onboard["home"] / "fits" / obj["fit"]["id"]).is_dir()


def test_onboard_ends_on_the_results_page(onboard):
    page = page_of(onboard["page"])
    assert page.suffix == ".html" and page.is_file()


def test_after_onboarding_start_here_sees_the_runs_and_the_fit(onboard):
    status = as_json(onboard["status_after"])
    assert status["exists"] is True and status["counts"]["runs"] == 2 and status["open_runs"] == []
    assert status["fit"]["latest"] == as_json(onboard["onboard"])["fit"]["id"]
