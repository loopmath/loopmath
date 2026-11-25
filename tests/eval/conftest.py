"""Shared pytest setup for the eval tests.

Recovery checks that need many fits are marked `slow` (PRD section 10). They are skipped
by default so the repository suite stays fast; set LOOPMATH_EVAL_SLOW=1 to run them.

`small` is the small study of the test data folder, taken through a log: its lines are written, the
store is made from them, and the folder is made from the store.
"""
import os
from pathlib import Path

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: many-fit recovery check; runs only with LOOPMATH_EVAL_SLOW=1")


def pytest_collection_modifyitems(config, items):
    if os.environ.get("LOOPMATH_EVAL_SLOW") == "1":
        return
    skip = pytest.mark.skip(reason="slow recovery check; set LOOPMATH_EVAL_SLOW=1 to run")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def small(tmp_path_factory):
    from loopmath.app import build
    from loopmath.contracts import pipeline
    from loopmath.score import study

    app, root = build(home=tmp_path_factory.mktemp("home")), tmp_path_factory.mktemp("study")
    given = study.read_folder(Path(__file__).parent / "data" / "study-small")
    pipeline.refresh(app)
    plan = study.plan(app.store, app.log, "small", given, "2026-11-25T00:00:00+00:00")
    app.log.attach(plan.definition)
    assert app.log.append(plan.lines).ok
    pipeline.refresh(app)
    study.write_folder(root, study.tables(app.store, app.log, "small"))
    return root
