"""Fixtures for the tests of `loopmath ui`. A page is drawn two ways: in Node with a small stand in for the document,
and in headless Chrome with the probe of the view tests. Both skip as the view tests do when Node or Chrome is not
there."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.ui._ui_helpers import ASSETS, CHROME, DRAW_JS, PROBE, Shell, an_app, fill


@pytest.fixture
def shell(capsys, tmp_path):
    return Shell(an_app(tmp_path), capsys)


@pytest.fixture
def full(shell):
    shell.experiment = fill(shell.app)
    return shell


@pytest.fixture
def draw(tmp_path):
    """Draw a page in Node: `common.js` and `ui.js` run against a stand in for the document that holds the page's
    data, and the HTML `ui.js` puts in the page comes back. Skips without Node."""
    node = shutil.which("node")
    if not node:
        pytest.skip("node not found; the page script did not run")
    runner = tmp_path / "draw.js"
    runner.write_text(DRAW_JS, encoding="utf-8")

    def run(page_name, data):
        source = tmp_path / "data.json"
        source.write_text(json.dumps({"page": page_name, "data": data}), encoding="utf-8")
        done = subprocess.run([node, str(runner), str(ASSETS / "common.js"), str(ASSETS / "ui.js"), str(source)],
                              capture_output=True, text=True, timeout=60)
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)["html"]

    return run


@pytest.fixture
def probe(tmp_path):
    """Load a page in headless Chrome with no network and run a script in it, with the probe of the view tests. Skips
    without Node or Chrome, as they do."""
    node = shutil.which("node")
    if not node or not CHROME.exists():
        pytest.skip("node or Google Chrome not found; the in-page check did not run")

    def run(page: Path, script: str) -> dict:
        path = tmp_path / f"probe-{page.stem}.js"
        path.write_text(script, encoding="utf-8")
        done = subprocess.run([node, str(PROBE), str(page), str(path)], capture_output=True, text=True, timeout=120)
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    return run
