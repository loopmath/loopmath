"""The sample plugin on the path, modules made on the spot, and a command line that has the commands of plugins."""

import sys

import pytest
from plugin_helpers import ALL_FAKE, SAMPLE, Shell, point

from loopmath.app import build
from loopmath.plugin import load_plugins


@pytest.fixture
def sample(monkeypatch):
    """The entry point of the sample plugin, whose module is on the path for this test."""
    monkeypatch.syspath_prepend(SAMPLE / "src")
    monkeypatch.delitem(sys.modules, "loopmath_sample", raising=False)
    yield point("loopmath_sample:join")
    sys.modules.pop("loopmath_sample", None)


@pytest.fixture
def module(tmp_path, monkeypatch):
    """Puts a module on the path, and gives the entry point of its `join`."""
    made = []

    def put(name, text):
        (tmp_path / "modules").mkdir(exist_ok=True)
        (tmp_path / "modules" / f"{name}.py").write_text(text)
        monkeypatch.syspath_prepend(tmp_path / "modules")
        made.append(name)
        return point(f"{name}:join", name.replace("_", "-"))

    yield put
    for name in made:
        sys.modules.pop(name, None)


@pytest.fixture
def shell(tmp_path, monkeypatch, capsys):
    """Gives a command line on the fakes, with the plugins of some entry points."""
    def make(*points):
        app = build({**ALL_FAKE, "plugins": lambda: load_plugins(points)}, home=tmp_path / "home")
        return Shell(app, monkeypatch, capsys)

    return make
