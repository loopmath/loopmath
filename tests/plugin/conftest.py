"""The sample plugin on the path, modules made on the spot, and a command line that has the commands of plugins."""

import sys

import pytest
from plugin_helpers import ALL_FAKE, SAMPLE, Shell, point

from loopmath.app import build
from loopmath.plugin import load_plugins


@pytest.fixture(autouse=True)
def nothing_is_loaded(monkeypatch):
    """What a test installs is looked up and loaded anew."""
    monkeypatch.setattr("loopmath.plugin.load._JOINED", {})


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
def shell(tmp_path, capsys):
    """Gives a command line on the fakes, with the plugins of some entry points, or with another host."""
    def make(*points, host=None):
        app = build({**ALL_FAKE, "plugins": host or (lambda: load_plugins(points))}, home=tmp_path / "home")
        return Shell(app, capsys)

    return make


@pytest.fixture
def package(tmp_path, monkeypatch):
    """Puts the metadata of a package on the path, as an installer writes it."""
    def put(name, points, version="1.0", folder="site"):
        info = tmp_path / folder / f"{name.replace('-', '_')}-{version}.dist-info"
        info.mkdir(parents=True)
        if version is not None and points is not None:
            (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
            (info / "entry_points.txt").write_bytes(points if isinstance(points, bytes) else points.encode())
        monkeypatch.syspath_prepend(tmp_path / folder)
        return info

    return put
