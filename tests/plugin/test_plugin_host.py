"""The host, and loading plugins into one."""

import sys
from importlib import metadata

import pytest
from plugin_helpers import SAMPLE, point

from loopmath.app import build
from loopmath.contracts import testing, warnings
from loopmath.plugin import GROUP, Host, install_command, load_plugins
from loopmath.plugin.known import KNOWN


class TestHost(testing.PluginHostContract):
    def make(self):
        return Host()


class TestLoadedHost(testing.PluginHostContract):
    def make(self):
        return load_plugins([])


class TestSampleGenerator(testing.GeneratorContract):
    @pytest.fixture(autouse=True)
    def loaded(self, sample, monkeypatch):
        monkeypatch.setattr("loopmath.app.REAL", {})
        self.make = load_plugins([sample]).added["generator", "sample"]


@pytest.mark.parametrize("name", ["", "Up", "two words", "-a", "a-", "a--b", "a_b", "a/b", "ä", "a\n", 3, None])
def test_a_name_that_cannot_be_typed_is_refused(name):
    host = Host()
    for call in (lambda: host.add_command("record", name, print), lambda: host.add_command(name, "x", print),
                 lambda: host.add_generator(name, print), lambda: host.add_adapter(name, print)):
        with pytest.raises(ValueError, match="lower case"):
            call()
    assert host.added == {}


def test_what_is_added_must_be_a_function():
    with pytest.raises(ValueError, match="a function is needed"):
        Host().add_generator("x", "not one")


def test_the_three_kinds_do_not_share_names():
    host = Host()
    host.add_command("record", "x", print)
    host.add_command("score", "x", print)
    host.add_generator("x", print)
    host.add_adapter("x", print)
    assert sorted(host.added) == [("adapter", "x"), ("command", "record", "x"), ("command", "score", "x"),
                                  ("generator", "x")]


def test_the_sample_joins(sample):
    host = load_plugins([sample])
    assert host.warnings == [] and [p.name for p in host.plugins] == ["sample"]
    assert host.plugins[0].added == (("command", "record", "count"), ("generator", "sample"), ("adapter", "sample"))
    assert host.owner(("adapter", "sample")) == "sample" and host.plugins[0].why is None


def test_the_sample_adapter_reads_a_file(sample, tmp_path):
    path = tmp_path / "rows"
    path.write_text('{"id": "r-1"}\n\n{"id": "r-2"}\n')
    assert load_plugins([sample]).added["adapter", "sample"]().rows(path) == [{"id": "r-1"}, {"id": "r-2"}]


def test_no_plugin_at_all():
    host = load_plugins([])
    assert (host.added, host.plugins, host.warnings) == ({}, [], [])


BROKEN = {
    "raises_on_import": ("raise RuntimeError('no good')", "RuntimeError: no good"),
    "syntax": ("def join(:", "SyntaxError"),
    "imports_what_is_not_there": ("import loopmath_not_there", "No module named 'loopmath_not_there'"),
    "has_no_join": ("x = 1", "AttributeError"),
    "join_is_no_function": ("join = 3", "is no function"),
    "raises_in_join": ("def join(host):\n    host.add_adapter('half', print)\n    raise KeyError('x')", "KeyError"),
    "leaves": ("import sys\nsys.exit(7)", "SystemExit: 7"),
    "bad_name": ("def join(host):\n    host.add_command('Record', 'x', print)", "lower case"),
    "two_of_one_name": ("def join(host):\n    host.add_adapter('a', print)\n    host.add_adapter('a', print)",
                        "is there already"),
    "cannot_say_why": ("class Odd(Exception):\n    def __str__(self):\n        raise ValueError\nraise Odd()", "Odd"),
    "half_a_character": ("raise RuntimeError('a\\udcffb')", "\\udcff"),
    "many_lines": ("raise RuntimeError('a\\nb' + 'c' * 9999)", "a b"),
}


@pytest.mark.parametrize("what", sorted(BROKEN))
def test_a_broken_plugin_is_named_and_adds_nothing(what, module, sample):
    text, says = BROKEN[what]
    host = load_plugins([module(f"broken_{what}", text), sample])
    assert [p.name for p in host.plugins if p.why is None] == ["sample"]
    assert len(host.warnings) == 1 and says in host.warnings[0]["text"]
    said = host.warnings[0]
    assert said["code"] == "plugin_broken" and f"broken-{what.replace('_', '-')}" in said["text"] and said["hint"]
    assert "\n" not in said["text"] and len(said["text"]) < 450 and said["text"].encode("utf-8")
    assert set(host.added) == {("command", "record", "count"), ("generator", "sample"), ("adapter", "sample")}


def test_a_plugin_whose_package_is_gone_is_named():
    host = load_plugins([point("loopmath_gone:join", "gone")])
    assert host.added == {} and "No module named 'loopmath_gone'" in host.warnings[0]["text"]


def test_an_interrupt_is_not_a_fault_of_the_plugin(module):
    with pytest.raises(KeyboardInterrupt):
        load_plugins([module("broken_stop", "raise KeyboardInterrupt")])


def test_two_plugins_that_add_one_thing(module):
    add = "def join(host):\n    host.add_adapter('same', print)\n    host.add_generator('{0}', print)"
    host = load_plugins([module("plug_b", add.format("b")), module("plug_a", add.format("a"))])
    assert set(host.added) == {("adapter", "same"), ("generator", "a")}
    assert host.owner(("adapter", "same")) == "plug-a" and "plug-b" in host.warnings[0]["text"]


def test_what_a_plugin_prints_is_not_on_standard_output(module, capsys):
    load_plugins([module("plug_loud", "print('at import')\ndef join(host):\n    print('in join')")])
    out = capsys.readouterr()
    assert out.out == "" and "at import" in out.err and "in join" in out.err


def test_the_default_host_is_made_with_nothing():
    app = build({"plugins": load_plugins})
    assert isinstance(app.plugins, Host) and app.name_of("plugins") == "loopmath.plugin.load.load_plugins"


# The packages that are installed.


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


def mine(host):
    """The plugins of this test, whatever else is installed."""
    return [p for p in host.plugins if (p.package or "").startswith("loopmath-test")]


def test_the_entry_points_of_installed_packages_are_found(package, sample):
    project = (SAMPLE / "pyproject.toml").read_text()
    assert f'[project.entry-points."{GROUP}"]\nsample = "{sample.value}"' in project
    package("loopmath-test-sample", f"[console_scripts]\nx = y:z\n\n[{GROUP}]\nsample = {sample.value}\n", "0.3")
    host = load_plugins()
    assert [(p.name, p.package, p.version, p.why) for p in mine(host)] == [("sample", "loopmath-test-sample", "0.3", None)]
    assert ("command", "record", "count") in host.added


def test_one_package_twice_on_the_path_is_one_plugin(package, sample):
    for folder in ("one", "two"):
        package("loopmath-test-sample", f"[{GROUP}]\nsample = {sample.value}\n", folder=folder)
    assert len(mine(load_plugins())) == 1


def test_two_packages_with_a_plugin_of_one_name(package, sample, module):
    other = module("plug_other", "def join(host):\n    host.add_adapter('other', print)")
    package("loopmath-test-late", f"[{GROUP}]\nsample = {other.value}\n", folder="late")
    package("loopmath-test-early", f"[{GROUP}]\nsample = {sample.value}\n", folder="early")  # put before the other
    host = load_plugins()
    assert {p.package: p.why is None for p in mine(host)} == {"loopmath-test-early": True, "loopmath-test-late": False}
    assert ("adapter", "other") not in host.added
    assert any("loopmath-test-early has a plugin of that name too" in w["text"] for w in host.warnings)


@pytest.mark.parametrize("text", [f"[{GROUP}]\nno equals sign here\n", f"[{GROUP}]\nsample = a b c : : d\n"])
def test_a_package_that_cannot_be_read(package, text):
    """Python's own `entry_points` raises for the first of these, for every package at once."""
    package("loopmath-test-bad", text)
    host = load_plugins()
    assert host.warnings and not [p for p in mine(host) if p.why is None]


@pytest.mark.parametrize("text", [b"[console_scripts]\nno equals sign here\n", b"\xff\xfe[" + GROUP.encode("utf-16-le"),
                                  b""])
def test_a_package_of_somebody_else_that_cannot_be_read_is_passed_by(package, text, sample):
    package("loopmath-test-sample", f"[{GROUP}]\nsample = {sample.value}\n", folder="after")
    package("loopmath-test-else", text, folder="before")  # first on the path
    host = load_plugins()
    assert [p.package for p in mine(host)] == ["loopmath-test-sample"]
    assert not any(w["code"] == "plugin_unreadable" for w in host.warnings)


def test_packages_that_cannot_be_looked_up(monkeypatch):
    def fails():
        raise OSError("the disk is gone")

    monkeypatch.setattr(metadata, "distributions", fails)
    host = load_plugins()
    assert host.added == {} and [w["code"] for w in host.warnings] == ["plugin_unreadable"]
    assert "the disk is gone" in host.warnings[0]["text"]


def test_the_warnings_are_registered():
    assert {"plugin_broken", "plugin_command", "plugin_unreadable"} <= set(warnings.codes())


def test_the_command_that_installs_one():
    assert sorted(KNOWN) == ["adapters", "harness", "ocp-old", "research"]
    for package, says in KNOWN.values():
        assert package.startswith("loopmath-") and says
    assert install_command("loopmath-harness", "uv") == "uv tool install loopmath --with loopmath-harness"
    assert install_command("loopmath-b", "uv", ["loopmath-c", "loopmath-a", "loopmath-b"]) == (
        "uv tool install loopmath --with loopmath-a --with loopmath-b --with loopmath-c")
    assert install_command("loopmath-harness", "pipx", ["loopmath-a"]) == "pipx inject loopmath loopmath-harness"
    made = install_command("loopmath-harness", "pip", ["loopmath-a"])
    assert made.endswith(" -m pip install loopmath-harness") and sys.executable in made
