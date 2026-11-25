"""The commands that plugins add, and `self plugins`."""

import argparse
import json
import re
import subprocess
import sys

import pytest
from plugin_helpers import ALL_FAKE, SAMPLE, WIRED, point

from loopmath import cmd, kit
from loopmath.app import build
from loopmath.cmd import entry
from loopmath.cmd.self.plugins import attach
from loopmath.contracts import testing
from loopmath.plugin import GROUP, load_plugins

README = SAMPLE.parent / "README.md"
BROKEN = "raise RuntimeError('no good')"


def commands(parser, words=()):
    """Every command of a parser, with its words."""
    yield words, parser
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, child in action.choices.items():
                yield from commands(child, (*words, name))


CORE = sorted({words for words, _ in commands(entry.parser())})


# The sample.


def test_the_sample_command_appears_and_runs(shell, sample, tmp_path):
    run = shell(sample)
    assert re.search(r"count\s+say how many lines of each kind the log has", run("record", "--help"))
    assert "--kind KIND" in run("record", "count", "--help")
    assert run("record", "count") == "no lines\n"
    rows = tmp_path / "rows"
    rows.write_text("".join(json.dumps(testing.a_row(f"r-{n}")) + "\n" for n in range(3)))
    run("record", "add", rows)
    assert run("record", "count") == "run 3\n"
    assert run.json("record", "count") == {"schema": "sample.count/1", "counts": {"run": 3}}
    assert run.json("record", "count", "--kind", "score")["counts"] == {}
    assert run.err == ""


def test_with_no_plugin_the_commands_are_the_core_s(shell):
    run, parser = shell(), entry.parser()
    assert attach(parser, run.app) == []
    assert sorted({words for words, _ in commands(parser)}) == CORE
    run("record", "count", code=2)
    assert "invalid choice" in run.err


def test_nothing_has_to_be_built_to_attach(sample, monkeypatch):
    """Help is printed before an application is made, so it stays quick."""
    monkeypatch.setattr("loopmath.plugin.load_plugins", lambda: load_plugins([sample]))
    monkeypatch.setattr("loopmath.plugin.load.find", lambda: ([], []))
    monkeypatch.setattr("loopmath.app.build", lambda *a, **k: pytest.fail("built"))
    parser = entry.parser()
    assert attach(parser) == []
    assert ("record", "count") in {words for words, _ in commands(parser)}


def test_attaching_loads_no_station_and_no_contracts():
    """`tests/contracts` wants the same of `--help`, so it holds there too once `main` attaches."""
    found = subprocess.run(
        [sys.executable, "-c", "import sys; from loopmath.cmd import entry; from loopmath.cmd.self.plugins import attach; "
         "attach(entry.parser()); print(' '.join(m for m in sys.modules if m.startswith('loopmath.') or m == 'scipy'))"],
        capture_output=True, text=True, check=True).stdout.split()
    assert "loopmath.plugin.load" in found
    assert not [m for m in found if m.startswith(("scipy", "loopmath.contracts", "loopmath.app", "loopmath.decide",
                                                  "loopmath.engines", "loopmath.log"))]


# A plugin that is broken.


def test_a_broken_plugin_breaks_no_core_command(shell, module, sample):
    run = shell(module("broken_at_import", BROKEN), sample)
    for words in CORE:
        assert "usage:" in run(*words, "--help")
        assert run.err.count("warning: plugin broken-at-import is not used: RuntimeError: no good") == 1
    assert run("record", "count") == "no lines\n"
    failed = run.json("next", code=1)  # an error of the core is said as ever
    assert failed["schema"] == "loopmath.error/1" and failed["hint"].startswith("define one first")
    assert run.json("record", "check")["ok"] is True


ADDS = {
    "raises": "def add(parser):\n    raise RuntimeError('no good')",
    "leaves": "def add(parser):\n    parser.error('no good')",
    "gives_nothing": "def add(parser):\n    parser.add_argument('--x')",
    "has_json_too": "def add(parser):\n    parser.add_argument('--json')\n    return print",
    "bad_help": "def add(parser):\n    parser.add_argument('--x', help='50% of')\n    parser.format_help()\n    return print",
    "takes_nothing": "def add():\n    return print",
    "prints": "def add(parser):\n    print('loud')\n    raise RuntimeError('no good')",
    "odd_doc": "class Add:\n    __doc__ = property(lambda self: 1 / 0)\n    def __call__(self, parser):\n        return print\n"
               "add = Add()",
}


@pytest.mark.parametrize("what", sorted(ADDS))
def test_a_command_that_cannot_be_made(what, shell, module, sample):
    broken = module(f"plug_{what}", f"{ADDS[what]}\ndef join(host):\n    host.add_command('record', 'mine', add)\n"
                                    "    host.add_command('record', 'other', good)\n"
                                    "def good(parser):\n    return lambda args, app: print('fine') or 0\n")
    run = shell(broken, sample)
    assert run.json("record", "check")["ok"] is True
    assert run.err.count(f"warning: command record mine of plugin {broken.name} does not work: ") == 1
    assert "count" in run("record", "--help") and run("record", "other") == "fine\n"
    if what != "odd_doc":  # that one is not there at all
        assert "does not work" in run.json("record", "mine", code=1)["error"]
    shown = run.json("self", "plugins", "list")
    assert [p["commands"] for p in shown["plugins"]] == [["record other"], ["record count"]]
    assert [w["code"] for w in shown["warnings"]] == ["plugin_command"]
    assert "does not work" in run("self", "plugins", "list")


@pytest.mark.parametrize("doc", ["50% of %(nothing)s", "%", "half \\udcff", "%(prog)s", "", "   ", "two\nlines"])
def test_a_docstring_breaks_no_help(doc, shell, module):
    run = shell(module("plug_doc", f"def add(parser):\n    return print\nadd.__doc__ = {doc!r}\n"
                                   "def join(host):\n    host.add_command('record', 'mine', add)"
                                   "\n    host.add_command('new', 'mine', add)"))
    for words in (("record", "--help"), ("record", "mine", "--help"), ("new", "--help"), ("--help",)):
        assert "usage:" in run(*words) and run.err == ""


def test_the_name_of_a_plugin_breaks_no_help(shell, module):
    made = module("plug_new", "def add(parser):\n    return print\ndef join(host):\n    host.add_command('new', 'x', add)")
    run = shell(point(made.value, "50% of %(nothing)s"))
    assert "50% of" in run("--help") and "usage:" in run("new", "--help")


# Where a command goes.


def test_a_command_of_the_core_is_not_replaced(shell, module):
    run = shell(module("plug_thief", "def add(parser):\n    return lambda args, app: 99\ndef join(host):\n"
                       "    host.add_command('record', 'check', add)\n    host.add_command('next', 'act', add)"))
    assert run.json("record", "check")["ok"] is True
    assert run.err.count("loopmath has a command of that name") == 2
    assert run.json("self", "plugins", "list")["plugins"][0]["commands"] == []


def test_a_group_that_is_not_there_is_made(shell, module):
    run = shell(module("plug_group", "def add(parser):\n    '''do it'''\n    parser.add_argument('word')\n"
                       "    return lambda args, app: print(args.word, args.json) or 0\n"
                       "def join(host):\n    host.add_command('mine', 'do', add)"))
    assert "commands of plugin plug-group" in run("--help") and "do it" in run("mine", "--help")
    assert run("mine", "do", "x") == "x False\n"
    assert "mine needs a command" in run.json("mine", code=1)["error"]


def test_a_command_may_have_commands_of_its_own(shell, module):
    run = shell(module("plug_deep", "def add(parser):\n    inner = parser.add_subparsers(dest='inner', required=True)\n"
                       "    inner.add_parser('a').add_argument('--n', type=int)\n"
                       "    return lambda args, app: print(args.inner, args.n) or 0\n"
                       "def join(host):\n    host.add_command('mine', 'deep', add)"))
    assert run("mine", "deep", "a", "--n", "3") == "a 3\n"
    run("mine", "deep", code=2)


def test_a_group_that_is_a_command_keeps_working(shell, module):
    run = shell(module("plug_on", "def add(parser):\n    return lambda args, app: print('mine') or 0\n"
                       "def join(host):\n    host.add_command('describe', 'mine', add)"))
    assert run("describe", "mine") == "mine\n" and run.json("describe")["schema"] == "loopmath.describe/1"


def test_a_command_that_takes_a_word_gets_no_commands(module):
    """`guide TOPIC` would read its topic as a command."""
    host = load_plugins([module("plug_word", "def add(parser):\n    return print\n"
                                "def join(host):\n    host.add_command('topic', 'mine', add)")])
    parser = argparse.ArgumentParser(prog="loopmath")
    group = parser.add_subparsers(dest="group").add_parser("topic")
    group.add_argument("word", nargs="?")
    found = attach(parser, build({**ALL_FAKE, "plugins": lambda: host}))
    assert "topic takes no commands" in found[0]["text"] and parser.parse_args(["topic", "x"]).word == "x"


# The loop, through the command line.


@pytest.mark.parametrize("which", ["none", "sample", "broken"])
def test_the_loop_runs_whatever_plugins_there_are(which, sample, module, tmp_path, monkeypatch, capsys):
    points = {"none": [], "sample": [sample], "broken": [module("broken_loop", BROKEN), sample]}[which]
    app, plain, attached = build({**ALL_FAKE, "plugins": lambda: load_plugins(points)}), entry.parser, []

    def whole():
        made = plain()
        attached.append(len(attach(made if not WIRED else plain(), app)))
        return made

    monkeypatch.setattr(entry, "parser", whole)
    result = kit.run(kit.load("planted_gain"), app, tmp_path)
    assert result.ok, result.problems
    assert len(attached) > 10 and set(attached) == {which == "broken"}


# `self plugins`.


def test_the_list(shell, sample, module):
    run = shell(module("broken_list", BROKEN), sample)
    shown = run.json("self", "plugins", "list")
    assert shown["schema"] == "loopmath.plugins/1"
    assert shown["plugins"] == [
        {"name": "broken-list", "package": None, "version": None, "used": False, "why": "RuntimeError: no good",
         "commands": [], "generators": [], "adapters": []},
        {"name": "sample", "package": None, "version": None, "used": True, "why": None, "commands": ["record count"],
         "generators": ["sample"], "adapters": ["sample"]}]
    assert [k["name"] for k in shown["known"]] == ["adapters", "harness", "ocp-old", "research"]
    assert [w["code"] for w in shown["warnings"]] == ["plugin_broken"]
    text = run("self", "plugins", "list")
    assert "not used    broken-list\n            RuntimeError: no good\n" in text
    assert "installed   sample\n            commands: record count\n" in text
    assert "later       harness: tune a harness (not published yet)" in text
    assert run("self", "plugins") == text


def test_the_list_with_no_plugin(shell):
    run = shell()
    assert run.json("self", "plugins", "list")["plugins"] == []
    assert run("self", "plugins", "list").startswith("installed   none\n")


def test_the_list_on_the_fake_host(tmp_path, capsys):
    """Until the real host is the default one, the command has nothing to show and says so."""
    assert cmd.main(["self", "plugins", "list", "--json"], build(ALL_FAKE, tmp_path)) == 0
    assert json.loads(capsys.readouterr().out)["plugins"] == []


@pytest.fixture
def published(monkeypatch):
    """Every plugin of ours, as if it were published."""
    from loopmath.plugin import KNOWN

    monkeypatch.setattr("loopmath.plugin.KNOWN", {name: k._replace(published=True) for name, k in KNOWN.items()})


@pytest.mark.parametrize("kind, starts", [("uv", "uv tool install loopmath --with loopmath-harness"),
                                          ("pipx", "pipx inject loopmath loopmath-harness"), ("pip", None)])
def test_add_prints_one_command(kind, starts, shell, monkeypatch, published):
    monkeypatch.setattr("loopmath.update.installer", lambda: kind)
    run = shell()
    text = run("self", "plugins", "add", "harness")
    assert text.count("\n") == 1 and text.strip().endswith("loopmath-harness")
    assert starts is None or text == starts + "\n"
    shown = run.json("self", "plugins", "add", "harness")
    assert shown == {"schema": "loopmath.plugins_add/1", "name": "harness", "package": "loopmath-harness",
                     "command": text.strip(), "installed": False}


def test_add_runs_nothing(shell, monkeypatch, published):
    for name in ("run", "Popen", "call", "check_call", "check_output"):
        monkeypatch.setattr(subprocess, name, lambda *a, **k: pytest.fail("a command was run"))
    monkeypatch.setattr("os.system", lambda *a: pytest.fail("a command was run"))
    shell()("self", "plugins", "add", "research")


def test_add_of_one_that_is_not_known(shell):
    run = shell()
    failed = run.json("self", "plugins", "add", "harnes", code=2)
    assert "did you mean 'harness'" in failed["error"] and "adapters, harness, ocp-old, research" in failed["hint"]
    run("self", "plugins", "add", code=2)


# The page.


def blocks(kind):
    return re.findall(rf"```{kind}\n(.*?)```", README.read_text(), re.S)


def test_the_page_shows_the_sample_as_it_is():
    code = (SAMPLE / "src" / "loopmath_sample" / "__init__.py").read_text()
    python = [b for b in blocks("python") if "EntryPoint" not in b]
    assert len(python) == 2 and all(b in code for b in python)
    (toml,) = blocks("toml")
    assert toml in (SAMPLE / "pyproject.toml").read_text()


def test_the_page_s_test_holds(sample, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (code,) = [b for b in blocks("python") if "EntryPoint" in b]
    exec(code, {})


def test_the_commands_of_the_page_parse():
    found = re.findall(r"^loopmath ((?:[a-z-]+ ?)+)", README.read_text(), re.M)
    assert len(found) == 2
    for line in found:
        entry.parser().parse_args(line.split())


def test_the_page_names_every_plugin_of_ours():
    from loopmath.plugin import KNOWN

    rows = re.findall(r"^\| `([a-z-]+)` \| `([a-z-]+)` \| (.*) \|$", README.read_text(), re.M)
    assert {name: (package, says) for name, package, says in rows} == {name: k[:2] for name, k in KNOWN.items()}
    if not any(k.published for k in KNOWN.values()):
        assert "None of them is published yet" in README.read_text()


def test_no_dash_as_punctuation():
    dashes = "".join(map(chr, (0x2013, 0x2014)))
    for path in (README, *SAMPLE.rglob("*.py")):
        assert not re.search(f" - |[{dashes}]", path.read_text()), path


# A host with nothing but the three calls of the contract.


class Bare:
    def add_command(self, group, name, add):
        pass

    add_generator = add_adapter = add_command


def test_a_host_that_lists_nothing_breaks_no_command(shell):
    run = shell(host=Bare)
    assert run.json("record", "check")["ok"] is True and run.err == ""
    assert run.json("self", "plugins", "list")["plugins"] == []


# What is installed, and what is published.


@pytest.mark.parametrize("package_name, entry, there", [
    ("study-tools", "research", False), ("loopmath-research", "research", True), ("Loopmath_Research", "other", True),
    ("loopmath.research", "research", True), ("loopmath-research-more", "research", False)])
def test_a_plugin_of_ours_is_known_by_its_package(package_name, entry, there, package, module, shell, published):
    made = module("plug_research", "def join(host):\n    pass")
    package(package_name, f"[{GROUP}]\n{entry} = {made.value}\n")
    run = shell(host=load_plugins)
    (known,) = [k for k in run.json("self", "plugins", "list")["known"] if k["name"] == "research"]
    assert known["installed"] is there and known["published"] is True
    assert run.json("self", "plugins", "add", "research")["installed"] is there


def test_what_is_not_published_is_not_advertised(shell):
    run = shell()
    for known in run.json("self", "plugins", "list")["known"]:
        assert known["published"] is False
        failed = run.json("self", "plugins", "add", known["name"], code=2)
        assert "not published yet" in failed["error"]
        run("self", "plugins", "add", known["name"], code=2)
        assert "install" not in run.err
    text = run("self", "plugins", "list")
    assert text.count("not published yet") == 4 and "self plugins add" not in text


def test_what_is_published_is_advertised(shell, published):
    run = shell()
    assert "can add     harness: tune a harness (loopmath self plugins add harness)" in run("self", "plugins", "list")
    assert run("self", "plugins", "add", "research").endswith(" loopmath-research\n")
