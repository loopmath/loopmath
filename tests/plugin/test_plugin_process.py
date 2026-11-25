"""What a plugin may do to the process it is loaded in. The commands run in a process of their own, with the default
application and plugins that are installed."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from plugin_helpers import SAMPLE

import loopmath
from loopmath.plugin import GROUP

HERE, SRC = Path(__file__).parent, Path(loopmath.__file__).parents[1]
DRIVER = """
import sys
from loopmath import app
from loopmath.plugin import load_plugins
app.REAL.update(plugins=load_plugins)
from plugin_helpers import main
sys.exit(main(sys.argv[1:]))
"""
NOISE = """
import ctypes, os, subprocess, sys
def noise(where):
    print('python', where)
    sys.__stdout__.write(f'kept back {where}\\n')
    os.write(1, f'descriptor {where}\\n'.encode())
    subprocess.run([sys.executable, '-c', f'print("child {where}")'])
    ctypes.CDLL(None).printf(f'library {where}\\n'.encode())
noise('at import')
def join(host):
    host.add_command('record', 'mine', add)
    noise('in join')
    JOIN
def add(parser):
    noise('in add')
    ADD
    return lambda args, app: print('mine') or 0
"""


@pytest.fixture
def run(tmp_path, package):
    """Runs a command in a process of its own, where a module is the plugin of an installed package."""
    def put(text, *argv, name="plug_run", path=(), closed=(), driver=DRIVER):
        (tmp_path / "modules").mkdir(exist_ok=True)
        (tmp_path / "modules" / f"{name}.py").write_text(text)
        if not (tmp_path / "site").exists():
            package("loopmath-test-run", f"[{GROUP}]\n{name.replace('_', '-')} = {name}:join\n")
        paths = [SRC, HERE, tmp_path / "modules", tmp_path / "site", *path]
        close = " ".join(f"{fd}>&-" for fd in closed)
        return subprocess.run(
            ["/bin/sh", "-c", f'exec "$@" {close}', "sh", sys.executable, "-c", driver, *argv], capture_output=True, text=True, timeout=120,
            env={**os.environ, "PYTHONPATH": os.pathsep.join(map(str, paths)), "LOOPMATH_HOME": str(tmp_path / "home"),
                 "SEEN": str(tmp_path / "seen")})

    return put


@pytest.mark.parametrize("join, add", [("pass", "pass"), ("raise RuntimeError('no good')", "pass"), ("sys.exit(7)", "pass"),
                                       ("pass", "raise RuntimeError('no good')"), ("pass", "parser.error('no good')")])
def test_what_a_plugin_prints_is_not_in_the_output_of_a_command(join, add, run):
    got = run(NOISE.replace("JOIN", join).replace("ADD", add), "record", "check", "--json")
    assert got.returncode == 0 and json.loads(got.stdout)["ok"] is True, got
    for who in ("python", "kept back", "descriptor", "child", "library"):
        assert f"{who} at import" in got.stderr and f"{who} in join" in got.stderr
        assert (f"{who} in add" in got.stderr) == (join == "pass")


def test_a_command_of_a_plugin_prints_to_standard_output(run):
    got = run(NOISE.replace("JOIN", "pass").replace("ADD", "pass"), "record", "mine")
    assert (got.returncode, got.stdout) == (0, "mine\n"), got


ONCE = """
import os
def said(what):
    with open(os.environ['SEEN'], 'a') as out:
        out.write(what + '\\n')
    with open(os.environ['SEEN']) as seen:
        if seen.read().count(what) > 1:
            raise RuntimeError('already configured')
def join(host):
    said('join')
    host.add_command('record', 'mine', add)
def add(parser):
    said('add')
    return lambda args, app: print(app.plugins.warnings, sorted(app.plugins.added)) or 0
"""


@pytest.mark.parametrize("argv", [["self", "plugins", "list"], ["self", "plugins"], ["record", "mine"], ["record", "check"]])
def test_a_plugin_is_set_up_once_in_a_process(argv, run, tmp_path):
    got = run(ONCE, *argv)
    assert got.returncode == 0 and "already configured" not in got.stdout + got.stderr, got
    assert (tmp_path / "seen").read_text() == "join\nadd\n"
    if argv[0] == "self":
        assert "commands: record mine" in got.stdout
    if argv[-1] == "mine":  # the host of the application is the one that was loaded
        assert got.stdout == "[] [('command', 'record', 'mine')]\n"


def test_the_list_of_a_process_names_the_sample(run):
    text = "from loopmath_sample import join"
    got = run(text, "self", "plugins", "list", "--json", path=[SAMPLE / "src"])
    (plugin,) = [p for p in json.loads(got.stdout)["plugins"] if p["package"] == "loopmath-test-run"]
    assert plugin["commands"] == ["record count"] and plugin["used"] is True


@pytest.mark.parametrize("fine", ["", "raise RuntimeError('no good')", "host.add_command('Bad Name', 'x', add)"])
def test_with_standard_error_closed_a_command_prints_json_alone(fine, run):
    text = NOISE.replace("JOIN", fine or "pass").replace("ADD", "pass").replace("noise('at import')", "noise('at import')")
    got = run(text, "record", "check", "--json", closed=(2,))
    assert got.returncode == 0 and json.loads(got.stdout)["ok"] is True, got


@pytest.mark.parametrize("app", ["kept", "None"])
def test_two_lists_in_one_process_show_the_same(app, run, tmp_path):
    """Both lists are of one application that is kept, or of the default one that is made each time, each with a host of
    its own."""
    driver = DRIVER.replace("sys.exit(main(sys.argv[1:]))", f"""
from loopmath.app import build
kept = build({{**ALL_FAKE, 'plugins': load_plugins}})
for _ in range(2):
    main(['self', 'plugins', 'list', '--json'], {app})
main(['record', 'mine'], {app})
""").replace("from plugin_helpers import main", "from plugin_helpers import ALL_FAKE, main")
    got = run(ONCE, driver=driver)
    *shown, ran = got.stdout.rsplit("\n}\n", 2)
    assert (tmp_path / "seen").read_text() == "join\nadd\n", got
    first, second = (json.loads(x + "\n}") for x in shown)
    assert first == second and first["warnings"] == []
    assert [p["commands"] for p in first["plugins"] if p["package"] == "loopmath-test-run"] == [["record mine"]]
    assert ran == "[] [('command', 'record', 'mine')]\n"
