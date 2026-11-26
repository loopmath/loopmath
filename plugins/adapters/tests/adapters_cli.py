"""loopmath's command line with the adapters plugin on it, as when the plugin is installed.

`main(["adapters", "adapt", ...])` runs a command of the plugin. The tests that moved here were written against
loopmath's old command line, where the plugin's commands stood at the top, so `main` takes those words too:
`analyze`, `graph`, `adapt` and `onboard` run the plugin's command of that name. `ocp-old migrate` runs the ocp-old
plugin's command, which the chains from an adapter to the store need (adapt, migrate, import), with that plugin loaded
from beside this one. Any other command is loopmath's own, and runs on its old command line as the tests ran it (the
store's `run import`, `fit`, `recommend`)."""

import os
from importlib.metadata import EntryPoint
from pathlib import Path

import loopmath

PLUGIN = Path(__file__).resolve().parents[1]
REPO = PLUGIN.parents[1]
CORE = str(Path(loopmath.__file__).resolve().parents[1])  # the folder that holds loopmath, for a process of its own
POINTS = [EntryPoint("adapters", "loopmath_adapters:join", "loopmath.plugins")]
OCP_OLD = EntryPoint("ocp-old", "loopmath_ocp_old:join", "loopmath.plugins")
MOVED = ("analyze", "graph", "adapt", "onboard")


def app(points=POINTS):
    """An application that loads the plugin, and nothing else beside loopmath's own."""
    from loopmath.app import build
    from loopmath.plugin import load_plugins

    return build({"plugins": lambda: load_plugins(points)})


def main(argv):
    """Run one command: the plugin's, on loopmath's command line with the plugin in it, or loopmath's own."""
    argv = [str(a) for a in argv]
    if argv and argv[0] in MOVED:
        argv = ["adapters", *argv]
    if argv and argv[0] == "adapters":
        from loopmath import cmd

        return cmd.main(argv, app())
    if argv and argv[0] == "ocp-old":
        import sys

        from loopmath import cmd

        if str(REPO / "plugins" / "ocp-old" / "src") not in sys.path:
            sys.path.append(str(REPO / "plugins" / "ocp-old" / "src"))
        return cmd.main(argv, app([*POINTS, OCP_OLD]))
    from loopmath.cli import main as old

    return old(argv)


def parser():
    """loopmath's whole parser, with the plugin's commands in it."""
    from loopmath.cmd.entry import parser as whole
    from loopmath.cmd.self.plugins import attach

    made = whole()
    assert attach(made, app()) == []
    return made


def env() -> dict[str, str]:
    """The environment for a Python process of its own that imports the plugin: the plugin, the research plugin it
    needs and loopmath first on its path."""
    return {**os.environ, "PYTHONPATH": os.pathsep.join(part for part in (path(), os.environ.get("PYTHONPATH", "")) if part)}


def path() -> str:
    """PYTHONPATH for a Python process of its own that imports the plugin, for an environment built from scratch."""
    return os.pathsep.join([str(PLUGIN / "src"), str(REPO / "plugins" / "research" / "src"), CORE])


# `python -c LAUNCH WORDS...` runs `loopmath adapters WORDS...` with the plugin loaded from its entry point, as the
# command runs once the plugin is installed. The process needs the plugin on its path (`path()`, `env()`).
LAUNCH = """\
import sys
from importlib.metadata import EntryPoint
from loopmath import cmd
from loopmath.app import build
from loopmath.plugin import load_plugins
points = [EntryPoint("adapters", "loopmath_adapters:join", "loopmath.plugins")]
sys.exit(cmd.main(["adapters", *sys.argv[1:]], build({"plugins": lambda: load_plugins(points)})))
"""
