"""loopmath's command line with the research plugin on it, as when the plugin is installed: `main(["research", ...])`."""

from importlib.metadata import EntryPoint
from pathlib import Path

import loopmath

PLUGIN = Path(__file__).resolve().parents[1]
REPO = PLUGIN.parents[1]
CORE = str(Path(loopmath.__file__).resolve().parents[1])  # the folder that holds loopmath, for a process of its own
POINTS = [EntryPoint("research", "loopmath_research:join", "loopmath.plugins")]


def app():
    """An application that loads the plugin, and nothing else beside loopmath's own."""
    from loopmath.app import build
    from loopmath.plugin import load_plugins

    return build({"plugins": lambda: load_plugins(POINTS)})


def main(argv):
    """Run one command of loopmath, with the plugin's commands in its command line."""
    from loopmath import cmd

    return cmd.main(list(argv), app())


def parser():
    """loopmath's whole parser, with the plugin's commands in it."""
    from loopmath.cmd.entry import parser as whole
    from loopmath.cmd.self.plugins import attach

    made = whole()
    assert attach(made, app()) == []
    return made
