"""Runs commands on one root folder, for the tests of `self`."""

import json

from loopmath import cmd
from loopmath.app import build
from loopmath.contracts import pipeline


class Shell:
    """`shell(...)` gives what a command printed, `shell.json(...)` the object it printed."""

    def __init__(self, home, capsys, **use):
        self.home, self.capsys = home, capsys
        self.app = build(use, home=home)

    def __call__(self, *argv, code=0):
        self.capsys.readouterr()
        got = cmd.main([str(a) for a in argv], app=self.app)
        self.said = self.capsys.readouterr()
        assert got == code, (argv, got, self.said)
        return self.said.out

    @property
    def store(self):
        """The store, as the log now is."""
        pipeline.refresh(self.app)
        return self.app.store

    def json(self, *argv, code=0):
        return json.loads(self(*argv, "--json", code=code))
