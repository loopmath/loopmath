"""Commands run in this process, on an application with the designer of parts and fakes of the rest."""

import json

import pytest

from loopmath import cmd
from loopmath.app import INTERFACES, build
from loopmath.experiment import PartsDesigner


class Shell:
    """Runs commands and reads what they print."""

    def __init__(self, capsys, folder, **use):
        self.app = build({**dict.fromkeys(INTERFACES, "fake"), "designer": PartsDesigner, **use}, home=folder / "home")
        self.capsys, self.folder, self.count = capsys, folder, 0

    def __call__(self, *argv, code=0):
        self.capsys.readouterr()
        try:
            got = cmd.main([str(a) for a in argv], self.app)
        except SystemExit as exc:
            got = exc.code
        out = self.capsys.readouterr()
        assert got == code, (argv, got, out.out, out.err)
        self.err = out.err
        return out.out

    def json(self, *argv, code=0):
        return json.loads(self(*argv, "--json", code=code))

    def file(self, value):
        """A file that holds a JSON value, or a text as it is."""
        self.count += 1
        path = self.folder / f"f{self.count}"
        path.write_text(value if isinstance(value, str) else json.dumps(value))
        return path

    def define(self, given, code=0):
        return self.json("experiment", "define", "--file", self.file(given), code=code)

    @property
    def in_the_log(self):
        """Every byte of the log: its lines and its attached files."""
        return dict(self.app.log.files), dict(self.app.log.docs)


@pytest.fixture
def shell(tmp_path, capsys):
    return Shell(capsys, tmp_path)


@pytest.fixture
def make_shell(tmp_path, capsys):
    return lambda **use: Shell(capsys, tmp_path, **use)
