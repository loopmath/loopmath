"""What the tests of plugins share."""

import io
import json
import sys
from contextlib import redirect_stdout, suppress
from importlib.metadata import EntryPoint
from pathlib import Path

from loopmath import cmd
from loopmath.app import INTERFACES, build
from loopmath.cmd import entry
from loopmath.cmd.self.plugins import attach
from loopmath.plugin import GROUP, load_plugins

SAMPLE = Path(__file__).parents[2] / "plugins" / "sample"
ALL_FAKE = {name: "fake" for name in INTERFACES}


def point(value, name="sample"):
    """An entry point, as a package that is installed has one."""
    return EntryPoint(name, value, GROUP)


def wired():
    """Whether `cmd.main` puts the commands of plugins in by itself. It does when the integrator has added the lines."""
    host, out = load_plugins([]), io.StringIO()
    host.add_command("planted", "x", lambda parser: print)
    with redirect_stdout(out), suppress(SystemExit):
        cmd.main(["--help"], build({**ALL_FAKE, "plugins": lambda: host}))
    return "planted" in out.getvalue()


WIRED = wired()


class Shell:
    """Runs a command line in this process, with the lines in place that `cmd.entry.main` needs. They are the change that
    the lane asks for in its report: after `parser()`, put the plugins' commands in and print the warnings."""

    def __init__(self, app, monkeypatch, capsys):
        self.app, self.monkeypatch, self.capsys, self.err = app, monkeypatch, capsys, ""

    def __call__(self, *argv, code=0):
        plain = entry.parser

        def whole():
            self.monkeypatch.setattr(entry, "parser", plain)  # `main` asks first; a command gets the plain one
            made = plain()
            for warning in attach(made, self.app) if not WIRED else ():
                print(f"warning: {warning['text']}", file=sys.stderr)
            return made

        self.capsys.readouterr()
        self.monkeypatch.setattr(entry, "parser", whole)
        try:
            got = cmd.main([str(a) for a in argv], self.app)
        except SystemExit as exc:
            got = exc.code or 0
        finally:
            self.monkeypatch.setattr(entry, "parser", plain)
        out, self.err = self.capsys.readouterr()
        assert got == code, (argv, got, out, self.err)
        return out

    def json(self, *argv, code=0):
        return json.loads(self(*argv, "--json", code=code))
