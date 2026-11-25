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


def main(argv, app=None):
    """`cmd.main` with the lines in place that it needs. They are the change that the lane asks for in its report: after
    `parser()`, put the plugins' commands in and print the warnings."""
    plain = entry.parser

    def whole():
        entry.parser = plain  # `main` asks first; a command gets the plain one
        made = plain()
        for warning in attach(made, app) if not WIRED else ():
            if sys.stderr is not None:  # else `print` takes standard output
                print(f"warning: {warning['text']}", file=sys.stderr)
        return made

    entry.parser = whole
    try:
        return cmd.main([str(a) for a in argv], app)
    except SystemExit as exc:
        return exc.code or 0
    finally:
        entry.parser = plain


class Shell:
    """Runs a command line in this process, and gives what it prints."""

    def __init__(self, app, capsys):
        self.app, self.capsys, self.err = app, capsys, ""

    def __call__(self, *argv, code=0):
        self.capsys.readouterr()
        got = main(argv, self.app)
        out, self.err = self.capsys.readouterr()
        assert got == code, (argv, got, out, self.err)
        return out

    def json(self, *argv, code=0):
        return json.loads(self(*argv, "--json", code=code))
