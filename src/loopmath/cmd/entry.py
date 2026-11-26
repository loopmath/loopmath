"""The parser of the command line, and how a command is run."""

from __future__ import annotations

import argparse
import importlib
import pkgutil
import sys
from typing import Any, Callable, Sequence

from .. import __version__
from ..cli_errors import JsonErrorParser, run_guarded, wants_json
from ..output import EXIT_NOT_IMPLEMENTED, EXIT_USER

GROUPS = {
    "experiment": "define an experiment, and look at one",
    "record": "write lines to the log, and check it",
    "score": "write scores, and look at them",
    "next": "what to do next, and act on it",
    "describe": "what the log says so far",
    "prior": "state what is known before the first run",
    "generate": "propose candidates",
    "route": "pick a configuration for live work",
    "guide": "how to use this, by what you want",
    "ui": "pages",
    "self": "the program itself",
}

Run = Callable[[argparse.Namespace, Any], int]


class Group:
    """One group of commands."""

    def __init__(self, name: str, parser: argparse.ArgumentParser) -> None:
        self.name, self.parser = name, parser
        self.names: list[str] = []
        self._subparsers: Any = None
        self._is_command = False
        common(parser)

    def command(self, name: str, run: Run, help: str, **more: Any) -> argparse.ArgumentParser:
        """Add a command to the group."""
        if self._subparsers is None:
            self._subparsers = self.parser.add_subparsers(dest="command", metavar="command")
        parser = self._subparsers.add_parser(name, help=help, description=help, **more)
        common(parser)
        parser.set_defaults(_run=run, _name=f"{self.name} {name}")
        self.names.append(name)
        return parser

    def default(self, run: Run) -> argparse.ArgumentParser:
        """Make the group a command itself."""
        if self._is_command:
            raise ValueError(f"{self.name} is a command already")
        self._is_command = True
        self.parser.set_defaults(_run=run, _name=self.name)
        return self.parser

    def finish(self) -> None:
        """Give a group that is no command itself something to say."""
        if not self._is_command:
            self.parser.set_defaults(_run=self._missing, _name=self.name)

    def _missing(self, args: argparse.Namespace, app: Any) -> int:
        if self.names:
            print(f"error: {self.name} needs a command: {', '.join(self.names)}", file=sys.stderr)
            return EXIT_USER
        print(f"error: {self.name} is not built yet", file=sys.stderr)
        return EXIT_NOT_IMPLEMENTED


def common(parser: argparse.ArgumentParser) -> None:
    """The options every command takes."""
    parser.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="print one JSON object")
    parser.add_argument("--home", metavar="DIR", default=argparse.SUPPRESS,
                        help="the root folder (default: $LOOPMATH_HOME, else ~/.loopmath)")
    parser.add_argument("--log", metavar="DIR", action="append", default=argparse.SUPPRESS,
                        help="a folder of the log; the first is written to, the others are only read "
                             "(default: log under the root folder)")


def parser() -> argparse.ArgumentParser:
    """The whole parser, with every group's commands."""
    out = JsonErrorParser(prog="loopmath", description="Find out which change to keep, from scored runs.")
    out.add_argument("--version", action="version", version=__version__)
    groups = out.add_subparsers(dest="group", metavar="group", required=True)
    for name, says in GROUPS.items():
        group = Group(name, groups.add_parser(name, help=says, description=says))
        package = importlib.import_module(f"{__package__}.{name}")
        for found in sorted(pkgutil.iter_modules(package.__path__), key=lambda m: m.name):
            importlib.import_module(f"{package.__name__}.{found.name}").add(group)
        group.finish()
    return out


def main(argv: Sequence[str] | None = None, app: Any = None) -> int:
    """Run one command. With no application given, the default one is built."""
    argv = list(sys.argv[1:] if argv is None else argv)
    JsonErrorParser.json_mode, JsonErrorParser.argv = wants_json(argv), argv
    from .self.plugins import attach

    made = parser()
    for warning in attach(made, app):  # the commands of plugins, after the core's own. A plugin never stops a command
        if sys.stderr is not None:  # else `print` takes standard output
            print(f"warning: {warning['text']}", file=sys.stderr)
    args = made.parse_args(argv)
    args.json = getattr(args, "json", False)

    def run(given: argparse.Namespace) -> int:
        return _guard(given, app)

    from ..ingest.base import use_home

    try:
        code = run_guarded(run, args, args._name) if args.json else run(args)
        if app is None:  # the command line's own daily look for a newer loopmath; who brings an application has none
            from ..update import after_command

            after_command(argv, then="loopmath self skill install")  # silent on any error; it changes no exit code
        return code
    finally:
        use_home(None)  # a process that runs more commands starts each with no root folder of the one before


# The commands that go on with a config file that cannot be used: those that say what is wrong with it or mend it,
# and the guide, which reads no config and is what an agent turns to when something is wrong.
MENDS = ("self config", "self doctor", "guide")


def _guard(args: argparse.Namespace, app: Any) -> int:
    from ..app import BadConfig
    from ..contracts.pipeline import Moved
    from ..ingest.base import use_home
    from ..output import EXIT_LOCKED
    from .common import Stop, open_app

    try:
        made = open_app(args, app, checked=not args._name.startswith(MENDS))
        use_home(made.home)  # the caches follow the root folder, as the store does
        return args._run(args, made)
    except Moved as moved:  # another call kept changing the store; nothing is wrong with the log
        stop = Stop(str(moved), EXIT_LOCKED, "try again")
    except Stop as given:
        stop = given
    except BadConfig as exc:  # met by a command that went on with a config file that cannot be used
        stop = Stop(str(exc))
    except BrokenPipeError:  # nobody reads what is printed
        raise
    except OSError as exc:  # a folder or a file that cannot be read or written, wherever a command met it
        where = f"{exc.filename}: " if exc.filename else ""
        stop = Stop(f"{where}{exc.strerror or exc}", hint="nothing is wrong with the command; mend the file or folder "
                    "and run it again. A line that is in the log already is left as it is")
    print(f"error: {stop}", file=sys.stderr)
    if stop.hint:
        print(f"hint: {stop.hint}", file=sys.stderr)
    return stop.code
