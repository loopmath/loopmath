"""The verbs of `loopmath harness`: as the plugin adds them to loopmath's command line, and as
`python -m loopmath_harness` reads them.

Experimental: tune a Claude Code harness on your own task. Editor sessions propose edits to the repo's CLAUDE.md,
skills and agents; a screening design of task runs measures each edit against your score; the kept edits are delivered
only when they beat the base. Every config field has a flag.

    loopmath harness init                    write loopmath-harness.toml
    loopmath harness plan                    sessions, cost point and range, time, preflight; no model call
    loopmath harness run --detach --yes      start a tune once its spend is agreed
    loopmath harness watch ID                follow it to the end
    loopmath harness show ID                 what was delivered, and why
    loopmath harness apply ID                write the delivered harness into the repo; commits nothing

Exit codes: 0 delivered, 1 error, 2 usage, 3 refused by budget or preflight, 4 not enough signal (the base is
delivered), 5 stopped, 6 paused (resume continues).

Only this module is loaded when loopmath loads the plugin; the tune is imported when a verb runs, and the config flags
of `init`, `plan` and `run` the first time one of those parses or prints its help.
"""

from __future__ import annotations

import argparse
import importlib
from typing import Any, Callable, Sequence

COMMANDS = "loopmath_harness.tune.commands"
VERBS = ("init", "plan", "run", "status", "watch", "stop", "resume", "show", "apply", "list", "config", "schema",
         "skill", "mod", "herdr")
HELP = {
    "init": "write loopmath-harness.toml with the defaults, one comment per field",
    "plan": "the dry run: stages, sessions, cost point and range, time, preflight",
    "run": "start a tune and print its id (spends model calls)",
    "status": "a snapshot: stage, sessions, spend against the caps, last events",
    "watch": "follow a tune's events until it ends",
    "stop": "ask a tune to stop: no new session starts",
    "resume": "continue a paused or interrupted tune (spends model calls)",
    "show": "the delivered harness and why; the effects table; spend by component",
    "apply": "write the delivered harness into the repo; commits nothing",
    "list": "tunes, newest first",
    "config": "read or edit loopmath-harness.toml in place, keeping comments",
    "schema": "the config's JSON Schema",
    "skill": "the agent skill doc for driving this CLI",
    "mod": "the Claude Code mod: install, uninstall, path, validate",
    "herdr": "the herdr plugin: link, unlink, path",
}
DESCRIPTION = {
    "plan": "The dry run, with no model call: the resolved stages and their order, session counts by component, the "
            "cost point and range, the worst-case time, the design's residual df, the signal and budget warnings, and "
            "the preflight checks.",
    "run": "Start a tune. It prints the plan and asks on a terminal; without one it refuses unless --yes. With "
           "--detach the engine runs as its own session and the command returns at once.",
    "status": "A snapshot of a tune, folded from its event stream.",
    "watch": "Follow a tune's events.jsonl until tune.end (or a pause with no engine). The exit code is the tune's. "
             "With --json, the raw events: one JSON object per event, one per line.",
    "stop": "Write the stop file. The engine finishes the running sessions, or with --now kills them by recorded pid, "
            "then ends stopped.",
    "resume": "Continue a tune from its state.json. A session with no end record runs again from a fresh worktree.",
    "show": "What a tune delivered and why, with the effects table.",
    "apply": "Write the delivered harness files into the repo's working tree (the hooks key only of "
             ".claude/settings.json). Refuses when those paths have uncommitted changes. Commits nothing.",
    "list": "The tunes in the store, newest first.",
    "config": "Read or edit the config file in place. Comments, unknown keys and the order stay; every value is "
              "checked against its field.",
    "schema": "The config's fields; with --json its JSON Schema, which the Claude Code mod draws its configure pane "
              "from.",
    "skill": "The skill doc for an agent that drives `loopmath harness`.",
    "mod": "The Claude Code mod (/harness). install and uninstall print each claude command and ask before running it.",
    "herdr": "The herdr plugin (watch, status and stop actions). link and unlink print the herdr command and ask before "
             "running it.",
}


def call(args: argparse.Namespace) -> int:
    """Run the verb the options name, as the tune's handlers expect them."""
    args.home = getattr(args, "home", None)
    args.json = bool(getattr(args, "json", False))
    return getattr(importlib.import_module(COMMANDS), args.harness_func)(args)


def run(args: argparse.Namespace, app: Any) -> int:
    """What loopmath runs for a verb. The tune keeps its own store under the root folder, and uses no station."""
    return call(args)


def adder(name: str) -> Callable[[argparse.ArgumentParser], Callable[..., int]]:
    """The function that adds the options of one verb, for `PluginHost.add_command`."""
    def add(parser: argparse.ArgumentParser) -> Callable[..., int]:
        parser.description = DESCRIPTION.get(name, HELP[name][0].upper() + HELP[name][1:] + ".")
        ADD[name](parser)
        return run

    add.__doc__ = HELP[name]
    add.__name__ = f"add_{name}"
    return add


def _common(parser: argparse.ArgumentParser) -> None:
    """`--json`, `--home` and `--log`, on a parser under a verb; loopmath puts them on the verb's own."""
    from loopmath.cmd.entry import common

    common(parser)


def _late_flags(parser: argparse.ArgumentParser) -> None:
    """Give the parser the config flags, one per field of the tune's field table, the first time it parses or prints
    its help. The table is the tune's, so it loads only for the verbs that read a config."""
    base = type(parser)

    class LateFlags(base):  # type: ignore[valid-type, misc]
        def _load(self) -> None:
            if self.__dict__.pop("_harness_late", False):
                importlib.import_module(COMMANDS).add_config_flags(self)

        def parse_known_args(self, args=None, namespace=None):
            self._load()
            return super().parse_known_args(args, namespace)

        def format_help(self):
            self._load()
            return super().format_help()

        def format_usage(self):
            self._load()
            return super().format_usage()

    parser.__class__ = LateFlags
    parser._harness_late = True  # type: ignore[attr-defined]


def _ident(q: argparse.ArgumentParser, nargs: str | None = "?",
           text: str = "the tune: its id, the end of its id, or its folder (default: the newest)") -> None:
    q.add_argument("id", nargs=nargs, default=None, metavar="ID", help=text)


def _init(q: argparse.ArgumentParser) -> None:
    _late_flags(q)
    q.description = "Write the config file: the defaults and any flags, one comment per field."
    q.add_argument("--out", default=None, metavar="PATH", help="where to write it (default ./loopmath-harness.toml)")
    q.add_argument("--force", action="store_true", help="overwrite an existing file")
    q.set_defaults(harness_func="init_verb")


def _plan(q: argparse.ArgumentParser) -> None:
    _late_flags(q)
    q.set_defaults(harness_func="plan_verb")


def _run(q: argparse.ArgumentParser) -> None:
    _late_flags(q)
    q.add_argument("--detach", action="store_true", help="return at once; the engine runs on in its own session")
    q.add_argument("--yes", action="store_true", help="the spend is agreed: do not ask")
    q.add_argument("--parts", default=None, help=argparse.SUPPRESS)
    q.set_defaults(harness_func="run_verb")


def _status(q: argparse.ArgumentParser) -> None:
    _ident(q)
    q.add_argument("--line", action="store_true", help="one line, as the Claude Code mod's band shows it")
    q.set_defaults(harness_func="status_verb")


def _watch(q: argparse.ArgumentParser) -> None:
    _ident(q)
    q.add_argument("--from", dest="from_seq", type=int, default=1, metavar="SEQ", help="start at this seq")
    q.add_argument("--pretty", action="store_true", help="readable lines (the default without --json)")
    q.add_argument("--poll", type=float, default=0.5, help=argparse.SUPPRESS)
    q.add_argument("--grace", type=float, default=10.0, help=argparse.SUPPRESS)
    q.set_defaults(harness_func="watch_verb")


def _stop(q: argparse.ArgumentParser) -> None:
    _ident(q)
    q.add_argument("--now", action="store_true", help="kill the running sessions by recorded pid")
    q.set_defaults(harness_func="stop_verb")


def _resume(q: argparse.ArgumentParser) -> None:
    _ident(q, nargs=None, text="the tune: its id, the end of its id, or its folder")
    q.add_argument("--detach", action="store_true", help="return at once; the engine runs on in its own session")
    q.add_argument("--parts", default=None, help=argparse.SUPPRESS)
    q.set_defaults(harness_func="resume_verb")


def _show(q: argparse.ArgumentParser) -> None:
    _ident(q)
    q.add_argument("--diff", action="store_true", help="the delivered harness against the base")
    q.add_argument("--effects", action="store_true", help="the effects table")
    q.add_argument("--ledger", action="store_true", help="spend by role and model, beside Claude Code's own figure")
    q.set_defaults(harness_func="show_verb")


def _apply(q: argparse.ArgumentParser) -> None:
    _ident(q)
    q.add_argument("--to", default=None, metavar="REPO", help="this working tree (default: the tune's repo)")
    q.add_argument("--work", action="store_true", help="also apply the delivered run's diff")
    q.add_argument("--dry-run", action="store_true", help="say what would be written, and write nothing")
    q.set_defaults(harness_func="apply_verb")


def _list(q: argparse.ArgumentParser) -> None:
    q.set_defaults(harness_func="list_verb")


def _config(q: argparse.ArgumentParser) -> None:
    cs = q.add_subparsers(dest="harness_config_command", required=True, metavar="{get,set,unset}")
    c = cs.add_parser("get", help="a value, or the whole config with --all",
                      description="A value (file, else default), or the whole effective config.")
    c.add_argument("key", nargs="?", default=None, metavar="KEY", help="a dotted key, such as budget.usd")
    c.add_argument("--all", action="store_true", help="the whole effective config, and its errors")
    c.add_argument("--config", default=None, metavar="PATH", help="the config file")
    _common(c)
    c.set_defaults(harness_func="config_get_verb")
    c = cs.add_parser("set", help="set one key", description="Set one key in the file, keeping comments.")
    c.add_argument("key", metavar="KEY", help="a dotted key: TABLE.KEY or editors.N.KEY")
    c.add_argument("value", metavar="VALUE", help="the value, read as TOML when it parses, else as text")
    c.add_argument("--config", default=None, metavar="PATH", help="the config file")
    _common(c)
    c.set_defaults(harness_func="config_set_verb")
    c = cs.add_parser("unset", help="remove one key (its default applies) or one editor block (editors.N)",
                      description="Remove one key from the file, or one editor block with editors.N.")
    c.add_argument("key", metavar="KEY", help="a dotted key, or editors.N")
    c.add_argument("--config", default=None, metavar="PATH", help="the config file")
    _common(c)
    c.set_defaults(harness_func="config_unset_verb")


def _schema(q: argparse.ArgumentParser) -> None:
    q.set_defaults(harness_func="schema_verb")


def _skill(q: argparse.ArgumentParser) -> None:
    q.add_argument("--format", default="md", choices=["md", "json"], help="markdown (default) or the same as data")
    q.set_defaults(harness_func="skill_verb")


def _mod(q: argparse.ArgumentParser) -> None:
    ms = q.add_subparsers(dest="harness_mod_command", required=True, metavar="{install,uninstall,path,validate}")
    for name, text in (("install", "copy the mod out of the package and add it to Claude Code"),
                       ("uninstall", "remove the mod from Claude Code")):
        m = ms.add_parser(name, help=text, description=text[0].upper() + text[1:] + ".")
        m.add_argument("--scope", default="user", choices=["user", "project"], help="Claude Code's scope "
                       "(default user)")
        m.add_argument("--print", dest="print_only", action="store_true", help="print the commands and run nothing")
        m.add_argument("--yes", action="store_true", help="run them without asking")
        _common(m)
        m.set_defaults(harness_func="mod_verb")
    m = ms.add_parser("path", help="the mod folder", description="The packaged mod folder, and the installed copy.")
    _common(m)
    m.set_defaults(harness_func="mod_verb")
    m = ms.add_parser("validate", help="claude plugin validate --strict on the mod, in a throwaway config folder",
                      description="Run `claude plugin validate --strict` on the packaged mod under a throwaway "
                                  "CLAUDE_CONFIG_DIR.")
    m.add_argument("--test", action="store_true", help="also run `claude plugin test` on it")
    _common(m)
    m.set_defaults(harness_func="mod_verb")


def _herdr(q: argparse.ArgumentParser) -> None:
    hs = q.add_subparsers(dest="harness_herdr_command", required=True, metavar="{link,unlink,path}")
    for name, text in (("link", "link the packaged plugin into herdr"), ("unlink", "unlink it")):
        m = hs.add_parser(name, help=text, description=text[0].upper() + text[1:] + ".")
        m.add_argument("--print", dest="print_only", action="store_true", help="print the command and run nothing")
        m.add_argument("--yes", action="store_true", help="run it without asking")
        _common(m)
        m.set_defaults(harness_func="herdr_verb")
    m = hs.add_parser("path", help="the plugin folder", description="The packaged herdr plugin folder.")
    _common(m)
    m.set_defaults(harness_func="herdr_verb")


ADD = {"init": _init, "plan": _plan, "run": _run, "status": _status, "watch": _watch, "stop": _stop,
       "resume": _resume, "show": _show, "apply": _apply, "list": _list, "config": _config, "schema": _schema,
       "skill": _skill, "mod": _mod, "herdr": _herdr}


def parser() -> argparse.ArgumentParser:
    """The parser of `python -m loopmath_harness`: every verb, and the two internal ones a tune starts in a process of
    its own, `_drive SPEC` (the detached engine) and `_session TUNE LABEL` (one session in a herdr pane)."""
    out = argparse.ArgumentParser(prog="python -m loopmath_harness", description=__doc__.split("\n\n")[1],
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    verbs = out.add_subparsers(dest="harness_command", required=True, metavar="{" + ",".join(VERBS) + "}")
    for name in VERBS:
        q = verbs.add_parser(name, help=HELP[name])
        _common(q)
        adder(name)(q)
    q = verbs.add_parser("_drive")
    q.add_argument("spec")
    q.set_defaults(harness_func="drive_verb", json=False)
    q = verbs.add_parser("_session")
    q.add_argument("tune")
    q.add_argument("label")
    q.add_argument("--pane", default="")
    q.add_argument("--parts", default=None)
    q.set_defaults(harness_func="session_verb", json=False)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """`python -m loopmath_harness VERB ...`."""
    return call(parser().parse_args(argv))
