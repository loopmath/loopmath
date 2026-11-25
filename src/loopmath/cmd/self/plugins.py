"""`self plugins`: which plugins are installed, and the command that installs one. `attach` puts the commands that plugins
add into the parser."""

from __future__ import annotations

import argparse
from typing import Any, Mapping


def add(group: Any) -> None:
    """Add the commands."""
    from ..entry import common

    parser = group.command("plugins", run_list, "which plugins are installed, and how to install one")
    kinds = parser.add_subparsers(dest="what", metavar="what")
    for name, run, says in (("list", run_list, "which plugins are installed, and which there are"),
                            ("add", run_add, "print the command that installs a plugin; nothing is installed here")):
        made = kinds.add_parser(name, help=says, description=says)
        common(made)
        made.set_defaults(_run=run, _name=f"self plugins {name}")
        if name == "add":
            made.add_argument("plugin", metavar="NAME", help="the plugin, as `self plugins list` names it")


def run_list(args: Any, app: Any) -> int:
    """Say which plugins are installed, what each adds, and which can be installed."""
    from ...plugin import KNOWN
    from ...plugin.known import normal
    from ..common import emit

    host, warnings = _attached(args, app)
    unfit = {w["command"] for w in warnings if "command" in w}
    plugins = [_shown(p, unfit) for p in getattr(host, "plugins", ())]
    there = {normal(p["package"]) for p in plugins}
    known = [{"name": name, "package": package, "says": says, "published": published, "installed": package in there}
             for name, (package, says, published) in sorted(KNOWN.items())]
    shown = {"schema": "loopmath.plugins/1", "plugins": plugins, "known": known, "warnings": warnings}
    return emit(args, shown, _text(shown))


def run_add(args: Any, app: Any) -> int:
    """Print the one command that installs a plugin."""
    from ...contracts.values import near
    from ...output import EXIT_NOT_FOUND
    from ...plugin import KNOWN, install_command
    from ...plugin.known import normal
    from ...update import installer
    from ..common import Stop, emit

    if args.plugin not in KNOWN:
        raise Stop(f"there is no plugin {args.plugin!r}{near(args.plugin, KNOWN)}", EXIT_NOT_FOUND,
                   f"they are {', '.join(sorted(KNOWN))}; a plugin of somebody else is installed as its own page says")
    package, _, published = KNOWN[args.plugin]
    if not published:
        raise Stop(f"{package}, the package of plugin {args.plugin!r}, is not published yet", EXIT_NOT_FOUND,
                   "`loopmath self plugins list` says which are")
    held = getattr(_attached(args, app)[0], "plugins", ())
    beside = [p.package for p in held if p.package]
    command = install_command(package, installer(), beside)
    shown = {"schema": "loopmath.plugins_add/1", "name": args.plugin, "package": package, "command": command,
             "installed": any(normal(p.package) == package for p in held)}
    return emit(args, shown, command)


def attach(parser: argparse.ArgumentParser, app: Any = None) -> list[dict[str, Any]]:
    """Put the commands that plugins add into the whole parser, after the core's own. A group that is not there is made.
    No command of the core is replaced, and one that cannot be made says so when it is run. With no application the
    installed plugins are loaded, and no station beside them; the contracts are loaded when there is something to warn
    of. Gives the warnings, and never raises for a plugin."""
    from ...plugin import load_plugins
    from ...plugin.load import FAULTS, why

    host = app.plugins if app is not None else load_plugins()
    found = [dict(w) for w in getattr(host, "warnings", ())]
    added = getattr(host, "added", {})  # the contract asks for no more than the three calls
    for key in sorted(k for k in added if k[0] == "command"):
        plugin = next((p for p in getattr(host, "plugins", ()) if key in p.added), None)
        owner, ready = (plugin.name, plugin.ready) if plugin else ("?", {})
        try:
            reason = _put(parser, key, added[key], owner, ready)
        except FAULTS as exc:
            reason = why(exc)
        if reason:
            from ...plugin import said

            found.append(said.make(said.COMMAND, command=" ".join(key[1:]), plugin=owner, why=reason))
    parser.set_defaults(_plugins=(host, found))  # for `self plugins`, so that nothing is set up again
    return found


def _attached(args: Any, app: Any) -> Any:
    """The host and the warnings of the attachment of this process. There is one, made here when `main` made none."""
    held = getattr(args, "_plugins", None)
    if held is None:
        from ..entry import parser

        made = parser()
        attach(made, app)
        held = made.get_default("_plugins")
    return held


def _put(parser: argparse.ArgumentParser, key: tuple[str, ...], add: Any, owner: str, ready: dict) -> str | None:
    """Put one command into the parser. Gives why it does not work, or None. A plugin sets a command up once in a
    process; the parsers of other calls get the one that is `ready`."""
    from ...plugin.load import LOCK
    from ..entry import common

    _, group, name = key
    groups = _children(parser)
    if group not in groups.choices:
        made = groups.add_parser(group, help=_plain(f"commands of plugin {owner}"))
        common(made)
        made.set_defaults(_run=_needs, _name=group)
    inner = groups.choices[group]
    commands = _children(inner)
    if commands is None:
        if any(not a.option_strings for a in inner._actions):  # its first word would be read as a command from then on
            return f"{group} takes no commands"
        commands = inner.add_subparsers(dest="command", metavar="command")
    if name in commands.choices:
        return "loopmath has a command of that name"
    says = _first_line(add) or f"a command of plugin {owner}"
    child = commands.add_parser(name, help=_plain(says), description=_plain(says))
    with LOCK:
        if key not in ready:
            ready[key] = child, _set_up(child, f"{group} {name}", add)
    commands.choices[name], reason = ready[key]
    return reason


def _set_up(child: argparse.ArgumentParser, called: str, add: Any) -> str | None:
    """Let a plugin add the options of a command. Gives why it does not work, or None."""
    from ...plugin.load import FAULTS, quiet, why
    from ..entry import common

    common(child)
    child.set_defaults(_run=_broken, _name=called)
    try:
        with quiet():
            run = add(child)
        if not callable(run):
            raise TypeError("it gives no function to run")
    except FAULTS as exc:
        reason = why(exc)
        child.set_defaults(_run=_broken, _name=called, _why=reason)
        return reason
    child.set_defaults(_run=run, _name=called)  # after `add`, which may set defaults of its own
    return None


def _children(parser: argparse.ArgumentParser) -> Any:
    """The commands of a parser, or None."""
    return next((a for a in parser._actions if isinstance(a, argparse._SubParsersAction)), None)


def _first_line(add: Any) -> str:
    doc = getattr(add, "__doc__", None)
    return next((x for x in doc.strip().splitlines()), "") if isinstance(doc, str) else ""


def _plain(text: str) -> str:
    """A text of somebody else as help that can be printed. `argparse` fills in what stands after a percent sign, and
    raises for what it cannot, in the help of the whole group."""
    return text.replace("%", "%%").encode("utf-8", "backslashreplace").decode("utf-8")


def _needs(args: Any, app: Any) -> int:
    from ..common import Stop

    raise Stop(f"{args._name} needs a command; `loopmath {args._name} --help` lists them")


def _broken(args: Any, app: Any) -> int:
    from ..common import Stop

    raise Stop(f"{args._name} does not work: {args._why}", hint="update its plugin, or uninstall it; "
               "`loopmath self plugins list` names the plugin")


def _shown(plugin: Any, unfit: set[str]) -> dict[str, Any]:
    """What is said of one plugin that is installed. A command that does not work is not listed."""
    def named(kind: str) -> list[str]:
        return [" ".join(key[1:]) for key in sorted(plugin.added) if key[0] == kind]

    return {"name": plugin.name, "package": plugin.package, "version": plugin.version, "used": plugin.why is None,
            "why": plugin.why, "commands": [c for c in named("command") if c not in unfit],
            "generators": named("generator"), "adapters": named("adapter")}


def _text(shown: Mapping[str, Any]) -> str:
    out = []
    for p in shown["plugins"]:
        of = " ".join(x for x in (p["package"], p["version"]) if x)
        out.append(f"{'installed' if p['used'] else 'not used':<12}{p['name']}" + (f" ({of})" if of else ""))
        out += [f"{'':<12}{kind}: {', '.join(p[kind])}" for kind in ("commands", "generators", "adapters") if p[kind]]
        out += [f"{'':<12}{p['why']}"] if p["why"] else []
    out = out or ["installed   none"]
    for w in shown["warnings"]:
        out += [] if w["code"] == "plugin_broken" else [f"warning     {w['text']}", f"{'':<12}{w['hint']}"]
    out += [f"can add     {k['name']}: {k['says']} (loopmath self plugins add {k['name']})" if k["published"] else
            f"later       {k['name']}: {k['says']} (not published yet)" for k in shown["known"] if not k["installed"]]
    return "\n".join(out)
