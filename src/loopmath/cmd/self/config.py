"""`self config`: read and change the settings in `config.toml` of the root folder."""

from __future__ import annotations

from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    from ..entry import common

    parser = group.command("config", show, "read and change the settings of the root folder")
    parts = parser.add_subparsers(dest="part", metavar="part")
    got = parts.add_parser("get", help="show one setting, or every one")
    got.add_argument("key", nargs="?", metavar="KEY")
    got.set_defaults(_run=get, _name="self config get")
    put = parts.add_parser("set", help="set a setting")
    put.add_argument("key", metavar="KEY")
    put.add_argument("value", metavar="VALUE", help="JSON, or text; a list may be given as a,b")
    put.set_defaults(_run=set_, _name="self config set")
    drop = parts.add_parser("unset", help="take a setting out of the file, so that it has its default")
    drop.add_argument("key", metavar="KEY")
    drop.set_defaults(_run=unset, _name="self config unset")
    for part in (got, put, drop):
        common(part)


def show(args: Any, app: Any) -> int:
    """Print every setting."""
    from ...selfcmd import settings
    from ..common import emit

    found = _held(settings.show, app)
    return emit(args, found, settings.text(found))


def get(args: Any, app: Any) -> int:
    """Print one setting, or every one."""
    import sys

    from ...selfcmd import settings
    from ..common import emit

    if args.key is None:
        return show(args, app)
    found = _held(settings.get, app, args.key)
    if found.get("warning"):
        print(f"warning: {found['warning']}", file=sys.stderr)
    return emit(args, found, settings.as_toml(found["value"]))


def set_(args: Any, app: Any) -> int:
    """Set a setting."""
    from ...selfcmd import settings
    from ..common import emit

    done = _held(settings.put, app, args.key, args.value)
    return emit(args, done, f"{args.key} = {settings.as_toml(done['value'])}" if done["set"] else
                f"{args.key} removed")


def unset(args: Any, app: Any) -> int:
    """Take a setting out of the file."""
    from ...selfcmd import settings
    from ..common import emit

    done = _held(settings.drop, app, args.key)
    shown = settings.as_toml(done["value"])
    return emit(args, done, f"{args.key} removed; it now reads {shown}" if done["removed"] else
                f"{args.key} is not in {done['path']}; nothing to remove (it reads {shown})")


def _held(does: Any, app: Any, *given: Any) -> dict[str, Any]:
    from ...output import EXIT_LOCKED, EXIT_NOT_FOUND, EXIT_USER
    from ...selfcmd import settings
    from ...store.config import ConfigError
    from ...store.lock import StoreLocked
    from ..common import Stop

    if app.home is None:
        raise Stop("name the root folder with --home")
    try:
        return does(app.home, *given)
    except settings.Unknown as exc:
        raise Stop(str(exc), EXIT_NOT_FOUND) from None
    except ConfigError as exc:
        raise Stop(str(exc), EXIT_USER) from None
    except StoreLocked as exc:
        raise Stop(str(exc), EXIT_LOCKED, "another process holds it; try again") from None
