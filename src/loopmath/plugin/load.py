"""Finding the installed plugins and loading them. Nothing here raises for a plugin that is broken."""

from __future__ import annotations

import sys
from contextlib import redirect_stdout
from importlib import metadata
from typing import Any, Iterable

from ..contracts import warnings
from .host import BROKEN, UNREADABLE, Host, Plugin

GROUP = "loopmath.plugins"  # the entry point group
FAULTS = (Exception, SystemExit)  # what a plugin may end with. An interrupt by the user is no fault of it


def why(exc: BaseException, most: int = 300) -> str:
    """What went wrong, on one line that can be printed anywhere."""
    try:
        said = " ".join(str(exc).split())
    except Exception:  # noqa: BLE001 - the text of somebody else's exception
        said = ""
    said = f"{type(exc).__name__}: {said}" if said else type(exc).__name__
    return said[:most].encode("utf-8", "backslashreplace").decode("utf-8")


def find() -> tuple[list[Any], list[dict[str, Any]]]:
    """The entry points of the installed plugins, and a warning for each package that says it has some and cannot be
    read. A package of somebody else that cannot be read is passed by."""
    points: list[Any] = []
    found: list[dict[str, Any]] = []
    try:
        for dist in metadata.distributions():
            try:
                text = dist.read_text("entry_points.txt") or ""
            except Exception:  # noqa: BLE001 - not known to be ours
                continue
            if GROUP not in text:
                continue
            try:
                points += [p for p in dist.entry_points if p.group == GROUP]
            except Exception as exc:  # noqa: BLE001
                found.append(warnings.make(UNREADABLE, where=f"package {_of(dist, 'name')}", why=why(exc)))
    except Exception as exc:  # noqa: BLE001
        found.append(warnings.make(UNREADABLE, where="the installed packages", why=why(exc)))
    return points, found


def load_plugins(points: Iterable[Any] | None = None) -> Host:
    """The host with what every installed plugin adds. A plugin that raises adds nothing, and the host's warnings name
    it. `points` are entry points to load in place of the installed ones."""
    host = Host()
    given, host.warnings = find() if points is None else (list(points), [])
    seen: dict[str, tuple[Plugin, str]] = {}
    for point in sorted(given, key=lambda p: p.name):  # the sort keeps the order of the path within a name
        dist = getattr(point, "dist", None)
        plugin = Plugin(point.name, _of(dist, "name"), _of(dist, "version"))
        first, value = seen.setdefault(plugin.name, (plugin, point.value))
        if first is not plugin:
            if (first.package, value) != (plugin.package, point.value):  # else one package that is on the path twice
                _refuse(host, plugin, f"package {first.package} has a plugin of that name too, and it is the one used")
            continue
        before = dict(host.added)
        try:
            with redirect_stdout(sys.stderr):  # what a command prints is read by programs
                join = point.load()
                if not callable(join):
                    raise TypeError(f"{point.value} is no function")
                join(host)
        except FAULTS as exc:
            host.added = before
            _refuse(host, plugin, why(exc))
            continue
        added = tuple(k for k in host.added if k not in before)
        host.plugins.append(Plugin(plugin.name, plugin.package, plugin.version, added))
    return host


def _refuse(host: Host, plugin: Plugin, reason: str) -> None:
    host.plugins.append(Plugin(plugin.name, plugin.package, plugin.version, why=reason))
    host.warnings.append(warnings.make(BROKEN, plugin=plugin.name, package=plugin.package, why=reason))


def _of(dist: Any, what: str) -> str | None:
    """A package's name or version, or None when it does not say."""
    try:
        said = getattr(dist, what, None)
    except Exception:  # noqa: BLE001 - its metadata is not there
        return None
    return said if isinstance(said, str) else None
