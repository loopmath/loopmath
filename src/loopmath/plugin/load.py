"""Finding the installed plugins and loading them. Nothing here raises for a plugin that is broken."""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager, redirect_stdout, suppress
from importlib import metadata
from typing import Any, Iterable, Iterator

from .host import Host, Plugin

GROUP = "loopmath.plugins"  # the entry point group
FAULTS = (Exception, SystemExit)  # what a plugin may end with. An interrupt by the user is no fault of it


def why(exc: BaseException, most: int = 300) -> str:
    """What went wrong, on one line that can be printed anywhere."""
    try:
        text = " ".join(str(exc).split())
    except Exception:  # noqa: BLE001 - the text of somebody else's exception
        text = ""
    text = f"{type(exc).__name__}: {text}" if text else type(exc).__name__
    return text[:most].encode("utf-8", "backslashreplace").decode("utf-8")


@contextmanager
def quiet() -> Iterator[None]:
    """Sends what is printed in here to standard error, also what another program or a library in C prints. A command's
    standard output is read by programs. The two callbacks of a plugin run in here, and nothing else does."""
    _flush()
    try:
        kept = os.dup(1)
        os.dup2(2, 1)
    except OSError:  # one of the two is closed
        kept = None
    try:
        with redirect_stdout(sys.stderr):
            yield
    finally:
        _flush()  # while it still goes to standard error
        if kept is not None:
            os.dup2(kept, 1)
            os.close(kept)


def _flush() -> None:
    for stream in (sys.stdout, sys.__stdout__):
        with suppress(Exception):
            stream.flush()
    with suppress(Exception):
        import ctypes

        ctypes.CDLL(None).fflush(None)  # what a library in C holds back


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
                found.append(_unreadable(f"package {_of(dist, 'name')}", exc))
    except Exception as exc:  # noqa: BLE001
        found.append(_unreadable("the installed packages", exc))
    return points, found


def load_plugins(points: Iterable[Any] | None = None) -> Host:
    """The host with what every installed plugin adds. A plugin that raises adds nothing, and the host's warnings name
    it. An installed plugin is called once in a process, whoever asks for a host. `points` are entry points to load in
    place of the installed ones."""
    if points is not None:
        return _load(points)
    given, found = find()
    key = tuple((p.name, p.value, _of(p.dist, "name"), _of(p.dist, "version")) for p in given)
    if key not in _LOADED:
        _LOADED[key] = _load(given)
    held, host = _LOADED[key], Host()
    host.added, host.plugins, host.warnings = dict(held.added), list(held.plugins), [*found, *held.warnings]
    return host


_LOADED: dict[tuple[Any, ...], Host] = {}  # by what was found


def _load(points: Iterable[Any]) -> Host:
    host = Host()
    seen: dict[str, tuple[Plugin, str]] = {}
    for point in sorted(points, key=lambda p: p.name):  # the sort keeps the order of the path within a name
        dist = getattr(point, "dist", None)
        plugin = Plugin(point.name, _of(dist, "name"), _of(dist, "version"))
        first, value = seen.setdefault(plugin.name, (plugin, point.value))
        if first is not plugin:
            if (first.package, value) != (plugin.package, point.value):  # else one package that is on the path twice
                _refuse(host, plugin, f"package {first.package} has a plugin of that name too, and it is the one used")
            continue
        own = Host()  # no plugin is given what another one added
        try:
            with quiet():
                join = point.load()
                if not callable(join):
                    raise TypeError(f"{point.value} is no function")
                join(own)
            added = host.take(own)
        except FAULTS as exc:
            _refuse(host, plugin, why(exc))
            continue
        host.plugins.append(Plugin(plugin.name, plugin.package, plugin.version, added))
    return host


def _refuse(host: Host, plugin: Plugin, reason: str) -> None:
    from . import said

    host.plugins.append(Plugin(plugin.name, plugin.package, plugin.version, why=reason))
    host.warnings.append(said.make(said.BROKEN, plugin=plugin.name, package=plugin.package, why=reason))


def _unreadable(where: str, exc: BaseException) -> dict[str, Any]:
    from . import said

    return said.make(said.UNREADABLE, where=where, why=why(exc))


def _of(dist: Any, what: str) -> str | None:
    """A package's name or version, or None when it does not say."""
    try:
        held = getattr(dist, what, None)
    except Exception:  # noqa: BLE001 - its metadata is not there
        return None
    return held if isinstance(held, str) else None
