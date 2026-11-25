"""Finding the installed plugins and loading them. Nothing here raises for a plugin that is broken."""

from __future__ import annotations

import os
import sys
import threading
from contextlib import ExitStack, contextmanager, redirect_stdout, suppress
from dataclasses import replace
from importlib import metadata
from typing import Any, Iterable, Iterator, NamedTuple

from .host import Host, Plugin
from .known import normal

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


LOCK = threading.RLock()  # a plugin is set up, and standard output redirected, by one thread at a time


@contextmanager
def quiet() -> Iterator[None]:
    """Sends what is printed in here to standard error, also what another program or a library in C prints. A command's
    standard output is read by programs. It goes nowhere when there is no standard error. The two callbacks of a plugin
    run in here, and nothing else does. On every exit the streams are as they were, also the ones that were closed."""
    with LOCK, ExitStack() as back:  # all of this is undone, last first, whatever one of them raises
        _flush()
        there = sys.stderr is not None and _is_open(2)
        to = _high(2) if there else _sink()
        own = open(to, "w", buffering=1, encoding="utf-8", errors="backslashreplace")
        back.callback(_drop, own.close)  # the plugin's own stream. Closing it closes nobody else's
        if _is_open(1):
            kept = _high(1)
            back.callback(os.close, kept)
            back.callback(os.dup2, kept, 1, os.get_inheritable(1))
        else:
            back.callback(_drop, os.close, 1)
        os.dup2(to, 1)
        back.callback(_flush)  # while it still goes there
        with redirect_stdout(own):
            yield


def _is_open(fd: int) -> bool:
    try:
        os.fstat(fd)
    except OSError:
        return False
    return True


def _high(fd: int) -> int:
    """A duplicate that is none of the three standard descriptors, whichever of them are closed."""
    low = []
    try:
        while (got := os.dup(fd)) < 3:
            low.append(got)
        return got
    finally:
        for x in low:
            os.close(x)


def _sink() -> int:
    fd = os.open(os.devnull, os.O_WRONLY)
    try:
        return _high(fd)
    finally:
        os.close(fd)


def _drop(call: Any, *args: Any) -> None:
    with suppress(Exception):
        call(*args)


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
    it. `points` are entry points to load in place of the installed ones. A plugin is set up once in a process, whoever
    asks for a host and in whatever order its entry points are found."""
    host = Host()
    with LOCK:
        given, host.warnings = find() if points is None else (list(points), [])
        seen: dict[str, tuple[Plugin, str]] = {}
        for point in sorted(given, key=lambda p: p.name):  # the sort keeps the order of the path within a name
            dist = getattr(point, "dist", None)
            plugin = Plugin(point.name, _of(dist, "name"), _of(dist, "version"))
            first, value = seen.setdefault(plugin.name, (plugin, point.value))
            if first is not plugin:
                if (first.package, value) != (plugin.package, point.value):  # else one package that is on the path twice
                    _refuse(host, plugin,
                            f"package {first.package} has a plugin of that name too, and it is the one used")
                continue
            joined = _join(point, plugin)
            reason, added = joined.why, ()
            if reason is None:
                try:
                    added = host.take(joined.host)
                except FAULTS as exc:
                    reason = why(exc)
            if reason is not None:
                _refuse(host, plugin, reason)
                continue
            host.plugins.append(replace(plugin, added=added, ready=joined.ready))
    return host


class _Joined(NamedTuple):
    """What a plugin did when it was set up: what it added, or why it is not used; and its commands that are set up."""

    host: Host
    why: str | None
    ready: dict[tuple[str, ...], Any]


_JOINED: dict[tuple[str, str, str], _Joined] = {}  # by the name, the value and the package of the entry point


def _join(point: Any, plugin: Plugin) -> _Joined:
    key = (point.name, point.value, normal(plugin.package))
    if key not in _JOINED:
        own, kept, reason = Host(), Host(), None  # no plugin is given what another one added
        try:
            with quiet():
                join = point.load()
                if not callable(join):
                    raise TypeError(f"{point.value} is no function")
                join(own)
            kept.take(own)  # what it holds on to is not what is kept
        except FAULTS as exc:
            reason = why(exc)
        _JOINED[key] = _Joined(kept, reason, {})
    return _JOINED[key]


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
