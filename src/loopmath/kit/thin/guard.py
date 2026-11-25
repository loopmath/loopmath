"""One watch for two rules: nothing is written outside the scratch folder, and nothing tries the network
(plans/02-thin-path.md section 6.3, check 10, and section 6.2, assertion 14).

It listens to Python's audit events, so it sees a write or a connection wherever in loopmath it is made. An
audit hook cannot be taken out again, so one hook is put in once and is silent while no watch is open.
"""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
_PATH_EVENTS = {"os.mkdir": (0,), "os.remove": (0,), "os.rmdir": (0,), "os.rename": (0, 1), "os.truncate": (0,),
                "os.symlink": (1,), "os.link": (1,), "shutil.rmtree": (0,)}
_NET_EVENTS = ("socket.connect", "socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr",
               "socket.sendto", "socket.bind")
_ALLOWED_PARTS = ("__pycache__",)  # the interpreter's own files
_ALLOWED_PATHS = (os.devnull,)

_installed = False
_open: list["Watch"] = []


class Watch:
    """What was seen while the watch was open: writes outside the folder, and tries at the network."""

    def __init__(self, scratch: Path) -> None:
        self.scratch = os.path.realpath(scratch)
        self.outside: list[str] = []
        self.network: list[str] = []

    def problems(self) -> list[str]:
        out = [f"wrote outside the scratch folder: {path}" for path in dict.fromkeys(self.outside)]
        return out + [f"tried the network: {what}" for what in dict.fromkeys(self.network)]

    def _path(self, path: object) -> None:
        if isinstance(path, bytes):
            path = os.fsdecode(path)
        if not isinstance(path, (str, os.PathLike)):
            return  # an open file number, not a path
        full = os.path.realpath(path)
        if full in _ALLOWED_PATHS or any(part in _ALLOWED_PARTS for part in Path(full).parts):
            return
        if full != self.scratch and not full.startswith(self.scratch + os.sep):
            self.outside.append(full)


def _hook(event: str, args: tuple) -> None:
    if not _open:
        return
    watch = _open[-1]
    if event == "open":
        path, mode, flags = (tuple(args) + (None, None, None))[:3]
        writes = any(c in mode for c in "wax+") if isinstance(mode, str) else bool((flags or 0) & _WRITE_FLAGS)
        if writes:
            watch._path(path)
    elif event in _PATH_EVENTS:
        for i in _PATH_EVENTS[event]:
            if i < len(args):
                watch._path(args[i])
    elif event in _NET_EVENTS:
        watch.network.append(f"{event} {args[1:] if event == 'socket.connect' else args}"[:200])


@contextmanager
def watch(scratch: Path) -> Iterator[Watch]:
    """Collect every write outside `scratch` and every try at the network while the block runs."""
    global _installed
    if not _installed:
        sys.addaudithook(_hook)
        _installed = True
    seen = Watch(Path(scratch))
    _open.append(seen)
    try:
        yield seen
    finally:
        _open.remove(seen)
