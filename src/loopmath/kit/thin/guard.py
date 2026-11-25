"""One watch for two rules: nothing is written outside the scratch folder, and nothing tries the network
(plans/02-thin-path.md section 6.3, check 10, and section 6.2, assertion 14).

It listens to Python's audit events, so it sees a write or a connection wherever in loopmath it is made. An
audit hook cannot be taken out again, so one hook is put in once and is silent while no watch is open.

The hook sees this process only. So a process that loopmath starts is a problem by itself: what it writes and
where it connects cannot be seen from here. The one process the kit starts, the customer's runner, is let
through with `own_process`.
"""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
# For each event: where its paths are, and for each of them where the folder descriptor is that it may be
# relative to (`dir_fd`; -1 or None when there is none).
_PATH_EVENTS = {"os.mkdir": ((0, 2),), "os.remove": ((0, 1),), "os.rmdir": ((0, 1),), "os.rename": ((0, 2), (1, 3)),
                "os.truncate": ((0, None),), "os.symlink": ((1, 2),), "os.link": ((1, 3),),
                "shutil.rmtree": ((0, 1),)}
_NET_EVENTS = ("socket.connect", "socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr",
               "socket.sendto", "socket.bind")
_START_EVENTS = ("subprocess.Popen", "os.posix_spawn", "os.system", "os.exec", "os.spawn", "os.startfile",
                 "os.fork", "os.forkpty")
_ALLOWED_PARTS = ("__pycache__",)  # the interpreter's own files
_ALLOWED_PATHS = (os.devnull,)

_installed = False
_open: list["Watch"] = []
_own = 0  # how many blocks of `own_process` are open


class Watch:
    """What was seen while the watch was open: writes outside the folder, and tries at the network."""

    def __init__(self, scratch: Path) -> None:
        self.scratch = os.path.realpath(scratch)
        self.outside: list[str] = []
        self.network: list[str] = []
        self.started: list[str] = []

    def problems(self) -> list[str]:
        out = [f"wrote outside the scratch folder: {path}" for path in dict.fromkeys(self.outside)]
        out += [f"tried the network: {what}" for what in dict.fromkeys(self.network)]
        return out + [f"started a process, and the watch cannot see what that one writes or calls: {what}"
                      for what in dict.fromkeys(self.started)]

    def _path(self, path: object, folder: object = None) -> None:
        if isinstance(path, bytes):
            path = os.fsdecode(path)
        if not isinstance(path, (str, os.PathLike)):
            return  # an open file number, not a path
        if isinstance(folder, int) and folder >= 0 and not os.path.isabs(path):
            held = _folder_of(folder)  # the path is relative to an open folder, not to the working folder
            if held is None:
                return
            path = os.path.join(held, path)
        full = os.path.realpath(path)
        if full in _ALLOWED_PATHS or any(part in _ALLOWED_PARTS for part in Path(full).parts):
            return
        if full != self.scratch and not full.startswith(self.scratch + os.sep):
            self.outside.append(full)


def _folder_of(fd: int) -> str | None:
    """The path of an open folder, where the system can say it."""
    try:
        if sys.platform == "darwin":
            import fcntl

            return os.fsdecode(fcntl.fcntl(fd, fcntl.F_GETPATH, bytes(1024)).split(b"\0", 1)[0]) or None
        return os.readlink(f"/proc/self/fd/{fd}")
    except (OSError, ImportError, AttributeError, ValueError):
        return None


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
        for i, fd in _PATH_EVENTS[event]:
            if i < len(args):
                watch._path(args[i], args[fd] if fd is not None and fd < len(args) else None)
    elif event in _NET_EVENTS:
        watch.network.append(f"{event} {args[1:] if event == 'socket.connect' else args}"[:200])
    elif event in _START_EVENTS and not _own:
        first = args[0] if args else None
        watch.started.append(os.fsdecode(first) if isinstance(first, (str, bytes, os.PathLike)) else event)


@contextmanager
def own_process() -> Iterator[None]:
    """A process the kit itself starts in this block is no problem."""
    global _own
    _own += 1
    try:
        yield
    finally:
        _own -= 1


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
