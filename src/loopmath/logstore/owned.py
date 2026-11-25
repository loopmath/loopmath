"""How the store writes and deletes: its own plain files, in folders that are folders and not links.

Each check is made by path, right before the write or the delete. What is in doubt stays where it is.
"""

from __future__ import annotations

import contextlib
import errno
import os
import stat
from pathlib import Path
from typing import Callable

from ..store.lock import atomic_write_bytes


def _is(path: Path, kind: Callable[[int], bool]) -> bool:
    try:
        return kind(os.lstat(path).st_mode)
    except OSError:
        return False


def is_folder(path: Path) -> bool:
    """Whether a folder is there, and not a link to one."""
    return _is(path, stat.S_ISDIR)


def is_file(path: Path) -> bool:
    """Whether a plain file is there, and not a link to one."""
    return _is(path, stat.S_ISREG)


def make_folder(path: Path) -> None:
    """Make a folder where there is none. OSError when a file or a link is there."""
    try:
        os.mkdir(path)
    except FileExistsError:
        if not is_folder(path):
            raise NotADirectoryError(errno.ENOTDIR, "a link or a file is where a folder of the store goes",
                                     str(path)) from None


def check_file(path: Path) -> None:
    """OSError when something that is no plain file is where a file of the store goes."""
    if os.path.lexists(path) and not is_file(path):
        raise FileExistsError(errno.EEXIST, "a link or a folder is where a file of the store goes", str(path))


def replace(path: Path, data: bytes) -> None:
    """Write a file whole, in place of the plain file that is there."""
    check_file(path)
    atomic_write_bytes(path, data)


def delete_file(top: Path, *names: str) -> None:
    """Delete a plain file below a folder, unless that folder or one on the way is a link."""
    if _reached(top, names) and is_file(top.joinpath(*names)):
        top.joinpath(*names).unlink(missing_ok=True)


def delete_folder(top: Path, *names: str) -> None:
    """Delete a folder below a folder when nothing is in it, unless one on the way is a link."""
    if _reached(top, names) and is_folder(top.joinpath(*names)):
        with contextlib.suppress(OSError):
            os.rmdir(top.joinpath(*names))


def _reached(top: Path, names: tuple[str, ...]) -> bool:
    return all(is_folder(top.joinpath(*names[:n])) for n in range(len(names)))
