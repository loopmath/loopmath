"""How the store writes and deletes: its own plain files, in folders that are folders and not links.

A delete is made in a folder that was opened without following a link, and so was every folder on the way to it. A
file of a generation is written beside the generations and then moved, so what is at its name is whole. What is in doubt
stays where it is.
"""

from __future__ import annotations

import contextlib
import errno
import os
import stat
import tempfile
from pathlib import Path
from typing import Callable, Iterator

from ..contracts.canon import sha256
from ..store.lock import atomic_write_bytes

_FOLDER = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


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


def write_new(top: Path, data: bytes, *names: str) -> None:
    """Write a file below a folder, where there is none. Until it is whole it has a name of its own in that folder. A
    process that is killed leaves it there."""
    fd, part = tempfile.mkstemp(prefix=".part-", dir=top)
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(data)
        os.rename(part, top.joinpath(*names))
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(part)
        raise


def delete_file(top: Path, *names: str, holding: str | None = None) -> None:
    """Delete a plain file below a folder, unless that folder or one on the way is a link. With `holding`, only one
    whose bytes have that sha256."""
    with _opened(top, names[:-1]) as folder:
        if folder is not None:
            with contextlib.suppress(FileNotFoundError):
                plain = stat.S_ISREG(os.stat(names[-1], dir_fd=folder, follow_symlinks=False).st_mode)
                if plain and (holding is None or _sha256(folder, names[-1]) == holding):
                    os.unlink(names[-1], dir_fd=folder)


def _sha256(folder: int, name: str) -> str | None:
    """The sha256 of a file in an opened folder. None for one that cannot be read, and for a link."""
    try:
        with open(os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder), "rb") as file:
            return sha256(file.read())
    except OSError:
        return None


def delete_folder(top: Path, *names: str) -> None:
    """Delete a folder below a folder when nothing is in it, unless one on the way is a link, or it is one itself."""
    with _opened(top, names[:-1]) as folder:
        if folder is not None:
            with contextlib.suppress(OSError):
                os.rmdir(names[-1], dir_fd=folder)


@contextlib.contextmanager
def _opened(top: Path, names: tuple[str, ...]) -> Iterator[int | None]:
    """A folder below a folder, opened with no link on the way. None when one is a link or is not there."""
    held: int | None = None
    try:
        held = os.open(top, _FOLDER)
        for name in names:
            inner = os.open(name, _FOLDER, dir_fd=held)
            os.close(held)
            held = inner
    except OSError:
        if held is not None:
            os.close(held)
        held = None
    try:
        yield held
    finally:
        if held is not None:
            os.close(held)
