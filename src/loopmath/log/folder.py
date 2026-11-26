"""The log as files in folders (`spec/log.md`).

Each writer has one file of lines, `<writer>.jsonl`, and attached files are in `docs`. The first folder is written to, the
others are only read. What a line means, which of two lines holds and what an append writes is all in `contracts.lines`.
Here are the files, the lock and the safe writing.
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import os
import re
import secrets
import shutil
import stat
import tempfile
import weakref
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from ..contracts import lines, warnings
from ..contracts.canon import canonical, sha256
from ..contracts.lines import AppendReport, Attached, Line, Snapshot
from ..contracts.values import is_sha256
from ..ocp import finite

DOCS, LOCK, SUFFIX = "docs", ".lock", ".jsonl"
KINDS = (".json", ".bin")  # what an attached file ends in: one that is JSON, and any other

warnings.register("log_unreadable", "{place} is not read: {why}",
                  "Check the folders of the log in config.toml or --log, and who may read them. Nothing is written "
                  "meanwhile.")


class FolderLog:
    """Implements `Log`. With no folder it is a log of its own in a new folder, which goes away with it."""

    def __init__(self, folders: Sequence[str | Path] = (), *, writer: str | None = None) -> None:
        if not folders:
            own = tempfile.mkdtemp(prefix="loopmath-log-")
            weakref.finalize(self, shutil.rmtree, own, ignore_errors=True)
            folders = [own]
        given: dict[str, Path] = {}  # a folder named twice is one folder
        for folder in folders:
            given.setdefault(os.path.realpath(folder), Path(os.path.abspath(folder)))
        self.folders = list(given.values())
        self.folder = self.folders[0]
        self.writer = file_name(writer or os.uname().nodename)  # the application gives the name of the root config
        self.cuts: dict[str, bytes] = {}  # what the last `repair` cut off, by file
        self._kept: tuple[Any, str] | None = None  # the last stamp, and what the files looked like

    # Reading.

    def snapshot(self) -> Snapshot:
        """Everything read at one moment."""
        with self._reading():
            return self._read(self.attached)[0]

    def read(self, kinds: Iterable[str] | None = None) -> list[Line]:
        """The lines that can be used."""
        return self.snapshot().of(kinds)

    def diagnostics(self) -> list[dict[str, Any]]:
        """What reading found."""
        return self.snapshot().problems

    def stamp(self) -> str:
        """The digest of the snapshot. It is worked out again when the size or the change time of a file changed."""
        looks = self._looks()
        if self._kept is None or self._kept[0] != looks:
            found = self.snapshot().stamp
            if self._looks() != looks:  # something was written meanwhile: what was read may be of either side
                return found
            self._kept = (looks, found)
        return self._kept[1]

    def attached(self, sha: str) -> bytes | None:
        """The bytes of an attached file. One whose content is not what its name says is not there."""
        return self._find(sha, [])

    def _find(self, sha: str, problems: list[dict[str, Any]]) -> bytes | None:
        """The bytes of an attached file. When it is not found, `problems` gets the files that cannot be read."""
        found: list[dict[str, Any]] = []
        for folder in self.folders if is_sha256(sha) else ():
            data = _held(folder, sha, found)
            if data is not None:
                return data
        problems += found
        return None

    def _read(self, attached: Attached, made: bool = False) -> tuple[Snapshot, list[tuple[Path, bytes]]]:
        """Everything, and the files it was read from."""
        listed, problems = self._listed(made)
        read: list[tuple[Path, bytes]] = []
        for path, _ in listed:
            try:
                read.append((path, path.read_bytes()))
            except OSError as exc:  # one that was listed and is gone was not read either
                problems.append(_unreadable(path, exc))
        found = lines.read([(_shown(name), data) for name, (_, data) in zip(_names(read), read)], attached)
        found.problems = warnings.unique(found.problems + problems)
        return found, read

    def _listed(self, made: bool = False) -> tuple[list[tuple[Path, os.stat_result]], list[dict[str, Any]]]:
        """The files of lines in every folder, and what cannot be read. The first folder need not be there before its
        first line, unless it was `made`."""
        out, problems = [], []
        for folder in self.folders:
            try:
                names = sorted(n for n in os.listdir(folder) if n.endswith(SUFFIX))
            except OSError as exc:
                if made or folder != self.folder or not isinstance(exc, FileNotFoundError):
                    problems.append(_unreadable(folder, exc))
                continue
            for path in (folder / n for n in names):
                try:
                    held = path.stat()
                except OSError as exc:
                    problems.append(_unreadable(path, exc))
                    continue
                if stat.S_ISREG(held.st_mode):
                    out.append((path, held))
        return out, problems

    def _looks(self) -> Any:
        """What every file of the log looks like from outside. Two logs that look the same hold the same."""
        listed, problems = self._listed()
        for folder in self.folders:
            with contextlib.suppress(OSError):
                listed += [_stat(folder / DOCS / n) for n in sorted(os.listdir(folder / DOCS)) if n.endswith(KINDS)]
        return ([(str(p), s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns) for p, s in listed if s is not None],
                problems)

    # Writing.

    def append(self, new: Sequence[Line], expect: str | None = None) -> AppendReport:
        """Append lines, all under one lock. Nothing is written while a part of the log cannot be read: what is sent may
        be there with other content. That is an OSError which names the part."""
        with self._writing():
            seen: dict[str, bytes | None] = {}
            hidden: list[dict[str, Any]] = []

            def once(sha: str) -> bytes | None:
                if sha not in seen:
                    seen[sha] = self._find(sha, hidden)
                return seen[sha]

            before, files = self._read(once, made=True)
            for part in [*before.problems, *hidden]:
                if part["code"] == "log_unreadable":
                    raise OSError(errno.EIO, f"nothing was written, since a part of the log cannot be read "
                                             f"({part['why']})", part["place"])
            if expect is not None and expect != before.stamp:
                return AppendReport(moved=True, stamp=before.stamp)
            write, items = lines.plan_append(before, new, once)
            same = [line for line, item in zip(new, items) if item.status == "unchanged"]
            if same:  # the append that wrote them may have been killed, or failed, before they were synced
                _sync(*self._holding(same, files), self.folder, *self._above())
            if not write:
                return AppendReport(items, False, before.stamp)
            self._add(b"".join(map(lines.to_bytes, write)))
            return AppendReport(items, False, self._read(self.attached)[0].stamp)

    def attach(self, data: bytes) -> str:
        """Keep a file."""
        sha = sha256(data)
        with self._writing():
            docs = self.folder / DOCS
            if _held(self.folder, sha) is None:
                docs.mkdir(exist_ok=True)
                _put(docs / f"{sha}{KINDS[0] if _is_json(data) else KINDS[1]}", data)
            _sync(docs, self.folder, *self._above())  # also when it is there: the attach before may have failed
        return sha

    def repair(self) -> list[str]:
        """Cut a torn last line of this machine's file. The names of the files that were cut."""
        self.cuts = {}
        path = self.folder / f"{self.writer}{SUFFIX}"
        if path.is_file():
            with self._writing():
                rest = _cut(path)
                if rest:
                    self.cuts[path.name] = rest
        return list(self.cuts)

    def _own(self) -> Path:
        """This machine's file. Some disks give the file of `rack` for `Rack` too, and that one is another writer's."""
        path = self.folder / f"{self.writer}{SUFFIX}"
        same = [n for n in os.listdir(self.folder) if n.lower() == path.name.lower()] if path.exists() else []
        if same and path.name not in same:
            raise OSError(errno.EEXIST, f"on this disk it is {same[0]}, the file of another writer; set another `writer` "
                                        "under [log]", str(path))
        return path

    def _holding(self, wanted: Sequence[Line], files: list[tuple[Path, bytes]]) -> list[Path]:
        """Those files of the first folder that hold one of some lines."""
        texts, out = set(map(canonical, wanted)), []
        for path, data in files:
            found = lines.read([(path.name, data)] if path.parent == self.folder else [], lambda sha: None)
            if any(canonical(line) in texts for line in (*found.lines, *found.held)):  # held: it names a file
                out.append(path)
        return out

    def _above(self) -> list[Path]:
        """The folders above the first that this user may write in. There is no name of this log's making in others."""
        return [path for path in self.folder.parents if os.access(path, os.W_OK)]

    def _add(self, data: bytes) -> None:
        """Write lines at the end of this writer's file, with one write that is cut back when it stops short. The file's
        name lasts before a line is in it."""
        path = self._own()
        with _locked(path, os.O_RDWR | os.O_APPEND | os.O_CREAT) as fd:  # `harness_runs.rows.append` takes it too
            start, done = os.fstat(fd).st_size, 0
            _sync(self.folder, *(() if start else self._above()))
            if start and os.pread(fd, 1, start - 1) != b"\n":
                data = b"\n" + data  # what was torn is a line of its own from here on, and is refused by itself
            try:
                done = os.write(fd, data)
                if done != len(data):
                    raise OSError(errno.EIO, f"wrote {done} of {len(data)} bytes, then cut them back", str(path))
                os.fsync(fd)
            except OSError:
                with contextlib.suppress(OSError):  # if the cut fails, the next append keeps off the torn line
                    if done and os.fstat(fd).st_size == start + done:  # nobody wrote after it
                        os.ftruncate(fd, start)
                raise

    # The lock. It is a file beside the lines, and each use opens it anew, so threads wait for each other too.

    @contextlib.contextmanager
    def _writing(self) -> Iterator[None]:
        self.folder.mkdir(parents=True, exist_ok=True)
        with _locked(self.folder / LOCK, os.O_RDWR | os.O_CREAT) as fd:
            with contextlib.suppress(OSError):  # whoever may write in the folder may hold its lock
                os.fchmod(fd, self.folder.stat().st_mode & 0o666)
            yield

    @contextlib.contextmanager
    def _reading(self) -> Iterator[None]:
        """Wait for an append that is on its way, so that it is read whole. Reading makes no file."""
        with contextlib.ExitStack() as held:
            with contextlib.suppress(OSError):
                held.enter_context(_locked(self.folder / LOCK, os.O_RDONLY, fcntl.LOCK_SH))
            yield


def file_name(name: str) -> str:
    """A writer's name as the name of a file. Two names never have one: a name that is not safe as it is gets a digest
    of the whole of it, after a sign that no safe name has."""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip(".-")[:100]
    return safe if safe == name and name else f"{safe or 'writer'}~{sha256(name.encode('utf-8', 'surrogatepass'))[:16]}"


def _names(files: Sequence[tuple[Path, bytes]]) -> list[str]:
    """What each file of lines is called in the log: its name. When several folders hold a file of that name, each is
    the name after its number among those, counted in the order of what they hold, byte by byte: `2/runner.jsonl`.
    No path is in it, since it goes into answers and into the stamp, and the same files have the same names wherever
    the folders are and in whatever order they are given. A file only grows, and the first byte where two files differ
    stays put, so each keeps its number as they grow; copies that are the same have numbers next to each other."""
    held: dict[str, list[int]] = {}
    for n, (path, _) in enumerate(files):
        held.setdefault(path.name, []).append(n)
    out = [path.name for path, _ in files]
    for name, each in held.items():
        if len(each) > 1:
            for number, n in enumerate(sorted(each, key=lambda n: files[n][1]), 1):
                out[n] = f"{number}/{name}"
    return out


def _unreadable(path: Path, exc: OSError) -> dict[str, Any]:
    return warnings.make("log_unreadable", place=_shown(str(path)), why=exc.strerror or str(exc))


def _shown(name: str) -> str:
    """A file's name as text, also when it is no UTF-8."""
    return name.encode("utf-8", "backslashreplace").decode("utf-8")


def _stat(path: Path) -> tuple[Path, os.stat_result | None]:
    """A file and what it looks like, or None when that cannot be told."""
    try:
        return path, path.stat()
    except OSError:
        return path, None


def _is_json(data: bytes) -> bool:
    try:
        finite.loads(data.decode("utf-8"))
    except (ValueError, RecursionError):
        return False
    return True


def _held(folder: Path, sha: str, problems: list[dict[str, Any]] | None = None) -> bytes | None:
    """The bytes of an attached file of one folder. `problems` gets the file that is there and cannot be read."""
    for kind in KINDS:
        path = folder / DOCS / f"{sha}{kind}"
        try:
            data = path.read_bytes()
        except OSError as exc:
            if problems is not None and not isinstance(exc, FileNotFoundError):
                problems.append(_unreadable(path, exc))
            continue
        if sha256(data) == sha:
            return data
    return None


def _put(path: Path, data: bytes) -> None:
    """Write a whole file beside its place, then give it its name."""
    made = path.with_name(f".{path.name}.{secrets.token_hex(6)}.tmp")
    try:
        with open(made, "xb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        os.replace(made, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(made)
        raise


def _cut(path: Path) -> bytes:
    """Cut a file's torn last line off. Gives what was cut: nothing when the line is being written just now, and when the
    file has another name, as some disks give the file of `rack` for `Rack` too."""
    if not lines.split(path.read_bytes())[1]:
        return b""
    with _locked(path, os.O_RDWR) as fd:  # `harness_runs.rows.append` takes it too
        with open(fd, "rb", closefd=False) as file:
            data = file.read()
        rest = lines.split(data)[1]
        if not rest or os.fstat(fd).st_size != len(data) or path.name not in os.listdir(path.parent):
            return b""
        os.ftruncate(fd, len(data) - len(rest))
        os.fsync(fd)
        return rest


def _sync(*paths: Path) -> None:
    """Make files last, and the names in folders. A disk that has no way to sync one is taken as it is. Any other error
    is raised, also when the folder may not be opened."""
    for path in paths:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        except OSError as exc:
            if exc.errno not in (errno.EINVAL, errno.EBADF, errno.ENOTSUP, errno.EOPNOTSUPP):
                raise OSError(exc.errno, exc.strerror, str(path)) from None
        finally:
            os.close(fd)


@contextlib.contextmanager
def _locked(path: Path, flags: int, how: int = fcntl.LOCK_EX) -> Iterator[int]:
    """Open a file and hold its lock, waiting for it. A process that dies lets go of it."""
    fd = os.open(path, flags, 0o666)
    try:
        fcntl.flock(fd, how)
        try:
            yield fd
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)
