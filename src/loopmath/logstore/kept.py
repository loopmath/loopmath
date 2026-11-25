"""The answers that are kept beside the generations, so that they are still there after the log moved.

A kept answer is two files, each named by a hash: the answer by its id, and by its key a record of the key, the id of
the answer and the sha256 of its file. Any answer that was sealed is kept, whichever command it is of. One that is not
what its id or its record says is no answer, and is worked out again. Only a file whose name is the hash of what it holds
is ever deleted.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from ..contracts.answers import seal
from ..contracts.canon import sha256
from .owned import delete_file, make_folder, replace

KEEP = 500  # how many answers, and how many keys, the newest first


class Answers:
    """Answers in a folder, or in memory when there is none."""

    def __init__(self, folder: Path | None) -> None:
        self.folder = folder
        self._memory: dict[str, bytes] = {}

    def by_id(self, id: str) -> dict[str, Any] | None:
        """The answer of an id."""
        return _answer(self._read("id", id), id)

    def by_key(self, key: str) -> dict[str, Any] | None:
        """The answer that was kept last under a key."""
        record = _loaded(self._read("key", key))
        if record is None or record.get("key") != key or not isinstance(record.get("id"), str):
            return None
        data = self._read("id", record["id"])  # once, so that the bytes that are checked are those that are given
        return _answer(data, record["id"]) if data is not None and sha256(data) == record.get("sha256") else None

    def put(self, key: str, answer: Mapping[str, Any]) -> None:
        """Keep an answer under a key, unless its id is not the one it was sealed with. The members keep their order, so
        an answer from here prints the same bytes."""
        if not _is_sealed(answer):
            return
        data = _bytes(answer)
        self._write("id", answer["id"], data)
        self._write("key", key, _bytes({"key": key, "id": answer["id"], "sha256": sha256(data)}))

    def _read(self, kind: str, name: str) -> bytes | None:
        file = _file(kind, name)
        try:
            return self._memory[file] if self.folder is None else (self.folder / file).read_bytes()
        except (KeyError, OSError):
            return None  # it was never there, or it is gone; an answer is made again

    def _write(self, kind: str, name: str, data: bytes) -> None:
        if self.folder is None:
            self._memory[_file(kind, name)] = data
            return
        self.folder.parent.parent.mkdir(parents=True, exist_ok=True)
        for folder in (self.folder.parent, self.folder):
            make_folder(folder)
        replace(self.folder / _file(kind, name), data)
        self._prune(kind)

    def _prune(self, kind: str) -> None:
        found = []
        for path in self.folder.glob(f"{kind}-*.json"):
            try:
                found.append((path.lstat().st_mtime_ns, path.name))
            except OSError:
                continue  # another process took it out
        for _, name in sorted(found)[:-KEEP]:
            if self._is_own(kind, name):
                delete_file(self.folder.parent, self.folder.name, name)

    def _is_own(self, kind: str, name: str) -> bool:
        """Whether a file has the name that the store gives to what is in it."""
        try:
            held = _loaded((self.folder / name).read_bytes())
        except OSError:
            return False
        return held is not None and isinstance(held.get(kind), str) and _file(kind, held[kind]) == name


def _is_sealed(answer: Mapping[str, Any]) -> bool:
    """Whether the id of an answer is a digest of its other members."""
    try:
        return seal(answer)["id"] == answer.get("id")
    except (ValueError, RecursionError):
        return False  # it cannot be written as JSON


def _answer(data: bytes | None, id: str) -> dict[str, Any] | None:
    """The answer of an id, from its bytes."""
    held = _loaded(data)
    return held if held is not None and held.get("id") == id and _is_sealed(held) else None


def _bytes(value: Mapping[str, Any]) -> bytes:
    return json.dumps(dict(value), separators=(",", ":")).encode("ascii")


def _loaded(data: bytes | None) -> dict[str, Any] | None:
    try:
        held = json.loads(data) if data is not None else None
    except (ValueError, RecursionError):
        return None  # it is damaged
    return held if isinstance(held, dict) else None


def _file(kind: str, name: str) -> str:
    return f"{kind}-{sha256(name.encode('utf-8', 'surrogatepass'))}.json"
