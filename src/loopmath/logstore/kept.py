"""The answers that are kept beside the generations, so that they are still there after the log moved.

A kept answer is two files, each named by a hash: the answer by its id, and by its key the id of the answer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from ..contracts.canon import sha256
from ..store.lock import atomic_write_bytes

KEEP = 500  # how many answers, and how many keys, the newest first


class Answers:
    """Answers in a folder, or in memory when there is none."""

    def __init__(self, folder: Path | None) -> None:
        self.folder = folder
        self._memory: dict[str, bytes] = {}

    def by_id(self, id: str) -> dict[str, Any] | None:
        """The answer of an id."""
        held = self._read("id", id)
        return held if held is not None and held.get("id") == id else None

    def by_key(self, key: str) -> dict[str, Any] | None:
        """The answer that was kept last under a key."""
        held = self._read("key", key)
        return self.by_id(held["id"]) if held is not None and isinstance(held.get("id"), str) else None

    def put(self, key: str, answer: Mapping[str, Any]) -> None:
        """Keep an answer under a key. The members keep their order, so an answer from here prints the same bytes."""
        self._write("id", answer["id"], answer)
        self._write("key", key, {"id": answer["id"]})

    def _read(self, kind: str, name: str) -> dict[str, Any] | None:
        file = _file(kind, name)
        try:
            data = self._memory[file] if self.folder is None else (self.folder / file).read_bytes()
            held = json.loads(data)
        except (KeyError, OSError, ValueError):
            return None  # it was never there, it is gone, or it is damaged; an answer is made again
        return held if isinstance(held, dict) else None

    def _write(self, kind: str, name: str, value: Mapping[str, Any]) -> None:
        data = json.dumps(dict(value), separators=(",", ":")).encode("ascii")
        if self.folder is None:
            self._memory[_file(kind, name)] = data
            return
        atomic_write_bytes(self.folder / _file(kind, name), data)
        self._prune(kind)

    def _prune(self, kind: str) -> None:
        found = []
        for path in self.folder.glob(f"{kind}-*.json"):
            try:
                found.append((path.stat().st_mtime_ns, path.name, path))
            except OSError:
                continue  # another process took it out
        for _, _, path in sorted(found)[:-KEEP]:
            path.unlink(missing_ok=True)


def _file(kind: str, name: str) -> str:
    return f"{kind}-{sha256(name.encode('utf-8', 'surrogatepass'))}.json"
