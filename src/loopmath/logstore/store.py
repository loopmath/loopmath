"""`LogStore`: the documents of the log, kept in a folder.

    <home>/store/lock               held while a generation is made
    <home>/store/current            the name of the generation in use
    <home>/store/gen-<digest>/      one generation: runs/ and state.json
    <home>/store/answers/           the answers that were given

A generation is of one snapshot of the log and one price table. It is made in a folder of its own, and `current` is
switched to it when it is complete, so one that was cut short is never used. A store holds in memory all of the
generation it works on, so it finishes on it when another process makes the next.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

from ..contracts import prices as price_tables
from ..contracts.experiment import Experiment
from ..contracts.fold import Folded
from ..contracts.lines import Line, Snapshot
from ..store.lock import StoreLocked, atomic_write_text, store_lock
from .generation import RUNS, name_of, pack, unpack
from .kept import Answers

CURRENT = "current"


class LogStore:
    """Documents made by `fold`, in a folder. With no folder they are in memory alone."""

    def __init__(self, home: Any = None) -> None:
        self.folder = None if home is None else Path(home) / "store"
        self.folds = 0  # how often the log was folded, for tests
        self._held = Folded({})
        self._answers = Answers(None if self.folder is None else self.folder / "answers")

    @property
    def as_of(self) -> dict[str, Any]:
        """What the last refresh gave."""
        return dict(self._held.as_of)

    def refresh(self, log: Any, prices: Any) -> dict[str, Any]:
        """Take the generation of the log and the price table of now, and make it when it is not there. A folder that
        cannot be written to or stays locked is no reason to fail: the documents are then in memory alone."""
        snapshot = log.snapshot()
        if _state(snapshot, prices) != (self._held.as_of.get("log"), self._held.as_of.get("prices")):
            self._held = self._read(snapshot, prices) or self._made(log, prices)
        return self.as_of

    def rebuild(self, log: Any, prices: Any) -> dict[str, Any]:
        """Delete the generations and fold again. The answers stay. Raises OSError or StoreLocked when the folder cannot
        be written to."""
        if self.folder is None:
            self._held = unpack(self._fold(log.snapshot(), log, prices).__getitem__)
            return self.as_of
        with store_lock(self.folder):
            (self.folder / CURRENT).unlink(missing_ok=True)
            for old in self._generations():
                _delete(old)
            snapshot = log.snapshot()
            files = self._fold(snapshot, log, prices)
            self._write(snapshot, prices, files)
        self._held = unpack(files.__getitem__)
        return self.as_of

    def experiment(self, id: str) -> Experiment:
        """One experiment."""
        return self._held.experiments[id]

    def experiments(self) -> list[Experiment]:
        """Every experiment, by id."""
        return [e for _, e in sorted(self._held.experiments.items())]

    def runs(self, experiment: str | None) -> list[Mapping[str, Any]]:
        """The documents of an experiment's runs, or of every run."""
        held = self._held
        if experiment is None:
            return list(held.documents.values())
        return [held.documents[run] for run in held.of.get(experiment, ())]

    def run(self, id: str) -> Mapping[str, Any]:
        """The document of a run."""
        return self._held.documents[id]

    def decisions(self, experiment: str | None) -> list[Line]:
        """The decision lines of an experiment, or all."""
        return [d for d in self._held.decisions if experiment is None or d.get("experiment") == experiment]

    def setup_lines(self, experiment: str | None) -> list[Line]:
        """The experiment lines of an experiment with those that name none."""
        return [s for s in self._held.setup if s.get("experiment") in (None, experiment)]

    def report(self) -> list[dict[str, Any]]:
        """What was refused and what waits."""
        return list(self._held.report)

    def cached(self, key: str) -> dict[str, Any] | None:
        """The answer under a key."""
        return self._answers.by_key(key)

    def cache(self, key: str, answer: Mapping[str, Any]) -> None:
        """Keep an answer. One that cannot be written is not kept, and is made again when it is asked for."""
        try:
            self._answers.put(key, answer)
        except OSError:
            pass

    def answer(self, id: str) -> dict[str, Any] | None:
        """An answer that was kept, by its id."""
        return self._answers.by_id(id)

    # The generations.

    def _made(self, log: Any, prices: Any) -> Folded:
        """The generation of now: made here, or by another process while this one waited for the lock."""
        files = None
        if self.folder is not None:
            try:
                with store_lock(self.folder):
                    snapshot = log.snapshot()  # of now, so that the last one to write is the newest
                    held = self._read(snapshot, prices)
                    if held is not None:
                        return held
                    files = self._fold(snapshot, log, prices)
                    self._write(snapshot, prices, files)
            except (OSError, StoreLocked):
                pass  # a cache that cannot be written loses nothing
        if files is None:
            files = self._fold(log.snapshot(), log, prices)
        return unpack(files.__getitem__)

    def _fold(self, snapshot: Snapshot, log: Any, prices: Any) -> dict[str, bytes]:
        self.folds += 1
        return pack(snapshot, log.attached, prices)

    def _generations(self) -> list[Path]:
        return sorted(p for p in self.folder.glob("gen-*") if p.is_dir())

    def _current(self) -> str | None:
        try:
            return (self.folder / CURRENT).read_text("utf-8").strip()
        except (OSError, ValueError):
            return None

    def _read(self, snapshot: Snapshot, prices: Any) -> Folded | None:
        """The generation in use, when it is that of this snapshot and price table and is whole."""
        name = name_of(*_state(snapshot, prices))
        if self.folder is None or self._current() != name:
            return None
        try:
            return unpack(lambda file: (self.folder / name / file).read_bytes())
        except (OSError, ValueError):
            return None

    def _write(self, snapshot: Snapshot, prices: Any, files: Mapping[str, bytes]) -> None:
        """Write a generation, switch to it, and delete the others. Under the lock."""
        name = name_of(*_state(snapshot, prices))
        if (self.folder / name).exists():  # it was cut short, or it is damaged
            _delete(self.folder / name)
        (self.folder / name / RUNS).mkdir(parents=True)
        for file, data in files.items():
            (self.folder / name / file).write_bytes(data)
        atomic_write_text(self.folder / CURRENT, name + "\n")
        for old in self._generations():
            if old.name != name:
                _delete(old)


def _state(snapshot: Snapshot, prices: Any) -> tuple[str, str]:
    return snapshot.stamp, price_tables.digest(prices)


def _delete(folder: Path) -> None:
    """Delete a folder. `shutil.rmtree` names the files inside one by their last part alone, which the kit's watch on
    what is written, and anything else that listens, takes for files of the working folder."""
    if folder.is_symlink():
        folder.unlink()
        return
    for place, folders, files in os.walk(folder, topdown=False):
        for name in files:
            os.unlink(os.path.join(place, name))
        for name in folders:
            path = os.path.join(place, name)
            (os.unlink if os.path.islink(path) else os.rmdir)(path)
    os.rmdir(folder)
