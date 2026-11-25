"""`LogStore`: the documents of the log, kept in a folder.

    <home>/store/lock               held while a generation is made
    <home>/store/current            the name of the generation in use
    <home>/store/gen-<digest>/      one generation: made.json, runs/ and state.json
    <home>/store/answers/           the answers that were given
    <home>/store/.part-*            a file of a generation while it is written

A generation is of one snapshot of the log and one price table. It is made in a folder of its own, and `current` is
switched to it when it is complete, so one that was cut short is never used. A store holds in memory all of the
generation it works on, so it finishes on it when another process makes the next.

The store deletes what it made and nothing else, and nothing through a link (`owned`): of a generation, the files that
still are what its list says. A folder in which something else is stays with that in it, and `left` names it. The next
generation goes beside it, as `gen-<digest>-<number>`.
"""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
from typing import Any, Iterator, Mapping

from ..contracts import prices as price_tables
from ..contracts.canon import sha256
from ..contracts.experiment import Experiment
from ..contracts.fold import Folded
from ..contracts.lines import Attached, Line, Snapshot
from ..store.lock import StoreLocked, store_lock
from .generation import MADE, NAME, RUNS, captured, checked, list_of, listed, name_of, pack, unpack
from .kept import Answers
from .owned import check_file, delete_file, delete_folder, make_folder, replace, write_new

CURRENT, LOCK = "current", "lock"


class LogStore:
    """Documents made by `fold`, in a folder. With no folder they are in memory alone."""

    def __init__(self, home: Any = None) -> None:
        self.folder = None if home is None else Path(home) / "store"
        self.folds = 0  # how often the log was folded, for tests
        self.left: list[str] = []  # the generations that hold what the store did not make, after one was written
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
            self._held = unpack(self._fold(*captured(log), prices).__getitem__)
            return self.as_of
        with self._locked():
            delete_file(self.folder, CURRENT)
            for old in self._generations():
                self._take_out(old)
            snapshot, attached = captured(log)
            files = self._fold(snapshot, attached, prices)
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
                with self._locked():
                    snapshot, attached = captured(log)  # of now, so that the last one to write is the newest
                    held = self._read(snapshot, prices)
                    if held is not None:
                        return held
                    files = self._fold(snapshot, attached, prices)
                    self._write(snapshot, prices, files)
            except (OSError, StoreLocked):
                pass  # a cache that cannot be written loses nothing
        if files is None:
            files = self._fold(*captured(log), prices)
        return unpack(files.__getitem__)

    def _fold(self, snapshot: Snapshot, attached: Attached, prices: Any) -> dict[str, bytes]:
        self.folds += 1
        return pack(snapshot, attached, prices)

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        """The lock, in a folder and on a file that are the store's own."""
        self.folder.parent.mkdir(parents=True, exist_ok=True)
        make_folder(self.folder)
        for name in (LOCK, CURRENT):
            check_file(self.folder / name)
        with store_lock(self.folder):
            yield

    def _generations(self) -> list[str]:
        """What has the name of a generation, whoever made it."""
        return sorted(name for name in os.listdir(self.folder) if NAME.fullmatch(name))

    def _current(self) -> tuple[str, str] | None:
        """The folder of the generation in use, and the sha256 of its list."""
        try:
            place, sha = (self.folder / CURRENT).read_text("utf-8").split()
        except (OSError, ValueError):
            return None
        return place, sha

    def _read(self, snapshot: Snapshot, prices: Any) -> Folded | None:
        """The generation in use, when it is that of this snapshot and price table and is whole."""
        state = _state(snapshot, prices)
        current = self._current() if self.folder is not None else None
        named = NAME.fullmatch(current[0]) if current is not None else None
        if named is None or named[1] != name_of(*state):
            return None
        place, sha = current
        try:
            held = unpack(checked(place, sha, lambda file: (self.folder / place / file).read_bytes()))
        except (OSError, ValueError):
            return None
        return held if (held.as_of["log"], held.as_of["prices"]) == state else None

    def _write(self, snapshot: Snapshot, prices: Any, files: Mapping[str, bytes]) -> None:
        """Write a generation, switch to it, and delete the others. Under the lock."""
        place = self._free(name_of(*_state(snapshot, prices)))
        made = list_of(place, files)
        os.mkdir(self.folder / place)
        write_new(self.folder, made, place, MADE)
        os.mkdir(self.folder / place / RUNS)
        for file, data in files.items():
            write_new(self.folder, data, place, *file.split("/"))
        replace(self.folder / CURRENT, f"{place} {sha256(made)}\n".encode("ascii"))
        for old in self._generations():
            if old != place:
                self._take_out(old)
        self.left = [old for old in self._generations() if old != place]

    def _free(self, name: str) -> str:
        """A folder name for a generation at which nothing is: its own, when nothing is left there after what was cut
        short or is damaged is deleted, or else the next."""
        place, n = name, 0
        while True:
            self._take_out(place)
            if not os.path.lexists(self.folder / place):
                return place
            n += 1
            place = f"{name}-{n}"

    def _take_out(self, place: str) -> None:
        """Delete what the store made in the folder of a generation, and the folder when nothing else is in it."""
        try:
            files = listed(place, (self.folder / place / MADE).read_bytes())
        except OSError:
            files = {}
        if files:
            for file, sha in files.items():
                delete_file(self.folder, place, *file.split("/"), holding=sha)
            delete_folder(self.folder, place, RUNS)
            delete_file(self.folder, place, MADE)  # last, so that what is left when this is cut short can be deleted
        delete_folder(self.folder, place)


def _state(snapshot: Snapshot, prices: Any) -> tuple[str, str]:
    return snapshot.stamp, price_tables.digest(prices)
