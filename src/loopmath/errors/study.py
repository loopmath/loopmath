"""Run the paths of many cells, in several processes, into files of JSON lines; read them back.

One file a cell, named by the cell, in a folder the caller names. A path already in its file is not played again, so
a study that stops can be started again and goes on where it was. Each path is played by `record.play` with the
application the caller's factory makes; this module builds none.
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path as FilePath
from typing import Any, Callable, Iterable, Sequence

from . import record
from .record import Path
from .truths import Cell

Factory = Callable[[Cell], Callable[[], Any]]  # from a cell, a function that makes a fresh application


def file_of(folder: FilePath, cell: Cell) -> FilePath:
    """The file of a cell's paths."""
    return FilePath(folder) / f"{cell.name}.jsonl"


def read(folder: FilePath, cell: Cell, seeds: Iterable[int] | None = None) -> list[Path]:
    """The paths of a cell that are written, in the order of their seeds; only the given seeds if some are given."""
    found, wanted = {}, None if seeds is None else set(seeds)
    target = file_of(folder, cell)
    if not target.exists():
        return []
    for line in target.read_text().splitlines():
        if line.strip():
            data = json.loads(line)
            if wanted is None or data["seed"] in wanted:
                found[data["seed"]] = Path.of(data)
    return [found[s] for s in sorted(found)]


def done(folder: FilePath, cell: Cell) -> set[int]:
    """The seeds of a cell already written."""
    return {p.seed for p in read(folder, cell)}


def _write(folder: FilePath, path: Path) -> None:
    target = file_of(folder, path.cell)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "a") as out:  # one line, written whole, by the one parent process
        out.write(json.dumps(path.to_dict(), sort_keys=True, allow_nan=False) + "\n")


def _one(factory: Factory, cell: Cell, seed: int, pairs: bool) -> dict[str, Any]:
    also = record.pair_numbers(cell) if pairs else None
    return record.play(factory(cell), cell, seed, also).to_dict()


def run(folder: FilePath, jobs: Sequence[tuple[Cell, Sequence[int]]], factory: Factory, workers: int = 1,
        pairs: bool = False, say: Callable[[str], None] | None = None) -> int:
    """Play every (cell, seed) of `jobs` not written yet, in `workers` processes, writing each path as it ends.
    `pairs`: write the pair test's numbers at each look of the cells it has a mode for (`pairs.has_mode`): two
    candidates under the goal of quality with no cap, or of dollars per accepted result.
    Gives the number of paths played. `factory` must be importable by name (a function at the top of a module) so
    that the worker processes can reach it."""
    from .pairs import has_mode  # the pair test, and with it compare, only where it is asked for

    say = say or (lambda text: print(text, file=sys.stderr, flush=True))
    todo = []
    for cell, seeds in jobs:
        have = done(folder, cell)
        use_pairs = pairs and has_mode(cell)
        todo += [(cell, s, use_pairs) for s in seeds if s not in have]
    began, played = time.time(), 0
    if workers <= 1:
        for cell, seed, use_pairs in todo:
            _write(folder, Path.of(_one(factory, cell, seed, use_pairs)))
            played += 1
        return played
    with ProcessPoolExecutor(max_workers=workers) as pool:
        waiting = {pool.submit(_one, factory, cell, seed, use_pairs): (cell, seed) for cell, seed, use_pairs in todo}
        for future in as_completed(waiting):
            _write(folder, Path.of(future.result()))
            played += 1
            if played % 25 == 0 or played == len(todo):
                say(f"{played}/{len(todo)} paths, {time.time() - began:.0f} s, pid {os.getpid()}")
    return played
