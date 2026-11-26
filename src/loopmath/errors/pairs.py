"""The yardstick: what today's pair test (`compare/model.py`, `compare/calibration.py`) says on the same runs.

For two candidates and the goal of the best quality, at each look the runs of the base and of the candidate in one
block are a pair. The pair test reads the difference of their qualities (a score), or the four cells of pass and fail.
It adopts when P(better) is at or above its calibrated threshold, for a look after every pair up to its cap; looking
less often keeps its bound (`calibration.py`). It gives no verdict in 0.5 (D4); here it only gives a number to hold
the new rule against.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..compare import calibration
from ..compare import model as M
from ..contracts import goals

CONFIDENCE = 0.95


def pairs_of(engine: Any, experiment: Any, state: Any) -> list[tuple[float, float]]:
    """The (base, candidate) qualities of each block where both have a scored run, in the order of the blocks."""
    base = experiment.base
    other = next(n for n in experiment.names if n != base)
    name_of = {goals.key_of(engine, n): n for n in (base, other)}
    by_block: dict[str, dict[str, float]] = {}
    for row in state.rows or ():
        if row.block is not None and row.key in name_of:
            by_block.setdefault(row.block, {})[name_of[row.key]] = row.quality
    return [(held[base], held[other]) for _, held in sorted(by_block.items()) if base in held and other in held]


def numbers(pairs: list[tuple[float, float]], cap: int, kind: str) -> dict[str, Any]:
    """P(better), the threshold and whether the pair test adopts, on some pairs. `kind` is `score` or `binary`."""
    mode = "score" if kind == "score" else "gain"
    floor = M.FLOOR_SCORE if kind == "score" else M.FLOOR_GAIN
    cal = calibration.threshold(mode, confidence=CONFIDENCE, floor=floor, cap=cap, n_pairs=len(pairs))
    if not pairs:
        return {"pairs": 0, "p": None, "line": cal["threshold"], "adopt": False}
    data = M.Data(kind=kind)
    if kind == "score":
        data.diffs = [c - b for b, c in pairs]
        data.scale = M.score_scale([v for pair in pairs for v in pair])
    else:
        cells = np.zeros(4)
        for b, c in pairs:
            ob, oc = b >= 0.5, c >= 0.5
            cells[0 if (oc and ob) else 1 if oc else 2 if ob else 3] += 1
        data.cells = cells
    d = M.draws(data, "gain", np.random.default_rng(0), 4000)
    p = M.p_better(data, d, floor)
    return {"pairs": len(pairs), "p": p, "line": cal["threshold"], "adopt": p is not None and p >= cal["threshold"]}


def at_look(engine: Any, experiment: Any, state: Any, cap: int, kind: str) -> dict[str, Any]:
    """The pair test's numbers at one look of an experiment of two candidates."""
    return numbers(pairs_of(engine, experiment, state), cap, kind)
