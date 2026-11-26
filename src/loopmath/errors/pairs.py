"""The yardstick: what today's pair test (`compare/model.py`, `compare/calibration.py`) says on the same runs.

For two candidates, at each look the runs of the base and of the candidate in one block are a pair. Under the goal of
the best quality the pair test reads the difference of their qualities (a score), or the four cells of pass and fail
(its gain mode). Under dollars per accepted result it reads the four cells and the dollars of both runs of each pair
(its cpar mode, with the floor `FLOOR_CPAR`). It adopts when P(better) is at or above its calibrated threshold, for a
look after every pair up to its cap; looking less often keeps its bound (`calibration.py`). It gives no verdict in 0.5
(D4); here it only gives a number to hold the new rule against.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..compare import ZERO_USD, calibration
from ..compare import model as M
from ..contracts import goals

CONFIDENCE = 0.95
GOALS = ("best_under_cost", "cost_per_accepted")  # the goals the pair test has a mode for


def has_mode(cell: Any) -> bool:
    """Whether the pair test can be held beside the table on a cell: two candidates, a goal it has a mode for, and no
    cost cap (it reads none)."""
    from .truths import goal_spec

    return cell.n == 2 and cell.goal in GOALS and "cost_cap_usd" not in goal_spec(cell)


def kind_of(goal: str, form: str) -> str:
    """The pair test's kind for a goal and a form of quality: `cpar`, `binary` (its gain mode) or `score`."""
    if goal == "cost_per_accepted":
        return "cpar"
    return "binary" if form == "accepted" else "score"


def pairs_of(engine: Any, experiment: Any, state: Any, usd: bool = False) -> list[tuple[Any, ...]]:
    """The (base, candidate) qualities of each block where both have a scored run, in the order of the blocks; with
    `usd`, (base quality, candidate quality, base dollars, candidate dollars)."""
    base = experiment.base
    other = next(n for n in experiment.names if n != base)
    name_of = {goals.key_of(engine, n): n for n in (base, other)}
    by_block: dict[str, dict[str, Any]] = {}
    for row in state.rows or ():
        if row.block is not None and row.key in name_of:
            by_block.setdefault(row.block, {})[name_of[row.key]] = row
    both = [(held[base], held[other]) for _, held in sorted(by_block.items()) if base in held and other in held]
    if usd:
        return [(b.quality, c.quality, b.usd, c.usd) for b, c in both]
    return [(b.quality, c.quality) for b, c in both]


def _log_usd(usd: Any) -> float | None:
    if usd is None or not math.isfinite(usd) or usd < 0:
        return None
    return math.log(max(usd, ZERO_USD))


def numbers(pairs: list[tuple[Any, ...]], cap: int, kind: str) -> dict[str, Any]:
    """P(better), the threshold and whether the pair test adopts, on some pairs. `kind` is `score`, `binary` (pairs of
    two qualities) or `cpar` (pairs of two qualities and two dollars)."""
    mode = {"score": "score", "binary": "gain", "cpar": "cpar"}[kind]
    floor = {"score": M.FLOOR_SCORE, "binary": M.FLOOR_GAIN, "cpar": M.FLOOR_CPAR}[kind]
    cal = calibration.threshold(mode, confidence=CONFIDENCE, floor=floor, cap=cap, n_pairs=len(pairs))
    if not pairs:
        return {"pairs": 0, "p": None, "line": cal["threshold"], "adopt": False}
    data = M.Data(kind="score" if kind == "score" else "binary")
    if kind == "score":
        data.diffs = [pair[1] - pair[0] for pair in pairs]
        data.scale = M.score_scale([v for pair in pairs for v in pair[:2]])
    else:
        cells = np.zeros(4)
        for pair in pairs:
            ob, oc = pair[0] >= 0.5, pair[1] >= 0.5
            cells[0 if (oc and ob) else 1 if oc else 2 if ob else 3] += 1
        data.cells = cells
    if kind == "cpar":
        zeros, costs = {"base": 0, "cand": 0}, {"base": 0, "cand": 0}
        for _, _, ub, uc in pairs:
            xb, xc = _log_usd(ub), _log_usd(uc)
            for arm, u, x in (("base", ub, xb), ("cand", uc, xc)):
                if x is not None:
                    zeros[arm] += u == 0
                    costs[arm] += 1
            if xb is not None and xc is not None:
                data.cost_pairs.append((xb, xc))
            else:
                for arm, x in (("base", xb), ("cand", xc)):
                    if x is not None:
                        data.cost_lone[arm].append(x)
        data.cost_zero = {arm: (zeros[arm], costs[arm]) for arm in zeros}
    d = M.draws(data, "cpar" if kind == "cpar" else "gain", np.random.default_rng(0), 4000)
    p = M.p_better(data, d, floor)
    return {"pairs": len(pairs), "p": p, "line": cal["threshold"], "adopt": p is not None and p >= cal["threshold"]}


def at_look(engine: Any, experiment: Any, state: Any, cap: int, kind: str) -> dict[str, Any]:
    """The pair test's numbers at one look of an experiment of two candidates."""
    return {**numbers(pairs_of(engine, experiment, state, usd=kind == "cpar"), cap, kind), "mode": kind}
