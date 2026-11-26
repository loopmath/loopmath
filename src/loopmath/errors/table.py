"""The table of lines that comes out of the study, and how the study fills it from its measured cells.

The table and how it is read stand in `contracts.error_rates`, which every verdict reads through
`contracts.goals.line_for`. This module takes both from there, so the table stands in one place: `LINES`, the names
of its rows and columns, and `line` are the contract's. A table the study fills again goes into
`contracts.error_rates`; `tests/errors/errors_study.py table` prints it.

Filling it: for each goal and wanted error rate, a row for each number of candidates it was measured with (the base
counted) and a column for each number of looks. A cell holds how sure the belief must be for a verdict so that, with
no candidate truly meeting the goal, a candidate was adopted in at most 0.8 of that share of the experiments it was
tuned on. A missing cell takes the cell above it (more looks, then more candidates), and the table is made to grow
with the looks and the candidates, past its last measured cell as the contract reads it past its ends. No line is
below one less the wanted rate (0.95 for 0.05): with few looks the engine is cautious enough that a lower line would
hold the rate, but a verdict that states less than one less the target would read as a weaker one.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from ..contracts.error_rates import ALPHA, ALPHAS, CANDIDATES, FLAT, LINES, LOOKS, TOP, line
from ..contracts.error_rates import _column, _spread  # how the contract finds a cell and reads past the ends

__all__ = ["ALPHA", "ALPHAS", "CANDIDATES", "FLAT", "LINES", "LOOKS", "TOP", "fill", "from_measured", "line",
           "line_for", "rule"]


def line_for(experiment: Any, looks: Any = None, alpha: float = ALPHA) -> float:
    """What `contracts.goals.line_for` would be: the experiment's own `sure` when stated, else the table's line."""
    if experiment.sure is not None:
        return experiment.sure
    return line(experiment.goal.kind, len(experiment.names), None if looks is None else looks.planned, alpha)


def rule(lines: Mapping[str, Any] | None = None, alpha: float = ALPHA) -> Any:
    """The table as a line rule of `replay`: the line at a look, from the looks it plans."""
    def at(look: Mapping[str, Any], n: int, goal: str) -> float:
        return line(goal, n, look.get("planned"), alpha, lines)
    return at


def from_measured(measured: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, list[list[float]]]]:
    """The table from the lines of the study's cells: the larger line where two cells fall in one cell of the table,
    then the missing cells and the growth filled in as the module says."""
    out: dict[str, dict[str, list[list[float]]]] = {}
    for alpha in ALPHAS:
        key = f"{alpha:g}"
        by_goal: dict[str, list[list[float | None]]] = {}
        for row in measured:
            cell = row["cell"]
            if row.get("lines") is None:
                continue  # no look of the cell could give a verdict
            grid = by_goal.setdefault(cell["goal"], [[None] * len(LOOKS) for _ in CANDIDATES])
            r, c = _column(CANDIDATES, cell["n"]), _column(LOOKS, row["looks"])
            if r is None or c is None:
                continue
            held = grid[r][c]
            grid[r][c] = row["lines"][key] if held is None else max(held, row["lines"][key])
        for goal, grid in by_goal.items():
            out.setdefault(goal, {})[key] = [[max(v, round(1 - alpha, 4)) for v in row] for row in fill(grid)]
    return out


def fill(grid: list[list[float | None]]) -> list[list[float]]:
    """Fill the missing cells of a table and make it grow with the looks and the candidates."""
    rows, cols = len(grid), len(grid[0])
    out = [list(r) for r in grid]
    for r in range(rows):  # a missing cell takes the next measured one with more looks, or spreads the last one
        measured = [c for c in range(cols) if out[r][c] is not None]
        for c in range(cols):
            if out[r][c] is None and measured:
                above = [m for m in measured if m > c]
                out[r][c] = grid[r][above[0]] if above else _spread(grid[r][measured[-1]], LOOKS[measured[-1]],
                                                                     LOOKS[c])
    for c in range(cols):  # a missing row takes the next measured one with more candidates, or spreads the last one
        measured = [r for r in range(rows) if out[r][c] is not None]
        for r in range(rows):
            if out[r][c] is None and measured:
                above = [m for m in measured if m > r]
                out[r][c] = out[above[0]][c] if above else _spread(out[measured[-1]][c], CANDIDATES[measured[-1]] - 1,
                                                                    CANDIDATES[r] - 1)
    for r in range(rows):
        for c in range(cols):
            value = out[r][c] if out[r][c] is not None else FLAT
            if r:
                value = max(value, out[r - 1][c])
            if c:
                value = max(value, out[r][c - 1])
            out[r][c] = round(value, 4)
    return out  # type: ignore[return-value]
