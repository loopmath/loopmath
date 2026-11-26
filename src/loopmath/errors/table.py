"""The table of lines that comes out of the study, and the line it gives an experiment.

For each goal and wanted error rate, the table has a row for each number of candidates it was measured with (the base
counted) and a column for each number of looks. A cell holds how sure the belief must be for a verdict so that, with
no candidate truly meeting the goal, a candidate was adopted in at most 0.8 of that share of the experiments it was
tuned on. The wanted rate is a target, not a bound: what it gave on other seeds, setting by setting, is in
`docs/error-rates.md`.

Reading it: the row of the fewest candidates at or above the experiment's, and the column of the fewest looks at or
above the looks the policy plans. Past the last column the line grows as if each further look spent its own share of
the error (`1 - (1 - line) * last / planned`), and past the last row the same with the candidates other than the base.
Both only raise the line. A missing cell takes the cell above it (more looks, then more candidates), and the table is
made to grow with the looks and the candidates. No line is below one less the wanted rate (0.95 for 0.05): with few
looks the engine is cautious enough that a lower line would hold the rate, but a verdict that states less than one
less the target would read as a weaker one.

`LINES` is filled from the study (`tests/errors/errors_study.py table`); the integrator moves it, with `line`, into
`contracts.goals.line_for`.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

ALPHA = 0.05  # the wanted error rate when the experiment states none
ALPHAS = (0.01, 0.05, 0.1)
CANDIDATES = (2, 4, 8, 30)
LOOKS = (1, 2, 4, 8, 16)
TOP = 0.9999
FLAT = 0.95  # the line of stage 1, for a goal the table does not hold

# Measured by the study (`tests/errors/errors_study.py table`, 2026-11-25): LINES[goal][alpha][row][column], rows
# CANDIDATES (2, 4, 8, 30), columns LOOKS (1, 2, 4, 8, 16).
LINES: dict[str, dict[str, list[list[float]]]] = {
    "best_under_cost": {
        "0.01": [
            [0.9900, 0.9900, 0.9900, 0.9954, 0.9980],  # 2 candidates
            [0.9900, 0.9900, 0.9982, 0.9989, 0.9995],  # 4 candidates
            [0.9999, 0.9999, 0.9999, 0.9999, 0.9999],  # 8 candidates
            [0.9999, 0.9999, 0.9999, 0.9999, 0.9999],  # 30 candidates
        ],
        "0.05": [
            [0.9500, 0.9500, 0.9500, 0.9684, 0.9868],  # 2 candidates
            [0.9500, 0.9500, 0.9755, 0.9882, 0.9941],  # 4 candidates
            [0.9964, 0.9964, 0.9964, 0.9964, 0.9982],  # 8 candidates
            [0.9989, 0.9989, 0.9989, 0.9989, 0.9994],  # 30 candidates
        ],
        "0.1": [
            [0.9000, 0.9000, 0.9000, 0.9339, 0.9684],  # 2 candidates
            [0.9067, 0.9067, 0.9564, 0.9852, 0.9926],  # 4 candidates
            [0.9921, 0.9921, 0.9921, 0.9921, 0.9960],  # 8 candidates
            [0.9970, 0.9970, 0.9970, 0.9970, 0.9985],  # 30 candidates
        ],
    },
    "cheapest_within_margin": {
        "0.01": [
            [0.9900, 0.9900, 0.9900, 0.9961, 0.9972],  # 2 candidates
            [0.9900, 0.9900, 0.9940, 0.9991, 0.9996],  # 4 candidates
            [0.9998, 0.9998, 0.9998, 0.9998, 0.9999],  # 8 candidates
            [0.9998, 0.9998, 0.9998, 0.9998, 0.9999],  # 30 candidates
        ],
        "0.05": [
            [0.9500, 0.9500, 0.9500, 0.9771, 0.9921],  # 2 candidates
            [0.9500, 0.9500, 0.9743, 0.9888, 0.9944],  # 4 candidates
            [0.9962, 0.9962, 0.9962, 0.9962, 0.9981],  # 8 candidates
            [0.9989, 0.9989, 0.9989, 0.9989, 0.9994],  # 30 candidates
        ],
        "0.1": [
            [0.9000, 0.9000, 0.9168, 0.9532, 0.9760],  # 2 candidates
            [0.9109, 0.9109, 0.9653, 0.9800, 0.9900],  # 4 candidates
            [0.9917, 0.9917, 0.9917, 0.9917, 0.9958],  # 8 candidates
            [0.9977, 0.9977, 0.9977, 0.9977, 0.9989],  # 30 candidates
        ],
    },
    "cost_per_accepted": {
        "0.01": [
            [0.9900, 0.9900, 0.9900, 0.9929, 0.9980],  # 2 candidates
            [0.9900, 0.9900, 0.9988, 0.9995, 0.9998],  # 4 candidates
            [0.9997, 0.9997, 0.9997, 0.9997, 0.9999],  # 8 candidates
            [0.9997, 0.9997, 0.9997, 0.9997, 0.9999],  # 30 candidates
        ],
        "0.05": [
            [0.9500, 0.9500, 0.9500, 0.9766, 0.9834],  # 2 candidates
            [0.9500, 0.9500, 0.9712, 0.9902, 0.9951],  # 4 candidates
            [0.9905, 0.9905, 0.9905, 0.9905, 0.9952],  # 8 candidates
            [0.9993, 0.9993, 0.9993, 0.9993, 0.9996],  # 30 candidates
        ],
        "0.1": [
            [0.9000, 0.9000, 0.9000, 0.9425, 0.9743],  # 2 candidates
            [0.9000, 0.9000, 0.9573, 0.9669, 0.9834],  # 4 candidates
            [0.9676, 0.9676, 0.9676, 0.9676, 0.9838],  # 8 candidates
            [0.9885, 0.9885, 0.9885, 0.9885, 0.9943],  # 30 candidates
        ],
    },
}


def _column(values: Sequence[int], wanted: int) -> int | None:
    return next((i for i, v in enumerate(values) if wanted <= v), None)


def _spread(line: float, last: int, wanted: int) -> float:
    """A line past the end of the table: each further look or candidate spends its own share."""
    return min(TOP, 1 - (1 - line) * last / wanted)


def line(goal: str, candidates: int, planned: int | None, alpha: float = ALPHA,
         lines: Mapping[str, Mapping[str, Sequence[Sequence[float]]]] | None = None) -> float:
    """How sure the belief must be for a verdict, for a goal, a number of candidates (the base counted), the looks the
    policy plans, and a wanted error rate. A wanted rate the table does not hold reads the next lower one it holds.
    `planned` None: the policy cannot say, and the last column is read."""
    held = (lines if lines is not None else LINES).get(goal)
    if not held:
        return FLAT
    alpha_key = max((a for a in ALPHAS if a <= alpha + 1e-12), default=ALPHAS[0])
    grid = held[f"{alpha_key:g}"]
    row = _column(CANDIDATES, max(2, candidates))
    col = _column(LOOKS, LOOKS[-1] if planned is None else max(1, planned))
    value = grid[CANDIDATES.index(CANDIDATES[-1]) if row is None else row][len(LOOKS) - 1 if col is None else col]
    if col is None:
        value = _spread(value, LOOKS[-1], planned or LOOKS[-1])
    if row is None:
        value = _spread(value, CANDIDATES[-1] - 1, candidates - 1)
    return round(value, 4)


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
