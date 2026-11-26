"""How sure the belief must be for a verdict: the table of lines, and how it is read.

The table comes from the study of `loopmath.errors`, which plays many experiments where no candidate truly meets the
goal and finds, for each goal, number of candidates and number of looks, the line at which a candidate was adopted in at
most 0.8 of the wanted share of the experiments it was tuned on. The wanted rate is a target, not a bound: what the
table gave on other seeds, setting by setting, is in `docs/error-rates.md`. A look is one time a policy asks whether
there is a verdict. The more looks an experiment has, the more chances a candidate that is no better has to cross the
line once, so the line rises with the looks, and with the candidates.

Reading it: the row of the fewest candidates at or above the experiment's (the base counted), and the column of the
fewest looks at or above the looks the policy plans. Past the last column the line grows as if each further look
spent its own share of the error (`1 - (1 - line) * last / planned`), and past the last row the same with the
candidates other than the base. Both only raise the line. No line is below one less the wanted rate.

`contracts.goals.line_for` reads it, and nothing else may. `loopmath.errors.table` holds the same table with the
code that fills it from a study; a test holds that the two are the same (`tests/integration/test_the_table.py`).
"""

from __future__ import annotations

from typing import Mapping, Sequence

ALPHA = 0.05  # the wanted error rate when the experiment states none
ALPHAS = (0.01, 0.05, 0.1)
CANDIDATES = (2, 4, 8, 30)
LOOKS = (1, 2, 4, 8, 16)
TOP = 0.9999
FLAT = 0.95  # the line for a goal the table does not hold

# Measured by the study of `loopmath.errors` (`tests/errors/errors_study.py table`, 2026-11-25):
# LINES[goal][wanted rate][row][column], rows CANDIDATES (2, 4, 8, 30), columns LOOKS (1, 2, 4, 8, 16).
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
