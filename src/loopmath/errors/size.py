"""The size table: with the table of lines in place, how often a planted gain is found, by goal, number of candidates,
gain and budget, and what that took in runs and dollars. `experiment size` reads it.

A row is measured on the study's truths (`truths.py`, family `one_best`): one candidate better than the base by the
gain in quality, the others the same as the base; with `cheapest_within_margin`, one candidate as good and 30%
cheaper. `effect` says what that is worth under the goal: quality points, or the share of dollars saved (under
`cost_per_accepted`, the higher quality raises the share of runs accepted, and so cuts the dollars for each). The
budget is in blocks: one run of each candidate on one task. `found` is the share of experiments that adopted the
better one.
"""

from __future__ import annotations

from pathlib import Path as FilePath
from typing import Any, Iterable, Mapping, Sequence

from . import replay, study, table
from .truths import Cell

DEFAULT_BLOCKS = 30  # an experiment that states no budget gets 30 blocks' worth of runs
POWER = 0.8

# Filled from the study (`tests/errors/errors_study.py size`): one row per goal, candidates, gain and budget.
SIZE_FIELDS = ("goal", "candidates", "form", "gain", "effect", "blocks", "runs", "paths", "found", "false_adopt",
               "runs_mean", "usd_mean")
SIZE: list[dict[str, Any]] = [dict(zip(SIZE_FIELDS, row)) for row in (
    ("best_under_cost", 2, "line", 0.05, 0.05, 8, 16, 100, 0.06, 0, 16.0, 16.02),
    ("best_under_cost", 2, "line", 0.05, 0.05, 16, 32, 100, 0.26, 0, 30.16, 30.14),
    ("best_under_cost", 2, "line", 0.05, 0.05, 30, 60, 100, 0.53, 0, 49.96, 50.13),
    ("best_under_cost", 2, "line", 0.1, 0.1, 8, 16, 100, 0.19, 0, 16.0, 16.02),
    ("best_under_cost", 2, "line", 0.1, 0.1, 16, 32, 100, 0.66, 0, 27.2, 27.3),
    ("best_under_cost", 2, "line", 0.1, 0.1, 30, 60, 100, 0.89, 0, 36.84, 37.09),
    ("best_under_cost", 4, "line", 0.1, 0.1, 30, 120, 60, 0.8333, 0, 86.08, 86.28),
    ("best_under_cost", 8, "line", 0.1, 0.1, 30, 240, 20, 0.85, 0, 173.15, 171.81),
    ("cheapest_within_margin", 2, "line", None, 0.3, 8, 16, 100, 0.09, 0, 16.0, 13.64),
    ("cheapest_within_margin", 2, "line", None, 0.3, 16, 32, 100, 0.6, 0, 28.24, 24.02),
    ("cheapest_within_margin", 2, "line", None, 0.3, 30, 60, 100, 0.91, 0, 41.08, 35.1),
    ("cheapest_within_margin", 4, "line", None, 0.3, 30, 120, 60, 0.8333, 0, 88.67, 82.59),
    ("cheapest_within_margin", 8, "line", None, 0.3, 30, 240, 20, 0.85, 0, 182.45, 174.33),
    ("cost_per_accepted", 2, "accepted", 0.05, 0.1671, 8, 16, 100, 0.02, 0, 16.0, 16.02),
    ("cost_per_accepted", 2, "accepted", 0.05, 0.1671, 16, 32, 100, 0.12, 0, 31.2, 31.17),
    ("cost_per_accepted", 2, "accepted", 0.05, 0.1671, 30, 60, 100, 0.14, 0, 57.12, 57.3),
    ("cost_per_accepted", 2, "accepted", 0.1, 0.2797, 8, 16, 100, 0.05, 0, 16.0, 16.02),
    ("cost_per_accepted", 2, "accepted", 0.1, 0.2797, 16, 32, 100, 0.22, 0, 30.32, 30.32),
    ("cost_per_accepted", 2, "accepted", 0.1, 0.2797, 30, 60, 100, 0.36, 0, 53.12, 53.4),
    ("cost_per_accepted", 4, "accepted", 0.1, 0.2797, 30, 120, 60, 0.1833, 0, 115.0, 115.59),
    ("cost_per_accepted", 8, "accepted", 0.1, 0.2797, 30, 240, 20, 0.4, 0, 221.95, 220.23),
)]


def size_table(folder: FilePath, cells: Iterable[tuple[Cell, Sequence[int]]]) -> list[dict[str, Any]]:
    """The rows of the size table from the study's paths of planted gains, under the table of lines."""
    rule = table.rule()
    out = []
    for cell, seeds in cells:
        if cell.family != "one_best" or cell.engine != "real":
            continue
        paths = study.read(folder, cell, seeds)
        if not paths:
            continue
        counted = replay.count(paths, rule).to_dict()
        out.append({"goal": cell.goal, "candidates": cell.n, "form": cell.form, "effect": effect(paths[0].facts),
                    "gain": None if cell.goal == "cheapest_within_margin" else cell.gain,
                    "blocks": cell.blocks or DEFAULT_BLOCKS, "runs": (cell.blocks or DEFAULT_BLOCKS) * cell.n,
                    "paths": counted["paths"], "found": counted["found_rate"],
                    "false_adopt": counted["false_adopt"], "runs_mean": counted["runs_mean"],
                    "usd_mean": counted["usd_mean"]})
    return sorted(out, key=lambda r: (r["goal"], r["candidates"], r["gain"] or 0, r["blocks"]))


def effect(facts: Any) -> float | None:
    """What the better candidate is worth against the base, in the goal's own terms: quality points under the goal of
    quality, else the share of dollars it saves (a run, or an accepted result)."""
    if facts.best is None:
        return None
    best, base = facts.value[facts.best], facts.value[facts.base]
    if all(v >= 0 for v in (best, base)):  # quality
        return round(best - base, 4)
    return round(1 - best / base, 4)  # values are minus dollars: 1 - (dollars of the best) / (dollars of the base)


def advice(goal: str, candidates: int, gain: float | None, power: float = POWER,
           rows: Sequence[Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """What the size table says for an experiment: its measured rows, and the fewest blocks that found the gain in at
    least `power` of the experiments. The rows of the fewest measured candidates at or above `candidates`, and of the
    largest measured gain at or below `gain` (a smaller gain needs more runs, so this errs long)."""
    rows = list(SIZE if rows is None else rows)
    mine = [r for r in rows if r["goal"] == goal]
    out: dict[str, Any] = {"goal": goal, "candidates": candidates, "gain": gain, "power": power, "rows": [],
                           "blocks": None, "runs": None, "why": None}
    if not mine:
        out["why"] = f"the size table holds no rows for {goal}"
        return out
    counts = sorted({r["candidates"] for r in mine})
    near = next((c for c in counts if c >= candidates), None)
    if near is None:
        out["why"] = f"the size table holds at most {counts[-1]} candidates"
        return out
    mine = [r for r in mine if r["candidates"] == near]
    if goal != "cheapest_within_margin":
        gains = sorted({r["gain"] for r in mine if gain is not None and r["gain"] <= gain + 1e-12})
        if not gains:
            out["why"] = f"the smallest gain in the size table is {min(r['gain'] for r in mine):g}"
            return out
        mine = [r for r in mine if r["gain"] == gains[-1]]
        out["gain_read"] = gains[-1]
    out["candidates_read"] = near
    out["rows"] = sorted(mine, key=lambda r: r["blocks"])
    enough = [r for r in out["rows"] if r["found"] is not None and r["found"] >= power]
    if enough:
        out["blocks"] = enough[0]["blocks"]
        out["runs"] = enough[0]["blocks"] * candidates
    else:
        top = out["rows"][-1]
        out["why"] = (f"no measured budget found it in {power:.0%} of experiments; {top['blocks']} blocks found it in "
                      f"{top['found']:.0%}")
    return out
