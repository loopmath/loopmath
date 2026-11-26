"""The lowest line that holds a wanted error rate, and the study's whole table with its checks.

On the paths of one null cell (no candidate meets the goal), `lowest_line` finds the lowest line, on a fine grid, at
and above which the share of decided paths that adopt a candidate is at most the wanted rate. The policy hands out
the same runs whatever the line (`record.py`), so one set of paths gives the rate of every line.

`study_table` puts the lines of every cell into the table (`table.py`), takes the larger line where two cells fall in
one row, makes the rows grow with the candidates and the looks, then reads the table back on fresh seeds and on the
other truths, and holds the pair test (`pairs.py`) beside it on the same paths.
"""

from __future__ import annotations

import math
from pathlib import Path as FilePath
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from . import pairs, replay, study, table
from .record import Path
from .truths import Cell

ALPHAS = table.ALPHAS
# A cell's line is tuned to hold this share of the wanted rate on its tuning seeds. The lowest line that holds the
# rate itself sits on the noise of those seeds: on fresh seeds, where the table is above its floor, such lines gave
# 54 wrong adoptions in 1003 experiments (5.4%); tuned at 0.8 of the rate, 44 (4.4%), at the cost of about one found
# gain in 80.
TUNE_AT = 0.8
GRID = tuple(sorted({round(float(1 - 10 ** x), 5) for x in np.linspace(-0.6, -4.0, 341)}))  # 0.749 to 0.9999


def rate(paths: Sequence[Path], line: float) -> tuple[int, int]:
    """False adopts and decided paths under one flat line."""
    counted = replay.count(paths, replay.flat(line))
    return counted.false_adopt, counted.decided


def rates(paths: Sequence[Path], grid: Sequence[float] = GRID) -> list[tuple[float, int, int]]:
    """(line, false adopts, decided paths) for every line of the grid."""
    return [(line, *rate(paths, line)) for line in grid]


def lowest_line(paths: Sequence[Path], alpha: float, grid: Sequence[float] = GRID,
                found: Sequence[tuple[float, int, int]] | None = None) -> float:
    """The lowest line of the grid at and above which every line of the grid adopts in at most `alpha` of the decided
    paths. The top of the grid when none does. `found`: the `rates` of the paths, worked out once."""
    best = grid[-1]
    for line, wrong, decided in reversed(found if found is not None else rates(paths, grid)):
        if decided and wrong > alpha * decided:
            break
        best = line
    return best


def looks_of(paths: Sequence[Path]) -> int:
    """The looks a cell plans: the most `planned` any look of its paths states."""
    return max((look["planned"] or 1 for p in paths for look in p.looks), default=1)


def can_decide(paths: Sequence[Path]) -> bool:
    """Whether any look of a cell's paths could give a verdict at some line: a supported base and a supported
    candidate with a `sure`. With too few runs for `min_runs` none can, and the cell says nothing of the line."""
    return any(look["base_ok"] and any(ok and s is not None for s, ok, _ in look["c"].values())
               for p in paths for look in p.looks)


def cell_lines(paths: Sequence[Path]) -> dict[str, float] | None:
    """The lowest line that holds `TUNE_AT` of each wanted rate on a cell's paths; None when no look could give a
    verdict."""
    if not can_decide(paths):
        return None
    found = rates(paths)
    return {f"{a:g}": float(lowest_line(paths, a * TUNE_AT, found=found)) for a in ALPHAS}


def pair_outcome(path: Path) -> str:
    """What today's pair test says on a path: `adopt` at the first look where it would adopt, `reject` at the first
    where it would reject, else `none`."""
    for look in path.looks:
        pair = look.get("pair")
        if not pair or pair["p"] is None:
            continue
        if pair["adopt"]:
            return "adopt"
        if pair["p"] <= 1 - 0.95:
            return "reject"
    return "none"


def yardstick(paths: Sequence[Path], rule: replay.Rule) -> dict[str, Any]:
    """The pair test and the table's line on the same paths of two candidates."""
    got = [replay.outcome(p, rule) for p in paths]
    pair = [pair_outcome(p) for p in paths]
    good = [bool(p.facts.meets) for p in paths]
    return {"paths": len(paths), "with_good": sum(good),
            "line_adopts": sum(o.verdict == "adopt" for o in got),
            "pair_adopts": sum(x == "adopt" for x in pair),
            "line_right": sum(o.verdict == "adopt" and o.candidate in p.facts.meets for o, p in zip(got, paths)),
            "pair_right": sum(x == "adopt" and g for x, g in zip(pair, good)),
            "both_adopt": sum(o.verdict == "adopt" and x == "adopt" for o, x in zip(got, pair))}


def measure(folder: FilePath, cells: Iterable[tuple[Cell, Sequence[int]]]) -> list[dict[str, Any]]:
    """The lowest lines of each cell written in `folder`, with how many paths and looks they rest on."""
    out = []
    for cell, seeds in cells:
        paths = study.read(folder, cell, seeds)
        if paths:
            out.append({"cell": cell.to_dict(), "name": cell.name, "paths": len(paths), "looks": looks_of(paths),
                        "lines": cell_lines(paths), "secs_mean": round(float(np.mean([p.secs for p in paths])), 2)})
    return out


def engine_factors(measured: Sequence[Mapping[str, Any]], compared: Sequence[Mapping[str, Any]]
                   ) -> dict[str, dict[str, float]]:
    """How much less the real engine may miss than the exact one, by goal and wanted rate: of the cells measured on
    both engines, the smallest ratio of one less the line, real over exact, and never above 1. A cell tuned on the
    exact engine has its miss scaled by it (`on_the_real_engine`), which can only raise its line."""
    real = {(m["cell"]["goal"], m["cell"]["n"], m["cell"]["blocks"]): m["lines"] for m in measured
            if m["cell"]["engine"] == "real" and m["lines"]}
    out: dict[str, dict[str, float]] = {}
    for m in compared:
        twin = real.get((m["cell"]["goal"], m["cell"]["n"], m["cell"]["blocks"]))
        if not twin or not m["lines"]:
            continue
        held = out.setdefault(m["cell"]["goal"], {})
        for alpha, line in m["lines"].items():
            ratio = (1 - twin[alpha]) / max(1 - line, 1e-9)
            held[alpha] = round(min(held.get(alpha, 1.0), ratio, 1.0), 4)
    return out


def on_the_real_engine(measured: Sequence[Mapping[str, Any]], factors: Mapping[str, Mapping[str, float]]
                       ) -> list[dict[str, Any]]:
    """The measured cells, with the lines of those tuned on the exact engine moved to what the real engine needs."""
    out = []
    for m in measured:
        held = dict(m)
        if m["cell"]["engine"] != "real" and m["lines"]:
            scale = factors.get(m["cell"]["goal"], {})
            held["lines"] = {a: round(1 - (1 - v) * scale.get(a, 1.0), 5) for a, v in m["lines"].items()}
        out.append(held)
    return out


def study_table(folder: FilePath, calibration: Iterable[tuple[Cell, Sequence[int]]],
                checks: Iterable[tuple[Cell, Sequence[int]]], power: Iterable[tuple[Cell, Sequence[int]]],
                compare: Iterable[tuple[Cell, Sequence[int]]] = (),
                pairs_folder: FilePath | None = None) -> dict[str, Any]:
    """The table of lines from the calibration cells written in `folder`, and what it gives on the checks. The
    `compare` cells are measured beside it and left out of the table. The pair test is held beside the table on the
    cells it has a mode for (`yardstick_row`), its readings taken seed by seed from `folder` or, where a path there
    carries none, from the same seed played again with them into `pairs_folder`."""
    measured, compared = measure(folder, calibration), measure(folder, compare)
    factors = engine_factors(measured, compared)
    lines = table.from_measured(on_the_real_engine(measured, factors))
    rule = table.rule(lines, alpha=table.ALPHA)
    flat = replay.flat(0.95)
    out: dict[str, Any] = {"lines": lines, "measured": measured, "compared": compared, "engine_factors": factors,
                           "check": [], "power": [], "yardstick": []}
    for name, cells in (("check", checks), ("power", power)):
        for cell, seeds in cells:
            paths = study.read(folder, cell, seeds)
            if not paths:
                continue
            row = {"cell": cell.to_dict(), "name": cell.name, "looks": looks_of(paths),
                   "table": replay.count(paths, rule).to_dict(), "flat_095": replay.count(paths, flat).to_dict()}
            row["false_adopt_range"] = false_adopt_range(row["table"])
            out[name].append(row)
            if not pairs.has_mode(cell):
                continue
            again = study.read(pairs_folder, cell, seeds) if pairs_folder is not None else []
            held = yardstick_row(cell, paths, again, rule)
            if held is not None:
                out["yardstick"].append(held)
    return out


def has_reading(path: Path) -> bool:
    """Whether a path carries a reading of the pair test: a look with its P(better). A look before any pair has
    none (`p` is None)."""
    return any((look.get("pair") or {}).get("p") is not None for look in path.looks)


def pair_paths(paths: Sequence[Path], again: Sequence[Path] = ()) -> tuple[list[Path], list[Path]]:
    """The paths to hold the pair test beside the table on, seed by seed: a path's own record when it carries a
    reading, else the path of the same seed played again with them (`again`), when that one does. Only decidable
    paths: with a goal that reads cost and a candidate with no dollars there is nothing to compare. Gives the paths
    chosen and those of them taken from `again`."""
    other = {p.seed: p for p in again}
    chosen: list[Path] = []
    taken: list[Path] = []
    for p in paths:
        if not p.facts.decidable:
            continue
        if has_reading(p):
            chosen.append(p)
        elif p.seed in other and has_reading(other[p.seed]):
            chosen.append(other[p.seed])
            taken.append(other[p.seed])
    return chosen, taken


def yardstick_row(cell: Cell, paths: Sequence[Path], again: Sequence[Path], rule: replay.Rule) -> dict[str, Any] | None:
    """The pair test and the table on the same set of paths of a cell (`pair_paths`), both adoption counts on that
    set; None when no path has a usable reading. `of`: the cell's paths; `same_runs`, when some were taken from
    `again`: how many of those ran as the first time."""
    chosen, taken = pair_paths(paths, again)
    if not chosen:
        return None
    held = {"name": cell.name, "mode": pairs.kind_of(cell.goal, cell.form), **yardstick(chosen, rule),
            "of": len(paths)}
    if taken:
        held["same_runs"] = same_runs(paths, taken)
    return held


def same_runs(paths: Sequence[Path], again: Sequence[Path]) -> int:
    """How many paths played again ran as the first time: the same looks (the pair test's numbers aside), runs and
    dollars, seed by seed."""
    first = {p.seed: p for p in paths}

    def bare(p: Path) -> list[dict[str, Any]]:
        return [{k: v for k, v in look.items() if k != "pair"} for look in p.looks]

    return sum(p.seed in first and (bare(p), p.runs, p.usd) == (bare(first[p.seed]), first[p.seed].runs,
                                                                  first[p.seed].usd) for p in again)


def false_adopt_range(counted: Mapping[str, Any]) -> list[float] | None:
    """A 95% range for the share of wrong adoptions of one cell's counters, or None when no path could be decided.
    The paths of one cell have seeds of their own; cells that share seeds are not independent, so ranges are not
    pooled across cells."""
    if not counted["decided"]:
        return None
    return [round(x, 4) for x in replay.wilson(counted["false_adopt"], counted["decided"])]


def pooled_calibration(rows: Iterable[dict[str, Any]], key: str = "table") -> list[dict[str, Any]]:
    """Stated against realised over several cells: the bands of `replay.BINS` added up."""
    bands: dict[tuple[float, float], list[float]] = {}
    for row in rows:
        for band in row[key]["calibration"]:
            held = bands.setdefault((band["from"], band["to"]), [0, 0, 0.0])
            held[0] += band["verdicts"]
            held[1] += band["right"]
            held[2] += band["stated_mean"] * band["verdicts"]
    return [{"from": lo, "to": hi, "verdicts": v, "right": r, "stated_mean": round(s / v, 4) if v else math.nan}
            for (lo, hi), (v, r, s) in sorted(bands.items())]
