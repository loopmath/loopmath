"""The whole error study: slow, run once by hand, its results written down (plans/03-widen.md section 4.3).

    python tests/errors/errors_study.py record PLAN --out FOLDER [--workers 4] [--n N] [--engine real|exact]
    python tests/errors/errors_study.py table --out FOLDER [--pairs FOLDER2]
    python tests/errors/errors_study.py size --out FOLDER

`record` plays the paths of a plan (`calibrate`, `compare`, `check`, `power`, `pairs`) into FOLDER, one file of JSON
lines a cell, and goes on where it stopped. `table`
works out the lines from the calibration paths, checks them on fresh seeds, and prints the table and the counters as
JSON; with `--pairs`, the pair test on cells whose paths in FOLDER carry no pair numbers is read from FOLDER2, where
the plan `pairs` played them again with those numbers. `size` prints the size table. The application is built here, because `loopmath.errors` may not import it:
fake log and store (the study needs no files), the real policy, and the real engine or the exact one by cell.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path as FilePath
from typing import Any, Callable

from loopmath.errors import study
from loopmath.errors.truths import Cell

GOALS = (("best_under_cost", "equal", "line"), ("cheapest_within_margin", "outside_margin", "line"),
         ("cost_per_accepted", "equal", "accepted"))
CALIBRATE, CHECK = range(0, 400), range(10_000, 10_100)


def build_app(engine: str) -> Any:
    """A fresh application with its own log in memory."""
    from loopmath.app import build

    use = {"log": "fake", "store": "fake"}
    if engine == "exact":
        use["engine"] = "fake"
    return build(use)


def factory(cell: Cell) -> Callable[[], Any]:
    """What makes a cell's application, as `study.run` wants it."""
    return lambda: build_app(cell.engine)


def calibration_cells() -> list[tuple[Cell, range]]:
    """The null cells the lines are tuned on, with their seeds. Two and four candidates on the real engine; eight and
    thirty on the exact one, where an experiment takes a minute or more on the real engine."""
    out: list[tuple[Cell, range]] = []
    for goal, family, form in GOALS:
        out += [(Cell(goal, family, 2, form, blocks=b), CALIBRATE) for b in (4, 8, 16, None, 64)]
        out += [(Cell(goal, family, 4, form, blocks=b), range(0, 100)) for b in (8, 16, None)]
        out += [(Cell(goal, family, 8, form, blocks=None, engine="exact"), range(0, 100))]
        out += [(Cell(goal, family, 30, form, blocks=None, engine="exact"), range(0, 20))]
    return out


def compare_cells() -> list[tuple[Cell, range]]:
    """The exact engine where the real one tuned the table: is a line from the exact engine higher or lower?"""
    out: list[tuple[Cell, range]] = []
    for goal, family, form in GOALS:
        out += [(Cell(goal, family, 2, form, blocks=None, engine="exact"), range(0, 200))]
        out += [(Cell(goal, family, 4, form, blocks=None, engine="exact"), range(0, 100))]
    return out


def check_cells() -> list[tuple[Cell, range]]:
    """Fresh seeds of the null cells, and the other truths, to check the table on."""
    out: list[tuple[Cell, range]] = []
    for goal, family, form in GOALS:
        out += [(Cell(goal, family, 2, form, blocks=b), CHECK) for b in (8, 16, None)]
        out += [(Cell(goal, family, 2, form, blocks=64), range(10_000, 10_060))]
        out += [(Cell(goal, family, 4, form, blocks=None), range(10_000, 10_060))]
        out += [(Cell(goal, family, 8, form, blocks=None), range(10_000, 10_060))]  # the real engine
        out += [(Cell(goal, family, 8, form, blocks=None, engine="exact"), range(10_000, 10_040))]
        out += [(Cell(goal, family, 30, form, blocks=None), range(10_000, 10_001))]  # the real engine, one each
    out += [(Cell("best_under_cost", "parts", 4, "line", blocks=None), range(10_000, 10_060))]
    out += [(Cell("best_under_cost", "equal", 2, "accepted", blocks=None), CHECK)]
    out += [(Cell(g, "no_dollars", 2, form, blocks=None), range(10_000, 10_040)) for g, _, form in GOALS[1:]]
    out += [(Cell("best_under_cost", "over_cap", 2, "line", blocks=None), CHECK)]  # the capped quality goal
    out += [(Cell("best_under_cost", "over_cap", 4, "line", blocks=None), range(10_000, 10_060))]
    return out


def power_cells() -> list[tuple[Cell, range]]:
    """Truths where some candidate meets the goal: how often it is found, the regret, runs and dollars."""
    out: list[tuple[Cell, range]] = []
    for goal, _, form in GOALS:
        gains = (0.05, 0.1) if goal != "cheapest_within_margin" else (0.1,)
        out += [(Cell(goal, "one_best", 2, form, gain=g, blocks=b), range(20_000, 20_100))
                for b in (8, 16, None) for g in gains]
        out += [(Cell(goal, "one_best", 4, form, gain=0.1, blocks=None), range(20_000, 20_060))]
        out += [(Cell(goal, "one_best", 8, form, gain=0.1, blocks=None), range(20_000, 20_020))]
        out += [(Cell(goal, "just_under", 4, form, blocks=None), range(20_000, 20_030))]
        out += [(Cell(goal, "drawn", 2, form, blocks=None), range(20_000, 20_150))]
    return out


def pair_cells() -> list[tuple[Cell, range]]:
    """The cells of two candidates under dollars per accepted result, to play again with the pair test's numbers in
    its cpar mode (the first study wrote them for the goal of quality only)."""
    return [(c, s) for c, s in check_cells() + power_cells() if c.n == 2 and c.goal == "cost_per_accepted"
            and c.family != "no_dollars"]


PLANS: dict[str, Callable[[], list[tuple[Cell, range]]]] = {
    "calibrate": calibration_cells, "compare": compare_cells, "check": check_cells, "power": power_cells,
    "pairs": pair_cells}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="errors_study")
    sub = parser.add_subparsers(dest="what", required=True)
    rec = sub.add_parser("record")
    rec.add_argument("plan", choices=sorted(PLANS))
    rec.add_argument("--out", required=True, type=FilePath)
    rec.add_argument("--workers", type=int, default=1)
    rec.add_argument("--n", type=int, action="append", help="only the cells with this many candidates")
    rec.add_argument("--engine", choices=("real", "exact"))
    for name in ("table", "size"):
        one = sub.add_parser(name)
        one.add_argument("--out", required=True, type=FilePath)
        if name == "table":
            one.add_argument("--pairs", type=FilePath, help="where the plan pairs was recorded")
    args = parser.parse_args(argv)
    if args.what == "record":
        jobs = [(c, s) for c, s in PLANS[args.plan]() if (not args.n or c.n in args.n)
                and (args.engine is None or c.engine == args.engine)]
        jobs.sort(key=lambda job: (job[0].n, job[0].blocks or 30))  # the quick cells first
        played = study.run(args.out, jobs, factory, workers=args.workers, pairs=True)
        print(json.dumps({"plan": args.plan, "played": played}))
        return 0
    from loopmath.errors import calibrate, size

    if args.what == "table":
        made = calibrate.study_table(args.out, calibration_cells(), check_cells(), power_cells(), compare_cells(),
                                     pairs_folder=args.pairs)
        print(json.dumps(made, indent=1, sort_keys=True))
        return 0
    print(json.dumps(size.size_table(args.out, power_cells()), indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
