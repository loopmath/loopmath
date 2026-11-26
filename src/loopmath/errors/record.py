"""Play one experiment of the study through an application, and write down every look at the verdict.

The application is the one a customer gets: its policy asks `contracts.goals.verdict` when a look is due, with the
looks it works out. While a path is played, the line is out of reach, so no look ends the path: the policy goes on to
the end of its budget, and every look is written down with what the verdict rule read at it. The runs a policy hands
out do not depend on the line (it reads the line only through `goals.verdict` and, with held back tasks, through
`goals.wants_held_back`; the study has none). So the path a line would give is the written path up to its first look
where the rule says adopt, best or keep. `replay` reads it that way, for any line, after the fact.

This module builds no application: the caller hands one in, as `make_app()`. The made up customer is
`contracts.builders`: it makes each run `next` hands out, with its readings, and writes them to the log.
"""

from __future__ import annotations

import contextlib
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from ..contracts import builders, goals, pipeline
from ..contracts import prices as price_tables
from . import truths
from .truths import Cell

OUT_OF_REACH = 2.0  # a line no `sure` can reach
MOST_ANSWERS = 5000


@dataclass
class Path:
    """One played experiment: its cell and seed, what the truth says, and each look at the verdict."""

    cell: Cell
    seed: int
    facts: truths.Facts
    looks: list[dict[str, Any]] = field(default_factory=list)
    runs: int = 0
    usd: float = 0.0
    answers: int = 0
    secs: float = 0.0
    ended: str = ""
    steps: list[Any] | None = field(default=None, repr=False, compare=False)  # `replay.steps`, never written

    def to_dict(self) -> dict[str, Any]:
        """The path as data, for a file of JSON lines. A worth that is not known (minus infinity: a candidate with no
        dollars under a goal with cost) is written as null, so the line is strict JSON."""
        facts = self.facts.to_dict()
        facts["value"] = {n: v if math.isfinite(v) else None for n, v in facts["value"].items()}
        return {"cell": self.cell.to_dict(), "seed": self.seed, "facts": facts, "looks": self.looks,
                "runs": self.runs, "usd": self.usd, "answers": self.answers, "secs": round(self.secs, 3),
                "ended": self.ended}

    @classmethod
    def of(cls, data: dict[str, Any]) -> "Path":
        """A path from its data; a null worth is read back as minus infinity."""
        held = dict(data["facts"])
        held["meets"] = tuple(held["meets"])
        held["value"] = {n: -math.inf if v is None else v for n, v in held["value"].items()}
        return cls(Cell.of(data["cell"]), data["seed"], truths.Facts(**held), list(data["looks"]), data["runs"],
                   data["usd"], data["answers"], data["secs"], data.get("ended", ""))


def _number(value: Any) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def seen(engine: Any, experiment: Any, state: Any, looks: goals.Looks | None, found: Any) -> dict[str, Any]:
    """What the verdict rule reads at one look: for each candidate other than the base, its `sure`, whether it has its
    least number of runs, and where `goals.order` puts it; the chance that none meets the goal; how many runs and
    dollars the experiment has; and whether the look ends the experiment."""
    base, rank = experiment.base, goals.order(experiment.goal)
    each = {}
    for name in experiment.names:
        if name == base:
            continue
        each[name] = [_number(goals.sure(engine, experiment, name)), goals.supported(engine, experiment, name),
                      _number(rank(engine, name)[0])]
    return {"nth": None if looks is None else looks.nth, "planned": None if looks is None else looks.planned,
            "made": state.made(), "scored": len(state.scored), "usd": round(state.spent.usd, 6),
            "end": found is not None,
            "base_ok": base is None or goals.supported(engine, experiment, base),
            "all_ok": all(goals.supported(engine, experiment, n) for n in experiment.names),
            "none": _number(goals.sure_none(engine, experiment)) if base is not None else None,
            "c": each}


@contextlib.contextmanager
def watching(found: list[dict[str, Any]], also: Callable[[Any, Any, Any], dict[str, Any]] | None = None
             ) -> Iterator[None]:
    """While it lasts, every call of `goals.verdict` is written down in `found`, and the line is out of reach. `also`
    adds more of what the look saw. The two functions are put back at the end."""
    real_verdict, real_line = goals.verdict, goals.line_for

    def line_for(experiment: Any, looks: goals.Looks | None = None) -> float:
        return OUT_OF_REACH

    def verdict(engine: Any, experiment: Any, state: Any, ended: str | None = None, block: Any = None,
                looks: goals.Looks | None = None) -> Any:
        made = real_verdict(engine, experiment, state, ended=ended, block=block, looks=looks)
        look = seen(engine, experiment, state, looks, made)
        if also is not None:
            look.update(also(engine, experiment, state))
        last = found[-1] if found else None
        if last is not None and (last["made"], last["scored"], last["nth"]) == (look["made"], look["scored"],
                                                                                look["nth"]):
            look["end"] = look["end"] or last["end"]
            found[-1] = look  # the same look asked twice on one state
        else:
            found.append(look)
        return made

    goals.verdict, goals.line_for = verdict, line_for
    try:
        yield
    finally:
        goals.verdict, goals.line_for = real_verdict, real_line


def _written(report: Any) -> None:
    if not report.ok:
        raise RuntimeError(f"the log refused what the made up customer wrote: {report.to_dict()}")


def drive(app: Any, truth: Any, plan: Any, seed: int, path: Path) -> dict[str, Any]:
    """Drive one experiment as its customer would, to its stop: ask `next`, make the runs it hands out, write them,
    ask again. Gives the last answer, and counts its runs, dollars and answers in `path`."""
    line, data = builders.define_line(builders.experiment_input(truth, plan), plan.start, price_tables.load(app.prices))
    app.log.attach(data)
    _written(app.log.append([line]))
    minute, held, answer = 1, [], {}
    for _ in range(MOST_ANSWERS):
        answer = pipeline.next_answer(app, plan.id)
        path.answers += 1
        if answer["action"] == "stop":
            path.ended = answer["stop"]["grounds"]
            return answer
        if answer["action"] == "wait":
            if not held:
                path.ended = "it waits for nothing the customer holds"
                return answer
            _written(app.log.append(held))
            held = []
            continue
        lines = []
        for run in answer["runs"]:
            drawn = builders.draw_run(truth, plan, {**run, "experiment": plan.id}, seed, minute)
            minute += 3
            lines += drawn.lines
            held += drawn.late
            path.runs += 1
            cost = (drawn.row.get("cost") or {}).get("usd")
            path.usd += cost if cost is not None else 0.0
        _written(app.log.append(lines))
    path.ended = f"no stop after {MOST_ANSWERS} answers"
    return answer


def play(make_app: Callable[[], Any], cell: Cell, seed: int,
         also: Callable[[Any, Any, Any], dict[str, Any]] | None = None) -> Path:
    """Play one experiment of a cell to the end of its budget, with the line out of reach, and give its path."""
    began = time.perf_counter()
    truth, plan = truths.truth_of(cell, seed), truths.plan_of(cell, seed)
    path = Path(cell, seed, truths.facts(cell, truth))
    with watching(path.looks, also):
        drive(make_app(), truth, plan, seed, path)
    path.usd = round(path.usd, 6)
    path.secs = time.perf_counter() - began
    return path


def at_line(make_app: Callable[[], Any], cell: Cell, seed: int, sure: float) -> tuple[dict[str, Any], Path]:
    """Play one experiment of a cell as it ships, with the experiment's own `sure` stated, and give its last answer
    and its counts. This is what `replay.outcome` must agree with."""
    truth, plan = truths.truth_of(cell, seed), truths.plan_of(cell, seed, sure)
    path = Path(cell, seed, truths.facts(cell, truth))
    answer = drive(make_app(), truth, plan, seed, path)
    return answer, path


def pair_numbers(cell: Cell) -> Callable[[Any, Any, Any], dict[str, Any]]:
    """For two candidates: what today's pair test says on the same runs at each look (the yardstick, `pairs.py`), in
    the mode of the cell's goal. Its cap is the planned number of blocks."""
    from .pairs import at_look, kind_of

    kind = kind_of(cell.goal, cell.form)

    def also(engine: Any, experiment: Any, state: Any) -> dict[str, Any]:
        cap = max(1, experiment.budget["runs"] // len(experiment.names))
        return {"pair": at_look(engine, experiment, state, cap, kind)}

    return also
