"""What is left of the budget, for one who plans and for the answer."""

from __future__ import annotations

import math
from typing import Any, Iterator, Mapping, Sequence

from ..contracts import answers, goals
from ..contracts import state as st
from ..contracts.experiment import Experiment
from ..contracts.values import is_amount


def planned(experiment: Experiment, engine: Any, state: st.LoopState, runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """For `numbers` of an answer, where dollars are limited: what one run of each candidate that is handed out is planned
    to cost. A take keeps its answer, so it keeps the price its runs were taken at."""
    if not runs or experiment.budget.get("usd") is None:
        return {}
    arms = {run["arm"] for run in runs}
    return {"planned_usd": {n: goals.price_of(engine, experiment, state, [n]) for n in experiment.names if n in arms}}


class Purse:
    """`goals.left`, less what was taken and is not here yet, and for a plan less what is kept for later. A run that was
    taken is going to be paid, so what it was planned to cost when it was taken is spent until it is here or the take is
    overruled; `goals.left` counts such a run among the runs that are made and not among the dollars. With nothing taken
    and nothing kept, `fits` is `goals.fits`."""

    def __init__(self, experiment: Experiment, engine: Any, state: st.LoopState) -> None:
        self.experiment, self.engine, self.state = experiment, engine, state
        self.kept_runs, self.kept_usd = 0, 0.0
        self._price: dict[tuple[str, ...], float | None] = {}
        self.left = goals.left(experiment, state)
        if self.left["usd_left"] is not None:
            self.left["usd_left"] = max(0.0, self.left["usd_left"] - math.fsum(self._taken()))

    def _taken(self) -> Iterator[float]:
        """What each run that a take holds and that is not here was planned to cost, whoever filled its key. A take that
        does not say it for each run says what all of them cost together, and each of them has an equal share of that.
        One that says nothing is priced as of now."""
        held = self.state.takes.runs
        for line in self.state.decisions:
            for run in line["runs"] if line["did"] == "take" else ():
                if run["id"] not in held or run["id"] in self.state.runs:
                    continue
                each, usd = line["answer"]["numbers"].get("planned_usd"), line["answer"]["price_usd"]["usd"]
                own = each.get(run["arm"]) if isinstance(each, dict) else None
                if is_amount(own):
                    yield own
                elif is_amount(usd):
                    yield usd / len(line["runs"])
                elif run["arm"] in self.experiment.names:
                    yield self.price([run["arm"]]) or 0.0

    def shown(self, answer: Mapping[str, Any]) -> dict[str, Any]:
        """An answer with what is left as it is planned with."""
        out = dict(answer)
        return out if out["budget"] == self.left else answers.seal({**out, "budget": dict(self.left)})

    def keep(self, runs: int, usd: float) -> None:
        """Keep some runs and dollars for later."""
        self.kept_runs, self.kept_usd = runs, usd

    def price(self, names: Sequence[str]) -> float | None:
        """What one run of each of some candidates is planned to cost, or None."""
        names = tuple(names)
        if names not in self._price:
            self._price[names] = goals.price_of(self.engine, self.experiment, self.state, names)
        return self._price[names]

    def fits(self, names: Sequence[str], price: float | None = None) -> bool:
        """Whether one more run of each of some candidates fits. `price` is their price when it was worked out."""
        if len(names) + self.kept_runs > self.left["runs_left"]:
            return False
        if price is None and self.left["usd_left"] is not None:
            price = self.price(names)
        if price is None or self.left["usd_left"] is None:
            return True
        return price + self.kept_usd <= self.left["usd_left"] + 1e-12

    def beyond(self, names: Sequence[str]) -> tuple[int, float]:
        """The runs and the dollars that are left beyond one run of each of some candidates."""
        usd = self.left["usd_left"]
        return (self.left["runs_left"] - len(names), math.inf if usd is None else usd - (self.price(names) or 0.0))

    def holds(self, names: Sequence[str]) -> int:
        """How many more runs fit, when they go round some candidates."""
        runs = max(0, self.left["runs_left"] - self.kept_runs)
        price = self.price(names) if self.left["usd_left"] is not None else None
        if not price:
            return runs
        return min(runs, max(0, int((self.left["usd_left"] - self.kept_usd) / price * len(names) + 1e-9)))
