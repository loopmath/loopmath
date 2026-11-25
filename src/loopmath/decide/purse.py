"""What is left of the budget, for one who plans."""

from __future__ import annotations

import math
from typing import Any, Sequence

from ..contracts import goals
from ..contracts import state as st
from ..contracts.experiment import Experiment


class Purse:
    """`goals.left`, less what was taken and is not here yet, and less what is kept for later. A run that was taken is
    going to be paid, so what it is planned to cost is spent for a plan; `goals.left` counts such a run among the runs
    that are made and not among the dollars. With nothing taken and nothing kept, `fits` is `goals.fits`."""

    def __init__(self, experiment: Experiment, engine: Any, state: st.LoopState) -> None:
        self.experiment, self.engine, self.state = experiment, engine, state
        self.left = goals.left(experiment, state)
        self.taken = [key[0] for key in state.outstanding() if key[0] in experiment.names]
        self.kept: list[str] = []
        self._price: dict[tuple[str, ...], float | None] = {}

    def keep(self, names: Sequence[str]) -> None:
        """Keep the runs of some candidates, and their price, for later."""
        self.kept = list(names)

    def price(self, names: Sequence[str]) -> float | None:
        """What one run of each of some candidates is planned to cost, or None."""
        names = tuple(names)
        if names not in self._price:
            self._price[names] = goals.price_of(self.engine, self.experiment, self.state, names)
        return self._price[names]

    def fits(self, names: Sequence[str], price: float | None = None) -> bool:
        """Whether one more run of each of some candidates fits. `price` is their price when it was worked out."""
        if len(names) + len(self.kept) > self.left["runs_left"]:
            return False
        if price is None and self.left["usd_left"] is not None:
            price = self.price(names)
        if price is None or self.left["usd_left"] is None:
            return True
        return math.fsum([price, *self._owed()]) <= self.left["usd_left"] + 1e-12

    def _owed(self) -> list[float]:
        return [self.price(some) or 0.0 for some in (self.taken, self.kept)]

    def holds(self, names: Sequence[str]) -> int:
        """How many more runs fit, when they go round some candidates."""
        runs = max(0, self.left["runs_left"] - len(self.kept))
        price = self.price(names) if self.left["usd_left"] is not None else None
        if not price:
            return runs
        rest = self.left["usd_left"] - math.fsum(self._owed())
        return min(runs, max(0, int(rest / price * len(names) + 1e-9)))
