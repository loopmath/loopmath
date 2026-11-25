"""The last runs, on the held back tasks (D18).

The verdict is asked once, when the search is over, and a candidate that qualifies there then runs on the held back
tasks, beside the base. With no base it runs beside the next one in the goal's order, and the verdict is read where both
have a score. About half of the budget is kept for that: a run on each held back task says little, so each is run as often
as the search ran, up to what is kept. What is kept leaves the search the least number of runs of a pair.
"""

from __future__ import annotations

import dataclasses
import math
from functools import cached_property
from typing import Any

from ..contracts import goals
from ..contracts import state as st
from .strategy import Block, Seen, begun, mark, missing

SHARE = 2  # the search gets this much of the budget for one part of the last runs


class Last:
    """The last runs of one experiment."""

    def __init__(self, seen: Seen) -> None:
        self.seen, self.tasks = seen, list(seen.experiment.held_back)
        self.most = self._most()
        self.found = begun(seen, self.tasks)

    @staticmethod
    def wanted(seen: Seen) -> bool:
        """Whether an experiment has last runs."""
        return seen.experiment.held_back_use == "last" and bool(seen.experiment.held_back)

    def _most(self) -> int:
        """How often each held back task is run at most: what half of the budget holds, and once at least."""
        seen, out = self.seen, self.seen.purse.left["runs"] // (SHARE * 2 * len(self.tasks))
        usd, each = seen.purse.left["usd"], seen.purse.price(self._once())
        if usd is not None and each:
            out = min(out, int(usd / (SHARE * each) + 1e-9))
        return max(1, out)

    def _once(self) -> list[str]:
        """The candidates of one run on each held back task, with the dearest one as the candidate."""
        seen = self.seen
        others = [n for n in seen.names if n != seen.base] or seen.names
        other = max(others, key=lambda n: seen.purse.price([n]) or 0.0)
        return [n for n in (seen.base or other, other) for _ in self.tasks]

    def kept(self) -> tuple[int, float]:
        """The runs and the dollars that are kept for the end: as many as each task is run at most, but no more than is
        left when the search has made the least runs of the pair that lacks the least, and of those that joined. Nothing
        is kept when that does not hold one run on each held back task: there is no verdict then, and the search goes
        on."""
        seen, purse, whole = self.seen, self.seen.purse, self._once() * self.most
        pair = self._nearest()
        lack = [n for n in pair for _ in range(seen.lack.get(n, 0))]
        late = [n for n in seen.lack if n in seen.late and n not in pair for _ in range(seen.lack[n])]
        once = [n for n in pair for _ in self.tasks]
        for need in ([*lack, *late], lack):
            runs, usd = purse.beyond(need)
            if len(once) <= runs and (purse.price(once) or 0.0) <= usd + 1e-12:
                return min(len(whole), runs), 0.0 if math.isinf(usd) else min(purse.price(whole) or 0.0, usd)
        return 0, 0.0

    def _nearest(self) -> list[str]:
        """The two candidates, the base among them, that are the cheapest to bring to their least number of runs and then
        to run on the held back tasks."""
        seen = self.seen

        def rank(name: str) -> tuple[float, int]:
            runs = seen.lack.get(name, 0) + len(self.tasks)
            return (runs * (seen.purse.price([name]) or 0.0), runs)

        others = sorted((n for n in seen.names if n != seen.base), key=rank)
        return [seen.base, *others[:1]] if seen.base is not None else others[:2]

    def missing(self) -> list[dict[str, Any]]:
        """The rest of the last runs that were begun."""
        found = missing(self.seen, self.found)
        return self.seen.hand_out([key for key, _ in found], {key: mark(one.block, one.look) for key, one in found},
                                  "held_back")

    def runs(self, name: str) -> list[dict[str, Any]]:
        """The last runs for a candidate that qualifies: repeat by repeat as far as they fit, and at least one of every
        held back task, or none."""
        seen, searched = self.seen, len(self.seen.closed)
        arms, left = self._beside(name), min(self.most, max(1, searched // (2 * len(self.tasks))))
        while left:
            block = Block(arms, tuple(st.block_name(t, j + 1) for j in range(left) for t in self.tasks))
            keys = [k for k in block.keys if seen.state.status(k) == "open"]
            if keys and seen.purse.fits([k[0] for k in keys]):
                return seen.hand_out(keys, dict.fromkeys(keys, mark(block, searched)), "held_back")
            left -= 1
        return []

    def _beside(self, name: str) -> tuple[str, ...]:
        """A candidate and the one it runs beside."""
        seen = self.seen
        if seen.base is not None:
            other: str | None = seen.base
        else:
            rank = goals.order(seen.experiment.goal)
            other = min((n for n in seen.names if n != name), key=lambda n: rank(seen.engine, n), default=None)
        return tuple(n for n in seen.names if n in (name, other))

    # The verdict with no base.

    @cached_property
    def beside(self) -> dict[str, set[str]]:
        """The candidates that each one ran beside."""
        out: dict[str, set[str]] = {}
        for one in self.found:
            for name in one.block.arms:
                out.setdefault(name, set()).update(n for n in one.block.arms if n != name)
        return out

    @cached_property
    def both(self) -> set[tuple[str, str]]:
        """Where a candidate and one that it ran beside both have a score, as (candidate, task)."""
        state = self.seen.state
        scored = {(key[0], key[1]) for key, run in state.filler.items() if run in state.scored}
        return {(name, task) for name, others in self.beside.items() for task in self.tasks
                if (name, task) in scored and any((other, task) in scored for other in others)}

    def state(self) -> st.LoopState:
        """The state that a verdict is read from. With no base, a score where the one beside has none is no score: alone
        it does not show that a candidate is the best there. A run beside nobody is no last run."""
        state = self.seen.state
        if self.seen.base is not None:
            return state
        held = {key: run for key, run in state.filler.items() if key[1] in self.tasks}
        alone = {run for key, run in held.items() if (key[0], key[1]) not in self.both}
        filler = {key: run for key, run in state.filler.items() if key not in held or key[0] in self.beside}
        return dataclasses.replace(state, filler=filler, scored=state.scored - alone, no_score=state.no_score | alone)

    def said(self, found: goals.Verdict) -> goals.Verdict:
        """With no base, a verdict that rests on the held back tasks names the candidates that ran there."""
        seen, name = self.seen, found.candidate
        if seen.base is not None or found.verdict != "best" or name is None:
            return found
        ran = {n for n, _ in self.both if n == name or n in self.beside.get(name, ())}
        names = [n for n in seen.names if n in ran]
        return dataclasses.replace(found, claim=f"{found.claim}, where {' and '.join(names)} ran")
