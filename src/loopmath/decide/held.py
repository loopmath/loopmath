"""The last runs, on the held back tasks (D18).

The verdict is asked once, when the search is over, and a candidate that qualifies there then runs on the held back
tasks, beside the base. With no base it runs beside the next one in the goal's order, and the verdict is read where both
have a score. About half of the budget is kept for that: a run on each held back task says little, so each is run as often
as the search ran, up to what is kept. What is kept is for a pair that what is left can still bring to a verdict, and
leaves the search the least number of runs of that pair.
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
LOOKS = goals.Looks(1, 1)  # with last runs the verdict is asked once, when the search is over: the policy's one look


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
        """The candidates of one run on each held back task, with the dearest one that can get a verdict as the
        candidate."""
        seen = self.seen
        others = [pair[-1] for pair in self.pairs] or [n for n in seen.names if n != seen.base] or seen.names
        other = max(others, key=lambda n: seen.purse.price([n]) or 0.0)
        return [n for n in (seen.base or other, other) for _ in self.tasks]

    def kept(self) -> tuple[int, float]:
        """The runs and the dollars that are kept for the end: as many as each task is run at most, but no more than is
        left when the search has made the least runs of the pair it is kept for, and of each one that joined where that
        fits. It is kept for the pair of the candidate that qualifies, or with none for the cheapest pair that lacks runs.
        Nothing is kept when no pair can get a verdict: the search goes on then."""
        seen, purse, whole = self.seen, self.seen.purse, self._once() * self.most
        if not self.pairs:
            return 0, 0.0
        short = [pair for pair in self.pairs if self._lacks(pair)]
        sure = goals.wants_held_back(seen.engine, seen.experiment, seen.state, looks=LOOKS) if short else None
        pair = next((p for p in self.pairs if p[-1] == sure), (short or self.pairs)[0])
        need = self._lacks(pair)
        for name in (n for n in seen.lack if n in seen.late and n not in pair):
            more = [*need, *[name] * seen.lack[name]]
            need = more if self._holds(more, pair) else need
        runs, usd = purse.beyond(need)
        return min(len(whole), runs), 0.0 if math.isinf(usd) else min(purse.price(whole) or 0.0, usd)

    @cached_property
    def pairs(self) -> list[list[str]]:
        """Each candidate after the one that it runs beside, where what is left holds the runs that they lack and one run
        of them on each held back task. The cheapest comes first."""
        seen = self.seen

        def rank(name: str) -> tuple[float, int]:
            runs = seen.lack.get(name, 0) + len(self.tasks)
            return (runs * (seen.purse.price([name]) or 0.0), runs)

        others = sorted((n for n in seen.names if n != seen.base), key=rank)
        found = [[seen.base or next((o for o in others if o != n), n), n] for n in others]
        return [pair for pair in found if self._holds(self._lacks(pair), pair)]

    def _lacks(self, pair: list[str]) -> list[str]:
        """The candidate of each run that a pair lacks."""
        return [n for n in pair for _ in range(self.seen.lack.get(n, 0))]

    def _holds(self, need: list[str], pair: list[str]) -> bool:
        """Whether what is left holds some runs, and then one of each of a pair on each held back task."""
        runs, usd = self.seen.purse.beyond([*need, *(n for n in pair for _ in self.tasks)])
        return runs >= 0 and usd >= -1e-12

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
