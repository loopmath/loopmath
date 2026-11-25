"""The last runs, on the held back tasks (D18).

The verdict is asked once, when the search is over, and a candidate that qualifies there then runs on the held back
tasks, beside the base. With no base it runs beside the next one in the goal's order. About half of the budget is kept for
that: a run on each held back task says little, so each is run as often as the search ran, up to what is kept.
"""

from __future__ import annotations

import dataclasses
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

    def kept(self) -> list[str]:
        """The runs that are kept for the end. None are when the budget does not hold them at all."""
        out = self._once() * self.most
        return out if len(out) <= self.seen.purse.left["runs"] else []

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

    def said(self, found: goals.Verdict) -> goals.Verdict:
        """With no base, a verdict that rests on the held back tasks names the candidates that ran there."""
        seen = self.seen
        if seen.base is not None or found.verdict != "best":
            return found
        ran = {key[0] for key, run in seen.state.filler.items() if key[1] in self.tasks and run in seen.state.scored}
        names = [n for n in seen.names if n in ran]
        return dataclasses.replace(found, claim=f"{found.claim}, where {' and '.join(names)} ran")
