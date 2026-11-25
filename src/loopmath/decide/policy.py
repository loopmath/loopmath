"""The policy behind `next`, for any number of candidates.

It asks a strategy what the search would run next, and does the rest. What was begun is finished first, with no look.
Runs that are not here yet are waited for before a look, and before a new block when nobody took them. A look asks
`contracts.goals` for the verdict; no verdict is stated here.
"""

from __future__ import annotations

from typing import Any

from ..contracts import answers, goals
from ..contracts import state as st
from ..contracts.experiment import Experiment
from .held import Last
from .plain import Plain
from .purse import Purse, planned
from .search import Search, dollars, full
from .strategy import Offer, Seen, Strategy
from .thin import _wait

SPENT = "what is left of the budget does not hold one more block"
KEPT = "what is left of the budget is kept for the last runs on the held back tasks"
NOT_HELD = "what is left of the budget does not hold the last runs on the held back tasks"
MADE = "the last runs on the held back tasks are made"
REST = "they are the rest of a block that was begun"
CHECK = "they are the last runs, which a verdict is read on"


class Policy:
    """Two candidates are run by the plain strategy, until a block of the search came in the place of a batch. More are
    searched by value, where the engine can say what a block would tell. `strategy` puts another one in the place of
    both."""

    def __init__(self, strategy: Strategy | None = None) -> None:
        self.strategy = strategy

    def next(self, experiment: Experiment, engine: Any, state: st.LoopState) -> dict[str, Any]:
        """What to do next."""
        made = answers.decided(experiment, engine, state)
        if made is not None:
            return Purse(experiment, engine, state).shown(made)
        return _Turn(Seen(experiment, engine, state), self.strategy).answer()


class _Turn:
    """One answer."""

    def __init__(self, seen: Seen, strategy: Strategy | None) -> None:
        self.seen = seen
        self.last = Last(seen) if Last.wanted(seen) else None
        many = len(seen.names) > 2 or (dollars(seen) is not None and bool(seen.blocks))
        self.strategy: Strategy = strategy or (Search() if many and full(seen) else Plain())

    def answer(self) -> dict[str, Any]:
        """What to do next, when nothing is decided."""
        seen, last = self.seen, self.last
        if last is not None and last.found:  # the search is over
            rest = self._run(last.missing(), self._why(CHECK)) or self._wait()
            if rest is not None:
                return rest
            offer = self.strategy.offer(seen) if seen.late else Offer()
            return (self._offered(offer) if offer.owed else None) or self._end(MADE)
        if last is not None:
            seen.purse.keep(*last.kept())
        begun = self._run(self.strategy.begun(seen), self._why(REST))
        if begun is not None:
            return begun
        due = None if last is not None else self.strategy.look(seen)
        if (seen.waiting and not seen.taken) or (due is not None and (seen.waiting or seen.taken)):
            return self._wait()
        offer = self.strategy.offer(seen)
        if seen.taken:
            return self._offered(offer) or self._wait()
        if last is not None:
            return (None if offer.ended else self._offered(offer)) or self._end(offer.ended)
        if (due is None or offer.owed) and offer.runs and offer.ended is None:
            return self._offered(offer)
        found = goals.verdict(seen.engine, seen.experiment, seen.state, ended=offer.ended, block=offer.first,
                              looks=due or self.strategy.end(seen))
        if found is not None:
            return self._stop(found)
        return self._offered(offer) or self._end(SPENT)

    def _run(self, runs: list[dict[str, Any]], value: dict[str, Any] | None = None) -> dict[str, Any] | None:
        return self._make(action="run", runs=runs, value=value) if runs else None

    def _why(self, text: str) -> dict[str, Any] | None:
        """Why some runs have no worth in dollars, where the experiment gives dollars."""
        return None if self.seen.experiment.usd_per_point is None else {"usd": None, "why": text}

    def _offered(self, offer: Offer) -> dict[str, Any] | None:
        return self._run(offer.runs, offer.value)

    def _wait(self) -> dict[str, Any] | None:
        wait = _wait(self.seen.state)
        return self._make(action="wait", wait=wait) if wait is not None else None

    def _stop(self, found: goals.Verdict) -> dict[str, Any]:
        return self._make(action="stop", stop=self.last.said(found) if self.last is not None else found)

    def _make(self, **more: Any) -> dict[str, Any]:
        about = self.seen.experiment, self.seen.engine, self.seen.state
        return self.seen.purse.shown(answers.next_answer(*about, numbers=planned(*about, more.get("runs", ())), **more))

    def _end(self, ended: str | None) -> dict[str, Any]:
        """The look at the end of the search, and what it leads to. With held back tasks it is the only one, and those
        that qualify run on them. `ended`: why there are no more runs, when the budget is not the reason."""
        seen, last, looks, state = self.seen, self.last, goals.Looks(1, 1), self.seen.state
        if last is None:
            looks = self.strategy.end(seen)
        else:
            seen.purse.keep(0, 0.0)
            state = last.state()
            name = goals.wants_held_back(seen.engine, seen.experiment, state, looks=looks)
            runs = last.runs(name) if name is not None else []
            if runs:
                return self._make(action="run", runs=runs, value=self._why(CHECK))
            ended = NOT_HELD if name is not None else ended or (KEPT if last.kept()[0] else SPENT)
        found = goals.verdict(seen.engine, seen.experiment, state, ended=ended, looks=looks)
        assert found is not None  # it is, whenever a reason to end is given
        return self._stop(found)
