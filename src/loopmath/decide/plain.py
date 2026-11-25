"""The plain strategy: the policy of the thin path. Every listed candidate in batches of whole blocks."""

from __future__ import annotations

from typing import Any

from ..contracts import goals
from . import search, thin
from .strategy import PLAN, Offer, Seen


class Plain:
    """Hands out the batch that is open. It needs nothing of the engine but what the thin part gives. With dollars for a
    point of quality and where the engine can say, a batch that is not worth its price gives way to a block that is."""

    def _place(self, seen: Seen) -> Any:
        return thin._place(seen.experiment, seen.engine, seen.state, fits=seen.purse.fits)

    def _runs(self, seen: Seen, place: Any) -> list[dict[str, Any]]:
        keys = [key for block in place.fit for key in block]
        return seen.hand_out(keys, dict.fromkeys(keys, PLAN))

    def begun(self, seen: Seen) -> list[dict[str, Any]]:
        """The rest of the open batch."""
        place = self._place(seen)
        return self._runs(seen, place) if place.begun else []

    def look(self, seen: Seen) -> goals.Looks | None:
        """A look comes before every new batch."""
        return self.end(seen)

    def end(self, seen: Seen) -> goals.Looks:
        """The look that closes the last batch."""
        return thin._looks(seen.experiment, seen.engine, seen.state, self._place(seen))

    def offer(self, seen: Seen) -> Offer:
        """The next batch, or what comes in its place."""
        place = self._place(seen)
        out = Offer(self._runs(seen, place), [key[0] for key in place.first])
        other = None
        if out.runs:
            out.value, other = search.of_batch(seen, [key for block in place.fit for key in block])
        return out if other is None else other
