"""The budget: the cap in the config file, and the spend of the runs the log holds.

The carried `store.budget` works the spend out from a store's rows. `Spent` gives it the rows of the log's runs, each
finished, and the open runs under the home, each open. Labelling spend was onboard's, which leaves with the adapters
(D16), so there is none.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from ..store import budget as carried
from ..store import runs as R
from . import live
from .history import LogHistory


class Spent:
    """The reads `store.budget.spend` makes of a store, over the log and the open runs."""

    def __init__(self, store: Any, home: Path | None, prices: Any = None) -> None:
        self.history = LogHistory(store, home, prices)
        self.home = home

    def runs(self) -> list[dict[str, Any]]:
        """The rows of the log's runs, then each open file whose run the log does not hold yet, as open. A file whose
        run is in the log is a finish cut short after its line was written; the log's row is the one counted."""
        rows = self.history.rows()
        logged = {r.get("run") for r in rows}
        for doc in live.open_runs(self.home):
            row = R.index_row(doc)
            if row.get("run") in logged:
                continue
            row["state"] = R.OPEN
            rows.append(row)
        return rows

    def _read(self, run: str) -> dict[str, Any]:
        found = self.history.document(run)
        if found is None:
            raise KeyError(run)
        return found

    def spend_records(self) -> list[dict[str, Any]]:
        return []


def spend(store: Any, home: Path | None, period: str, now: datetime | None = None,
          prices: Any = None) -> dict[str, Any]:
    """`store.budget.spend` over the log, a run with unknown dollars priced at `prices`, the active table."""
    return carried.spend(Spent(store, home, prices), period, now)


def state(store: Any, home: Path | None, cap: float | None, period: str,
          now: datetime | None = None, prices: Any = None) -> dict[str, Any]:
    """{cap_usd, period, spent, remaining_usd, reached}, as `store.budget.budget_state` gives it."""
    s = spend(store, home, period, now, prices)
    remaining = None if cap is None else round(cap - s["usd"], 6)
    return {"cap_usd": cap, "period": period, "spent": s, "remaining_usd": remaining,
            "reached": cap is not None and s["usd"] >= cap}
