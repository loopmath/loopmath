"""The history of the log, in the form the carried `recommend` code reads (`recommend.storeread.StoreHistory`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator, Mapping

from ..contracts import cost
from ..store import runs as R

PICK = "pick"


def pick_answers(store: Any) -> list[dict[str, Any]]:
    """The answers of the picks in the log, the newest first."""
    lines = [d for d in store.decisions(None) if d.get("did") == PICK and isinstance(d.get("answer"), Mapping)]
    return [dict(d["answer"]) for d in reversed(lines)]


def row_of(document: Mapping[str, Any]) -> dict[str, Any]:
    """The history row of a run of the log. Every run in the log is finished, and its dollars are those the store
    worked out for it (`contracts.cost.run_usd`). When those are unknown, the budget still reads what the carried index
    gave: the sum over the priced attempts and the count of the rest (`store.runs.run_cost`)."""
    doc = dict(document)
    row = R.index_row(doc)
    run = doc.get("run") or {}
    usd, _ = cost.run_usd(doc)
    known, missing = usd, 0
    if usd is None:
        part = R.run_cost(doc)
        known, missing = (part["usd_known"] if part["priced"] else None), max(1, part["unpriced"])
    row.update(state=R.FINISHED, finished_at=run.get("ended_at") or row.get("started_at"), cost_usd=usd,
               cost_usd_known=known, attempts_not_costed=missing)
    if "tokens" not in row:
        row["tokens"] = R.run_cost(doc)["tokens"]
    return row


class LogHistory:
    """The runs of the store, by time then id, and the picks of the log. `home` is the root folder, where the user's
    workflows are; it may be None."""

    def __init__(self, store: Any, home: Path | None) -> None:
        self.store = store
        self.home = None if home is None else Path(home)
        self._documents: dict[str, Mapping[str, Any]] | None = None

    def documents(self) -> dict[str, Mapping[str, Any]]:
        if self._documents is None:
            held: dict[str, Mapping[str, Any]] = {}
            for doc in self.store.runs(None):
                ident = (doc.get("run") or {}).get("id")
                if isinstance(ident, str):
                    held[ident] = doc
            self._documents = held
        return self._documents

    def rows(self) -> list[dict[str, Any]]:
        return [row_of(doc) for doc in self.documents().values()]

    def document(self, run: Any) -> Any:
        doc = self.documents().get(run) if isinstance(run, str) else None
        return None if doc is None else dict(doc)

    def answers(self, limit: int = 200) -> Iterator[Any]:
        yield from pick_answers(self.store)[:limit]
