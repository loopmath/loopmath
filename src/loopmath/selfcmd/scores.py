"""What `score show` would give for an experiment, before any of it is written."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from ..contracts.fold import Folded, fold
from ..contracts.interfaces import Document, ScoreInput
from ..contracts.lines import Attached, Line, Snapshot, line_order
from ..contracts.state import loop_state


@dataclass
class _Held:
    """As much of a store as `loop_state` asks for, on a log that was folded in memory."""

    folded: Folded

    @property
    def as_of(self) -> dict[str, Any]:
        return self.folded.as_of

    def runs(self, experiment: str) -> list[Document]:
        return [self.folded.documents[run] for run in self.folded.of.get(experiment, ())]

    def decisions(self, experiment: str) -> list[Line]:
        return [line for line in self.folded.decisions if line.get("experiment") == experiment]


def qualities(lines: Iterable[Line], attached: Attached, prices: Any, experiment: str, scorer: Any) -> dict[str, float]:
    """The quality of each run of an experiment on the lines of a log, after the judge fit. From the state to the scorer
    this is `contracts.pipeline.look_at`, which `score show`, `next` and `describe` take, and it must stay so."""
    folded = fold(Snapshot("", sorted(lines, key=line_order)), attached, prices)
    found = folded.experiments[experiment]
    state = loop_state(_Held(folded), found)
    used = [(ident, state.runs[ident], c) for ident, c in sorted(state.counted.items()) if c.used]
    keep = {ident for ident, _, _ in used}
    given = ScoreInput(found, tuple({"id": i, "arm": r.arm, "task": r.task, "block": c.block} for i, r, c in used),
                       tuple(u for u in state.used if u["run"] in keep), tuple(state.skipped))
    return {run: value for run, (value, _) in scorer.score(given).quality.items()}
