"""The priors that hold, read from the lines of the log and the files attached to them."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from ..contracts.experiment import Experiment
from ..contracts.interfaces import Statement
from ..contracts.lines import Line, resolve
from ..share import import_ as share


@dataclass(frozen=True)
class Shared:
    """A shared prior that is active: the line that imported it, and what its file says of itself. A file that is no
    shared prior has a `problem` and adds no run."""

    line: str
    at: str
    experiment: str | None  # None: it holds for every experiment
    sha256: str
    source: str | None = None  # `shared:` and the hash of the organization
    created_at: str | None = None
    runs: int = 0
    problem: str | None = None


class Priors:
    """Implements `PriorSource`, on a log."""

    def __init__(self, log: Any) -> None:
        self.log = log
        self._read: dict[str, dict[str, Any] | str] = {}  # by sha256: a share, or why the file is none

    def statements(self, experiment: Experiment) -> list[Statement]:
        """The statements of an experiment, as they were written, each with its `source` and the id of its `line`."""
        return [{**line["statement"], "source": source_of(line["statement"]), "line": line["id"]}
                for line in experiment.priors if line["event"] == "prior"]

    def shared(self, experiment: Experiment | None = None) -> list[Shared]:
        """The shared priors that are active: for an experiment, or with none, those that hold for every one."""
        out = []
        for line in self._imports(experiment):
            sha, held = line["document"]["sha256"], self._file(line)
            more = {"problem": held} if isinstance(held, str) else {
                "source": share.org_node(held["org_hash"]), "created_at": held["created_at"], "runs": len(held["runs"])}
            out.append(Shared(line["id"], line["at"], line.get("experiment"), sha, **more))
        return out

    def documents(self, experiment: Experiment | None = None) -> list[tuple[str, dict[str, Any]]]:
        """The runs of those shared priors, as OCP documents, each with its source. A run that several files hold is
        there once, as it was shared last."""
        files = [held for line in self._imports(experiment) if isinstance(held := self._file(line), dict)]
        return [(doc["run"]["ext"][share.EXT_KEY]["source"], doc) for doc in share.runs_of(files)]

    def _imports(self, experiment: Experiment | None) -> list[Line]:
        if experiment is not None:
            return [line for line in experiment.priors if line["event"] == "prior_import"]
        return [line for line in in_force(self.log).values()
                if line["event"] == "prior_import" and line.get("experiment") is None]

    def _file(self, line: Line) -> dict[str, Any] | str:
        sha = line["document"]["sha256"]
        if sha not in self._read:  # what a sha256 names never changes
            data = self.log.attached(sha)
            if data is None:
                return "its file is not in the log"
            self._read[sha] = share_of(data)
        return self._read[sha]


def share_of(data: bytes) -> dict[str, Any] | str:
    """The share a file holds, or why it holds none."""
    try:
        held = share.parse_share(data)
        problems = share.check_share(held)
    except (ValueError, RecursionError) as exc:
        return str(exc) if isinstance(exc, ValueError) else "nested too deep"
    return problems[0] if problems else held


def source_of(statement: Statement) -> dict[str, Any]:
    """Where a statement comes from. One that names nothing was stated by hand."""
    source = statement.get("source")
    return dict(source) if isinstance(source, Mapping) else {"kind": "stated"} if source is None else {
        "kind": "stated", "why": str(source)}


def in_force(log: Any) -> dict[str, Line]:
    """The `prior` and `prior_import` lines of a log that hold, by id, in the order of the log. A line that removes one
    names the same experiment, or none like it, so one pass over all of them does what `contracts.experiment.read` does
    for each experiment."""
    held: dict[str, Line] = {}
    for line in setup(log):
        if line["event"] in ("prior", "prior_import"):
            held[line["id"]] = line
        elif line["event"] == "prior_remove":
            held.pop(line["target"], None)
    return held


def setup(log: Any) -> list[Line]:
    """The experiment lines of a log that can be used, by time then id."""
    return resolve(log.read(("experiment",))).setup
