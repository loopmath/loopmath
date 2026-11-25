"""The priors that hold, read from the lines of the log and the files attached to them."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from ..contracts.canon import canonical
from ..contracts.experiment import Experiment
from ..contracts.interfaces import Statement
from ..contracts.lines import Line, resolve
from ..contracts.values import is_name
from ..share import import_ as share

EARLIER = "scores"  # the kind of source of a statement that was made from earlier scores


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
        """The statements of an experiment that hold, as they were written, each with its `source` and the id of its
        `line`. Earlier scores that came in twice hold once: see `select`."""
        return [{**line["statement"], "source": source_of(line["statement"]), "line": line["id"]}
                for line in select(experiment)[0]]

    def not_used(self, experiment: Experiment) -> list[tuple[Line, Line, str]]:
        """The statements of an experiment that were left out, each with the one that is used instead, and why."""
        return select(experiment)[1]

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
    """The share a file holds, or why it holds none. The runs of one are sound by the OCP rules too."""
    try:
        held = share.parse_share(data)
        problems = share.check_share(held)[:1] or share.ocp_problems(held)
    except (ValueError, RecursionError) as exc:
        return str(exc) if isinstance(exc, ValueError) else "nested too deep"
    return "; ".join(problems) if problems else held


def select(experiment: Experiment) -> tuple[list[Line], list[tuple[Line, Line, str]]]:
    """The statements of an experiment that hold, and those that do not, each with the one that holds instead and why.

    Earlier scores weigh at most as many runs as the experiment asks for before a verdict, and one import decides that
    for a candidate. Logs may be joined, so more than one import can be there: the same file on two machines, or two
    files with the scores of one candidate. Then the first one in the order of the log is used for that candidate, and
    all its lines for it, so the names that share a weight keep their shares. A statement that was made by hand, or of
    a part, or of a difference, always holds.

    A later line that says the same as one in its own import is left out too: it is a copy."""
    alike, first, said = candidates(experiment), {}, set()
    held: list[Line] = []
    left: list[tuple[Line, Line, str]] = []
    for line in experiment.priors:
        if line["event"] != "prior":
            continue
        if not is_earlier(line):
            held.append(line)
            continue
        name = line["statement"]["candidate"]
        one = alike.get(name, name)
        winner = first.setdefault(one, line)
        if import_of(line) == import_of(winner) and (one, name) not in said:
            said.add((one, name))
            held.append(line)
        else:
            left.append((line, winner, f"earlier scores of {winner['statement']['candidate']} are in already, in line "
                                       f"{winner['id']}, and a candidate takes one import of them"))
    return held, left


def is_earlier(line: Line) -> bool:
    """Whether a line states a quality of a candidate that was made from earlier scores."""
    said = line["statement"]
    return (said.get("about") == "quality" and source_of(said).get("kind") == EARLIER and is_name(said.get("candidate"))
            and said.get("versus") is None and said.get("part") is None)


def import_of(line: Line) -> tuple[Any, Any]:
    """Which import of earlier scores a line is of: the file, and when."""
    source = source_of(line["statement"])
    return str(source.get("sha256")), line["at"]


def candidates(experiment: Experiment) -> dict[str, str]:
    """By name, what stands for the candidate (D3): the parts, a part that is not named having the value of the base, or
    for a candidate with no parts its name. Two names with the same one are one candidate."""
    base = next((c.parts for c in experiment.candidates if c.base), {})
    return {c.name: "parts " + canonical({**base, **c.parts}) if c.parts else "name " + c.name
            for c in experiment.candidates}


def earlier_of(experiment: Experiment) -> list[Line]:
    """The lines that hold, of statements that were made from earlier scores."""
    return [line for line in experiment.priors if line["event"] == "prior" and is_earlier(line)]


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
