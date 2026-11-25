"""The priors that hold, read from the lines of the log and the files attached to them."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from ..contracts.canon import canonical
from ..contracts.experiment import Experiment
from ..contracts.interfaces import Statement
from ..contracts.lines import Line, line_id, resolve
from ..contracts.values import is_name
from ..harness_runs.rows import run_id_for
from ..share import export
from ..share import import_ as share
from . import state

EARLIER = "scores"  # the kind of source of a statement that was made from earlier scores
OURS = "holds runs that are in the log already"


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
    """Implements `PriorSource`, on a log. What counts of it is chosen in one place for each kind: `select` for the
    statements, `_files` for the shared priors. `home` is the root folder, where the salt of what was exported is kept.
    It is looked for above the folders of the log too, each time, since the salt may come later."""

    def __init__(self, log: Any, home: Path | None = None) -> None:
        self.log, self._home = log, home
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
        for line, held in self._files(experiment):
            more = {"problem": held} if isinstance(held, str) else {
                "source": share.org_node(held["org_hash"]), "created_at": held["created_at"], "runs": len(held["runs"])}
            out.append(Shared(line["id"], line["at"], line.get("experiment"), line["document"]["sha256"], **more))
        return out

    def documents(self, experiment: Experiment | None = None) -> list[tuple[str, dict[str, Any]]]:
        """The runs of those shared priors, as OCP documents, each with its source. A run that several files hold is
        there once, as it was shared last."""
        files = [held for _, held in self._files(experiment) if isinstance(held, dict)]
        return [(doc["run"]["ext"][share.EXT_KEY]["source"], doc) for doc in share.runs_of(files)]

    def _files(self, experiment: Experiment | None) -> list[tuple[Line, dict[str, Any] | str]]:
        """The shared files that were imported, each with the share it holds, or with why it is not used: it holds none,
        or it holds our own runs, which logs that were joined can bring in."""
        imports = self._imports(experiment)
        if not imports:
            return []
        is_ours = owner(homes_of(self.log, self._home), (x for line in self.log.read(("run",)) for x in run_ids(line)))
        out = []
        for line in imports:
            held = self._file(line)
            out.append((line, OURS if isinstance(held, dict) and is_ours(held) else held))
        return out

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


def run_ids(line: Line) -> set[str]:
    """The ids the document of a run line can have: that of the line, of a document attached to it, and of the row as
    `contracts.project` turns it into one."""
    row = {k: v for k, v in line.items() if k not in ("chosen", "document", "replaces")}
    if line.get("experiment") is not None:
        row.pop("outcome", None)
    if isinstance(row.get("harness"), str):
        del row["harness"]
    return {line_id(line), run_id_for(line), run_id_for(row)}


def homes_of(log: Any, home: Path | None = None) -> list[Path]:
    """The root folders with a salt of what was exported: `home`, and for each folder the log is read from the nearest one
    above it. A home that never exported has none."""
    found = [] if home is None else [home]
    for folder in getattr(log, "folders", ()):
        found += [p for p in Path(folder).parents if export.salt_path(p).is_file()][:1]
    return [p for p in dict.fromkeys(found) if export.salt_path(p).is_file()]


def owner(homes: Iterable[Path], runs: Iterable[str]) -> Callable[[dict[str, Any]], bool]:
    """Whether a share is of one of these root folders, for a share at a time: it is of its organization, or one of its
    runs is one of these by the id the salt there gives it. The salt stays when the organization is set or renamed.
    Nothing is made, and where nothing was exported nothing is ours."""
    marks, ids = [], None
    for home in homes:
        try:
            salt, org = export.load_salt(home), export.store_org(home)
        except (OSError, ValueError):
            continue
        ids = set(runs) if ids is None else ids
        marks.append((export.org_hash(salt, org), {export.hashed(salt, "run", run) for run in ids}))
    return lambda held: any(held["org_hash"] == mine or any(doc["run"]["id"] in known for doc in held["runs"])
                            for mine, known in marks)


def select(experiment: Experiment) -> tuple[list[Line], list[tuple[Line, Line, str]]]:
    """The statements of an experiment that hold, and those that do not, each with the one that holds instead and why.

    Earlier scores weigh at most as many runs as the experiment asks for before a verdict, and one import decides that
    for a candidate. Logs may be joined, so more than one import can be there: the same file on two machines, or two
    files with the scores of one candidate. Then the first one in the order of the log is used for that candidate, and
    all its lines for it, so the names that share a weight keep their shares. A statement that was made by hand, or of
    a part, or of a difference, always holds.

    A later line that says the same as one in its own import is left out too: it is a copy. An import that was written
    with more weight than a candidate may have, under an older rule, is capped here, and its log line stays as it is."""
    alike, first, said = candidates(experiment), {}, set()
    held: list[Line] = []
    together: dict[str, list[int]] = {}  # by candidate, where in `held` its earlier scores are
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
            together.setdefault(one, []).append(len(held))
            held.append(line)
        else:
            left.append((line, winner, f"earlier scores of {winner['statement']['candidate']} are in already, in line "
                                       f"{winner['id']}, and a candidate takes one import of them"))
    for places in together.values():
        weights = [state.weight(held[i]["statement"]) for i in places]
        total = sum(weights)
        if total > experiment.min_runs * (1 + 1e-9):  # what is at the limit but for a rounding is left as it is
            for i, each in zip(places, weights):
                sd = state.sd_worth(each * experiment.min_runs / total)
                held[i] = {**held[i], "statement": {**held[i]["statement"], "sd": sd}}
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
