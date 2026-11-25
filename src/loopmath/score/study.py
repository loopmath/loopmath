"""Judge studies: what a log holds of one, the lines that a log needs for one, and the folder that the tools read.

`eval/adapters/log.py` says which line holds what. Here it is given a log, a store and folders. Nothing of a study is
kept outside the log: the folder of `work` is made again from it every time, and only a fit stays in it.
"""

from __future__ import annotations

import contextlib
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import quote

from ..contracts import LOG_SCHEMA
from ..contracts.canon import canonical, sha256
from ..contracts.lines import AppendReport, new_id, plan_append
from ..contracts.state import LOG_KEY, readings_of
from ..contracts.times import order
from ..contracts.values import loads
from ..eval import contracts as C
from ..eval import scores
from ..eval.adapters import log as adapter
from ..eval.adapters.log import Tables

STUDIES = "studies"  # the folder, under the root folder, of the studies that were worked on
RUBRIC, JUDGES, VALUE, FIT = "rubric.json", "judges.json", "value.json", "fit.json"
DOCUMENTS = ((RUBRIC, "rubric", C.SCHEMA_RUBRIC), (JUDGES, "judges", C.SCHEMA_JUDGES), (VALUE, "value", C.SCHEMA_VALUE))
TABLES = ((C.RUNS_FILE, "runs", C.SCHEMA_RUNS), (C.SCORES_FILE, "scores", C.SCHEMA_SCORES),
          (C.PAIRS_FILE, "pairs", C.SCHEMA_PAIRS), (C.ITEMS_FILE, "items", C.SCHEMA_ITEMS))
_PLAIN = re.compile(r"[a-z0-9_-][a-z0-9_.-]{0,60}")  # a folder that has the name of its study


class NoStudy(LookupError):
    """There is no such study in the log."""


class Refused(ValueError):
    """What was given is no study. `problems` says why, a line for each."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = problems


@dataclass
class Plan:
    """What an import appends: the definition as it is attached, its lines, and how many of each there are."""

    definition: bytes
    lines: list[dict] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)


# What a log holds.

def known(store: Any) -> dict[str, list[dict]]:
    """The events of every study in the log by its id, the newest last. Each names a definition of the study."""
    out: dict[str, list[dict]] = {}
    for experiment in (None, *(e.id for e in store.experiments())):
        for line in store.setup_lines(experiment):
            if line["event"] == "study":
                out.setdefault(line["study"], []).append(line)
    return {study: sorted(out[study], key=lambda x: order(x.get("at"), x["id"])) for study in sorted(out)}


def definition(log: Any, study: str, events: list[dict]) -> tuple[Any, dict[str, list[str]]]:
    """A study's definition, made of all that its events name, and the ids of the rows that they disagree on."""
    shas = list(dict.fromkeys(event["document"]["sha256"] for event in reversed(events)))
    return adapter.join([_attached(log, study, sha) for sha in reversed(shas)])


def _attached(log: Any, study: str, sha: str) -> Any:
    data = log.attached(sha)
    if data is None:
        raise Refused([f"the definition of the study {study!r} is not in the log: the attached document {sha}"])
    try:
        return loads(data.decode("utf-8"))
    except ValueError as exc:
        raise Refused([f"the definition of the study {study!r} is not JSON: {exc}"]) from None


def tables(store: Any, log: Any, study: str) -> Tables:
    """The tables of a study. Two logs that hold the same lines give the same tables, whatever the order."""
    events = known(store).get(study)
    if not events:
        raise NoStudy(study)
    return _tables(store, study, *definition(log, study, events))


def _documents(store: Any) -> dict[str, Any]:
    return {d["run"]["ext"][LOG_KEY]["run"]: d for d in store.runs(None)}


def _tables(store: Any, study: str, defined: Any, unlike: dict[str, list[str]]) -> Tables:
    documents = _documents(store)
    readings = [r for d in documents.values() for r in readings_of(d) if r.get("study") == study]
    return adapter.tables(study, defined, documents, readings, unlike)


def read_twice(found: Tables) -> bool:
    """Whether some run of a study was read by two judges, on one component of one step."""
    seen: dict[tuple, str] = {}
    return any(seen.setdefault((r["run"], r["step"], r["component"]), r["judge"]) != r["judge"] for r in found.scores)


# What a log needs.

def plan(store: Any, log: Any, study: str, given: Tables, at: str, allow_simulated: bool = False) -> Plan:
    """What an import of a study appends. What the log holds already is not written again, and the study as it would be
    afterwards is checked first: an import is taken whole or refused."""
    if not allow_simulated and any(row["simulated"] for row in given.runs):
        raise Refused(["the study has simulated runs; --allow-simulated takes them"])
    events = known(store).get(study) or []
    before, unlike = definition(log, study, events) if events else (None, {})
    old = _tables(store, study, before, unlike) if events else Tables(given.rubric, given.judges)
    after = Tables(given.rubric, given.judges, given.value if given.value is not None else old.value)
    new = Tables(given.rubric, given.judges, given.value)
    problems = []
    for file, name, schema in TABLES:
        key, held = C.LINE_KEY[schema], getattr(old, name)
        problems += [f'{file}: "{row[key]}": {adapter.UNLIKE}; give it a new {key}'
                     for row in getattr(given, name) if row[key] in unlike.get(name, ())]
        setattr(after, name, adapter.merge(held, getattr(given, name), name, key))
        ids = {row[key] for row in held}
        setattr(new, name, [row for row in getattr(given, name) if name in ("runs", "items") or row[key] not in ids])
    problems = problems or problems_of(after)
    if problems:
        raise Refused(problems)
    made = adapter.to_lines(study, new, before, _documents(store))
    data = canonical(made.definition).encode("utf-8")
    out = Plan(data, [*made.runs, *made.scores],
               {"runs": len(made.runs), "scores": len(new.scores), "pairs": len(new.pairs)})
    if before is None or not adapter.same(made.definition,
                                          adapter.to_lines(study, adapter.definition_of(before)).definition):
        left = {e["id"]: e["reason"] for e in _tables(store, study, made.definition, unlike).not_used} if events else {}
        gone = sorted(left.keys() - {e["id"] for e in old.not_used})
        if gone:
            raise Refused([f"the new definition would leave out {len(gone)} of the {len(old.scores) + len(old.pairs)} "
                           f"readings of the study, such as {gone[0]!r}: {left[gone[0]]}; import it as a study of "
                           "another id"])
        event = {"schema": LOG_SCHEMA, "kind": "experiment", "event": "study", "study": study,
                 "document": {"sha256": sha256(data)}, "at": at}
        out.lines.insert(0, {**event, "id": new_id("e_", event)})
    return out


def append(log: Any, made: Plan, stamp: str) -> AppendReport:
    """Append what a plan says, all of it or nothing: a line that the log would refuse refuses the plan, and a log that
    is not the one the plan was made of, by its stamp, moved."""
    snapshot = log.snapshot()
    if snapshot.stamp != stamp:
        return AppendReport(moved=True, stamp=snapshot.stamp)
    ours = sha256(made.definition)
    _, items = plan_append(snapshot, made.lines, lambda sha: made.definition if sha == ours else log.attached(sha))
    refused = [f"{item.kind or 'line'} {item.id}: {item.reason}" for item in items if item.status == "refused"]
    if refused:
        raise Refused(refused)
    if any(line.get("event") == "study" for line in made.lines):
        log.attach(made.definition)
    return log.append(made.lines, expect=stamp)


def problems_of(found: Tables) -> list[str]:
    """What is wrong with a study, a line for each problem."""
    study = C.Study(Path("."), found.runs, found.scores, found.pairs, found.items)
    return [entry["message"] for entry in scores.check_study(study, found.rubric, found.judges)["problems"]]


# Folders.

def read_folder(folder: str | Path, rubric: str | None = None, judges: str | None = None,
                value: str | None = None) -> Tables:
    """The study of a folder. Its rubric, its judges and its value file are in it, unless they are named."""
    folder = Path(folder)
    study = C.read_study(folder)
    out = Tables(C.read_document(rubric or folder / RUBRIC, C.SCHEMA_RUBRIC),
                 C.read_document(judges or folder / JUDGES, C.SCHEMA_JUDGES),
                 runs=study.runs, scores=study.scores, pairs=study.pairs, items=study.items)
    if value is not None or (folder / VALUE).is_file():
        out.value = C.read_document(value or folder / VALUE, C.SCHEMA_VALUE)
    return out


def write_folder(folder: str | Path, found: Tables, every: bool = False) -> list[str]:
    """Write a study as a folder; the names of its files. `every` writes a table that has no rows too."""
    folder, written = Path(folder), []
    folder.mkdir(parents=True, exist_ok=True)
    for file, name, _ in DOCUMENTS:
        if getattr(found, name) is not None:
            C.write_document(folder / file, getattr(found, name))
            written.append(file)
        elif every:
            (folder / file).unlink(missing_ok=True)  # of a definition that the log had before
    for file, name, schema in TABLES:
        if every or getattr(found, name) or name in ("runs", "scores"):
            C.write_lines(folder / file, schema, getattr(found, name))
            written.append(file)
    return written


@contextlib.contextmanager
def work(home: str | Path | None, study: str, found: Tables) -> Iterator[Path]:
    """The folder of a study that the tools read, made again from the log. A fit that was made in it stays, unless there
    is no root folder."""
    if home is None:
        with tempfile.TemporaryDirectory() as folder:
            write_folder(folder, found, every=True)
            yield Path(folder)
        return
    folder = Path(home) / STUDIES / folder_name(study)
    write_folder(folder, found, every=True)
    yield folder


def folder_name(study: str) -> str:
    """The name of a study's folder. No two studies share one, also where upper and lower case are the same."""
    if _PLAIN.fullmatch(study):
        return study
    return f"{quote(study, safe='')[:60]}.{sha256(study.encode('utf-8'))[:12]}"


def counts_of(found: Tables) -> dict[str, int]:
    """How many rows of each table a study has."""
    return {name: len(getattr(found, name)) for _, name, _ in TABLES}
