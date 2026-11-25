"""A root folder of loopmath 0.4.6, read and never written.

Only plain reads: the store of 0.4.6 makes its folders and takes a lock, and neither is done here.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..contracts.canon import canonical
from ..contracts.project import document_problems
from ..contracts.values import loads
from ..store import runs as stored
from ..store.config import READ_ERRORS, Config
from ..store.run_names import file_stem

RECORDS = {"frontiers": ("frn_", "frontier", "loopmath.frontier/"), "checks": ("chk_", "check", "loopmath.check/"),
           "screens": ("scr_", "screen", "loopmath.screen/")}
OWN = ("log", "store", "config.toml", "lock")  # what the new program has in its root folder, and the lock
READ = {"runs": "*.ocp.json", "signals": "*.jsonl",  # the folders that are read, and the files that are read in them
        **{folder: f"{prefix}*.json" for folder, (prefix, _, _) in RECORDS.items()}}
# Why what else 0.4.6 keeps is not imported.
WHY = {
    "receipts": "a receipt says what one finished run showed; what it was made from is in the run",
    "recs": "a recommendation is an answer, and answers are made again from the log",
    "fits": "a fit is made again from the log",
    "views": "a page is made again",
    "cache": "a cache is made again",
    "workflows": "a run's document holds the workflow it ran; the log has no line for a workflow alone",
    "priors": "a shared prior is a file of its own: import it as a prior",
    "share": "what was shared from that folder stays there",
    "spend.jsonl": "the log has no line for dollars that were spent outside a run",
    "harness": "the library of harness pieces is no run; it stays there",
    "config.toml": "settings are not copied; set what you still want with self config set",
}
UNKNOWN = "the import does not know it"


@dataclass
class OldRun:
    """One finished run: its document, and the bytes that are attached to the log."""

    id: str
    doc: dict[str, Any]
    data: bytes


@dataclass
class OldHome:
    """What a root folder of 0.4.6 holds. `left` is what cannot be imported, as `{what, id, why}`."""

    path: Path
    runs: dict[str, OldRun] = field(default_factory=dict)
    records: dict[str, list[dict[str, Any]]] = field(default_factory=dict)  # by the folder: frontiers, checks, screens
    config: Config | None = None
    left: list[dict[str, str]] = field(default_factory=list)


class NotAHome(ValueError):
    """The folder is no root folder of 0.4.6."""


def left(what: str, ident: str, why: str) -> dict[str, str]:
    """One thing that is not imported."""
    return {"what": what, "id": ident, "why": why}


def holds(path: Path, folder: Path) -> bool:
    """Whether a folder, which need not be there, lies in an old home. Its own folder `log` may: the new program's log is
    there when both have one root folder (D24)."""
    real = folder.expanduser().resolve()
    if real == path.resolve() / "log":
        return False
    return any(p.exists() and p.samefile(path) for p in (real, *real.parents))


def read(path: Path, *, here: bool = False) -> OldHome:
    """Read a root folder of 0.4.6. `here` when it is the new program's root folder too, and so its own log, store and
    settings are in it."""
    if not path.is_dir():
        raise NotAHome(f"there is no folder {path}")
    if not any((path / name).is_dir() for name in ("runs", *RECORDS)):
        raise NotAHome(f"{path} is no root folder of loopmath 0.4: it has no runs folder")
    out = OldHome(path)
    try:
        out.config = Config.load(path / "config.toml")
    except READ_ERRORS as exc:
        out.left.append(left("settings", "config.toml", f"it cannot be read, so a rule it names is not known: {exc}"))
    _runs(out)
    for folder, (prefix, what, schema) in RECORDS.items():
        out.records[folder] = []
        for file in sorted((path / folder).glob(f"{prefix}*.json")):
            _record(out, file, folder, what, schema)
    for entry in sorted(path.iterdir(), key=lambda p: p.name):
        if entry.name in READ or entry.name.startswith(".") or (here and entry.name in OWN) or entry.name == "lock":
            continue
        out.left += _rest(entry)
    for folder, pattern in READ.items():
        read_here = set((path / folder).glob(pattern))
        out.left += [left("file", f"{folder}/{entry.name}", WHY["cache"] if entry.suffix == ".npz" or
                          (folder, entry.name) == ("runs", "index.jsonl") else UNKNOWN)
                     for entry in sorted((path / folder).glob("*"))
                     if entry not in read_here and not entry.name.startswith(".")]
    return out


def _runs(out: OldHome) -> None:
    late = {file.stem: file for file in sorted((out.path / "signals").glob("*.jsonl"))}
    given: set[str] = set()  # the names of the files of late scores that belong to a run of the folder
    for file in sorted((out.path / "runs").glob("*.ocp.json")):
        name = file.name.removesuffix(".ocp.json")
        given.add(name)
        try:
            data = file.read_bytes()
            doc = loads(data.decode("utf-8"))
        except (OSError, ValueError, RecursionError) as exc:
            out.left.append(left("run", name, f"its file cannot be read: {exc}"))
            continue
        run = doc.get("run") if isinstance(doc, dict) else None
        ident = run.get("id") if isinstance(run, dict) else None
        if not isinstance(ident, str) or not ident:
            out.left.append(left("run", name, "its file holds no run"))
            continue
        given.add(file_stem(ident))
        problems = [] if ident in out.runs else document_problems(doc)  # before anything in it is read
        if ident in out.runs:
            out.left.append(left("run", name, f"another file holds run {ident} too, and that one is imported"))
        elif problems:
            out.left.append(left("run", ident, f"the log cannot hold it: {'; '.join(problems)}"))
        elif not stored.is_finished(doc):
            out.left.append(left("run", ident, "it is open; finish it there and import again"))
        else:
            if file_stem(ident) in late:
                doc, data = _with_late(out, doc, data, late.pop(file_stem(ident)))
            out.runs[ident] = OldRun(ident, doc, data)
    for name in late:
        out.left.append(left("signals", name, "its run is not imported, so its scores are not either" if name in given
                             else "there is no run of that name in that folder to hold its scores"))


def _with_late(out: OldHome, doc: dict[str, Any], data: bytes, file: Path) -> tuple[dict[str, Any], bytes]:
    """A run with the scores that the store had not put into its document yet. A line that is none is listed."""
    try:
        lines = file.read_bytes().split(b"\n")
    except OSError as exc:
        out.left.append(left("signals", file.stem, f"its file cannot be read: {exc}"))
        return doc, data
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        why = None
        try:
            signal = loads(line.decode("utf-8"))
            if isinstance(signal, dict) and isinstance(signal.get("id"), str):
                found = copy.deepcopy(doc)
                if stored.merge_signals(found, [signal]):
                    why = "; ".join(document_problems(found)) or None
                    if why is None:
                        doc, data = found, canonical(found).encode("utf-8")
            else:
                why = "it is no score"
        except (ValueError, RecursionError) as exc:
            why = str(exc)
        if why is not None:
            out.left.append(left("signals", f"{file.stem} line {number}", f"the line cannot be read: {why}"))
    return doc, data


def _record(out: OldHome, file: Path, folder: str, what: str, schema: str) -> None:
    try:
        rec = loads(file.read_text("utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        out.left.append(left(what, file.stem, f"its file cannot be read: {exc}"))
        return
    if not isinstance(rec, dict) or not str(rec.get("schema", "")).startswith(schema):
        out.left.append(left(what, file.stem, f"its file is no {schema.rstrip('/')} record"))
        return
    out.records[folder].append(rec)


def _rest(entry: Path) -> list[dict[str, str]]:
    """A file or a folder the import does not read, with the number of things in it. An empty one is not named."""
    if entry.is_dir():
        count = sum(1 for _ in entry.iterdir())
        name = f"{entry.name}/ ({count})"
    else:
        count, name = 1, entry.name
    return [left("folder" if entry.is_dir() else "file", name,
                 WHY.get(entry.name, UNKNOWN))] if count else []
