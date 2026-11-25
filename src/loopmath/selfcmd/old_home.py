"""A root folder of loopmath 0.4.6, read and never written.

Only plain reads: the store of 0.4.6 makes its folders and takes a lock, and neither is done here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..contracts.canon import canonical
from ..contracts.values import loads
from ..store import runs as stored
from ..store.config import READ_ERRORS, Config
from ..store.lock import read_jsonl
from ..store.run_names import file_stem

RECORDS = {"frontiers": ("frn_", "frontier", "loopmath.frontier/"), "checks": ("chk_", "check", "loopmath.check/"),
           "screens": ("scr_", "screen", "loopmath.screen/")}
OWN = ("log", "store", "config.toml", "lock")  # what the new program has in its root folder, and the lock
READ = ("runs", "signals", *RECORDS)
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
    return out


def _runs(out: OldHome) -> None:
    for file in sorted((out.path / "runs").glob("*.ocp.json")):
        name = file.name.removesuffix(".ocp.json")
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
        elif ident in out.runs:
            out.left.append(left("run", name, f"another file holds run {ident} too, and that one is imported"))
        elif not stored.is_finished(doc):
            out.left.append(left("run", ident, "it is open; finish it there and import again"))
        else:
            late = read_jsonl(out.path / "signals" / f"{file_stem(ident)}.jsonl")
            if late and stored.merge_signals(doc, late):  # scores that the store had not put into the document yet
                data = canonical(doc).encode("utf-8")
            out.runs[ident] = OldRun(ident, doc, data)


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
                 WHY.get(entry.name, "the import does not know it"))] if count else []
