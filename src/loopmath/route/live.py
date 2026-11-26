"""Open runs: kept under the home, outside the log, until they finish (D1). At finish, one run line with its document
goes into the log.

An open run is the OCP 0.4 document that `route start` made (`store.runs.new_doc`), in `<home>/route/open/<run>.json`.
`finish` closes it as the carried finish does: the attempts that were observed stay as they are, a piece still queued or
working takes the state of its last attempt or is canceled, the signals and dollars that were given are added, and the
reported status is kept in the document for the run line. Then the OCP check runs; a run that fails it stays open. The
closed document is written back first, then attached, then its line appended, and last the file moves to
`<home>/route/finished/`. So a finish that stops half way is finished by running it again: the closed document is used
as it was written. One finish of a run runs at a time, under a lock of its own.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

from ..contracts import cost
from ..contracts.lines import line_id
from ..harness_runs import rows
from ..store import runs as R
from ..store.ids import new_id, parse_ts

OPEN, FINISHED, LOCKS = ("route", "open"), ("route", "finished"), ("route", "locks")
OCP = "0.4"  # the version of the run documents route writes (D20)
LOCK_TIMEOUT_S = 30.0
STATUSES = ("done", "failed")
VERDICTS = ("accept", "reject", "pass", "fail", "error")
TIERS = ("verified", "reported")


class NotOpen(KeyError):
    """No open run has this id."""


@dataclass
class Finished:
    """What a finish wrote: the run line, the closed document, and whether an earlier finish had closed it."""

    line: dict[str, Any]
    document: dict[str, Any]
    again: bool
    written: str  # `written` or `unchanged`


# ---------------------------------------------------------------- the folder
def folder(home: Any, where: tuple[str, str] = OPEN) -> Path:
    """The folder of the open runs, or of the finished ones. ValueError without a home."""
    if home is None:
        raise ValueError("an open run is kept under the root folder; give --home or set LOOPMATH_HOME")
    return Path(home).joinpath(*where)


def path_of(home: Any, run: str, where: tuple[str, str] = OPEN) -> Path:
    if not isinstance(run, str) or not R.valid_run_id(run):
        raise ValueError(f"{run!r} is not a run id")
    return folder(home, where) / f"{run}.json"


def new_run_id() -> str:
    return new_id("run")


@contextlib.contextmanager
def run_lock(home: Any, run: str, timeout: float = LOCK_TIMEOUT_S) -> Iterator[None]:
    """One finish of a run at a time: an exclusive lock on `<home>/route/locks/<run>.lock`, held from reading the open
    run to moving it away. StoreLocked when another holds it for `timeout` seconds."""
    import fcntl

    from ..store.lock import StoreLocked

    path = path_of(home, run, LOCKS).with_suffix(".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise StoreLocked(f"another finish of run {run} is running") from None
                time.sleep(0.05)
        yield
    finally:
        os.close(fd)  # which lets the lock go


def end_of(given: str | None) -> str:
    """The end of a run: the time given, else now, in UTC at its full precision (`utc_full`). The end, the signals
    given at finish and the finish event all take this one string. ValueError for a time that is not one."""
    at = datetime.now().astimezone() if given is None else parse_ts(given)
    if at is None:
        raise ValueError(f"--ended-at: {given!r} is not a time")
    return utc_full(at)


def utc_full(at: datetime) -> str:
    """A time in UTC with a `Z`, its fraction kept to the microsecond (all a datetime holds), whole seconds when it has
    none. `store.ids.utc_iso` cuts to the millisecond, which can put a later verdict before an earlier one."""
    return at.astimezone(timezone.utc).replace(tzinfo=None).isoformat() + "Z"


def _write(path: Path, doc: Mapping[str, Any], *, new: bool) -> None:
    """Write a document whole: beside its file, then moved into place. `new` refuses a file that is there."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(doc, indent=1, ensure_ascii=False) + "\n").encode("utf-8")
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        if new:
            os.link(tmp, path)  # fails when the file is there, so two starts never share a run
        else:
            os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def keep(home: Any, docs: Sequence[Mapping[str, Any]]) -> list[Path]:
    """Keep new open runs. FileExistsError when one is there already; the ones before it are kept."""
    out = []
    for doc in docs:
        path = path_of(home, doc["run"]["id"])
        if path_of(home, doc["run"]["id"], FINISHED).exists():
            raise FileExistsError(f"run {doc['run']['id']} is finished already")
        _write(path, doc, new=True)
        out.append(path)
    return out


def load(home: Any, run: str) -> dict[str, Any]:
    """An open run. NotOpen when there is none."""
    path = path_of(home, run)
    try:
        doc = json.loads(path.read_text("utf-8"))
    except FileNotFoundError:
        done = path_of(home, run, FINISHED).exists()
        raise NotOpen(f"run {run} is finished already" if done else f"no open run {run}") from None
    if not isinstance(doc, dict) or not isinstance(doc.get("run"), dict):
        raise ValueError(f"{path}: not the document of a run")
    return doc


def open_runs(home: Any) -> list[dict[str, Any]]:
    """Every open run, by start then id. A file that cannot be read is left out."""
    if home is None:
        return []
    out = []
    for path in sorted(folder(home).glob("*.json")):
        try:
            doc = json.loads(path.read_text("utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(doc, dict) and isinstance(doc.get("run"), dict):
            out.append(doc)
    return sorted(out, key=lambda d: (str(d["run"].get("started_at") or ""), str(d["run"].get("id") or "")))


# ---------------------------------------------------------------- signals and dollars
def signal(run: str, kind: str, name: str, raw: str, tier: str, *, at: str, rule: Any = None) -> dict[str, Any]:
    """One verdict or score in its OCP form. A score takes its direction, target and scale from the acceptance rule
    when the rule names it. ValueError for a value that is not one."""
    if not name.strip():
        raise ValueError(f"a {kind} needs a name, as NAME=VALUE")
    out: dict[str, Any] = {"id": new_id("sig"), "kind": kind, "name": name.strip(), "tier": tier, "observed_at": at,
                           "source": {"kind": "orchestrator"}}
    if kind == "verdict":
        value = raw.strip().lower()
        if value not in VERDICTS:
            raise ValueError(f"a verdict is one of {', '.join(VERDICTS)}; got {raw!r}")
        out["value"] = value
        return out
    target = getattr(rule, "score", None)
    mine = target if target is not None and target.name == out["name"] else None
    scale = mine.scale if mine else "linear"
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"a score is a number; got {raw!r}") from None
    if not math.isfinite(value):
        raise ValueError("a score is a finite number")
    if scale == "fraction" and not 0.0 <= value <= 1.0:
        raise ValueError(f"a fraction score is in [0, 1]; got {value}")
    if scale == "log" and value <= 0:
        raise ValueError(f"a log-scale score is positive; got {value}")
    out.update(value=value, scale=scale)
    if mine is not None:
        out.update(better=mine.better, target=mine.target)
    return out


def pairs(items: Iterable[str], flag: str) -> list[tuple[str, str]]:
    """`NAME=VALUE` items. ValueError for one without `=`."""
    out = []
    for item in items or ():
        if "=" not in item:
            raise ValueError(f"{flag} takes NAME=VALUE; got {item!r}")
        name, value = item.split("=", 1)
        out.append((name, value))
    return out


# ---------------------------------------------------------------- closing
def is_closed(doc: Mapping[str, Any]) -> bool:
    return R.store_ext(dict(doc)).get("state") == R.FINISHED


def settle(doc: dict[str, Any], now: str) -> None:
    """What was left, settled as the carried finish settles it (`store.finish._settle_leftovers`): an attempt still
    working or queued is settled unverified, an ended attempt with no end gets the end its cost holds
    (`dev.loopmath.logmatch` `ended_at`), else `now`, and a piece still working or queued takes the state of its last
    attempt, or is canceled when it has none."""
    for a in doc.get("attempts") or []:
        if not isinstance(a, dict):
            continue
        if a.get("status") in ("working", "queued"):
            a["status"] = "settled_unverified"
            a.setdefault("outcome", {"result": "settled_unverified", "evidence": "asserted",
                                     "reason": "not settled by the orchestrator before finish"})
        if not a.get("ended_at") and a.get("status") in R.ATTEMPT_DONE:
            ext = ((a.get("cost") or {}).get("ext") or {}).get("dev.loopmath.logmatch") or {}
            a["ended_at"] = ext.get("ended_at") if isinstance(ext, dict) and ext.get("ended_at") else now
    for n in doc.get("nodes") or []:
        if isinstance(n, dict) and n.get("state") in ("working", "queued"):
            atts = [a for a in doc.get("attempts") or [] if isinstance(a, dict) and a.get("node") == n.get("id")]
            n["state"] = atts[-1].get("status") if atts else "canceled"


def close(doc: dict[str, Any], *, status: str, ended_at: str, usd: float | None,
          signals: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The run closed: what was left settled (`settle`), the signals, the dollars as given, `ended_at`, the
    `run_finished` event, and the reported `status`, kept for the run line. ValueError for a status or a time that
    cannot be."""
    if status not in STATUSES:
        raise ValueError(f"a run ends {' or '.join(STATUSES)}; got {status!r}")
    run = doc.setdefault("run", {})
    started = parse_ts(run.get("started_at"))
    ended = parse_ts(ended_at)
    if ended is None:
        raise ValueError(f"--ended-at: {ended_at!r} is not a time")
    if started is not None and ended < started:
        raise ValueError(f"the run started at {run.get('started_at')}, after {ended_at}")
    if usd is not None and not (math.isfinite(usd) and usd >= 0):
        raise ValueError("--usd is a number >= 0")
    end = utc_full(ended)
    settle(doc, end)
    for s in signals:
        R.merge_signals(doc, [s])
        R.add_event(doc, "signal_observed", at=s["observed_at"], detail=f"{s['kind']} {s['name']}")
    if usd is not None:
        run.setdefault("ext", {})[cost.COST_KEY] = cost.record(float(usd), cost.PAID, None)  # as given (contracts 3.7)
    run["ended_at"] = end
    R.add_event(doc, "run_finished", at=end)
    R.set_store_ext(doc, state=R.FINISHED, status=status)
    return doc


def problems(doc: Mapping[str, Any]) -> list[str]:
    """The errors of the strict OCP check of a run document (`ocp.emit.validate_strict`), except one: its E005, a store
    rule and not an OCP one, refuses a 0.4 run that names no flow and states no workflow checks, and route's runs are
    such 0.4 runs (D20). For those E005 is left out; every other check stands, E005 on any other document too."""
    from ..ocp.emit import FLOW_VERSION, is_flow_document, validate_strict

    plain = doc.get("ocp") == FLOW_VERSION and not is_flow_document(dict(doc))
    out = []
    for f in validate_strict(dict(doc)) or []:
        if plain and f.get("code") == "E005":
            continue
        f = dict(f) if isinstance(f, dict) else {"message": str(f)}
        level = str(f.get("severity") or f.get("level") or "").lower()
        code = str(f.get("code") or f.get("rule") or "")
        if level == "error" or (not level and code.startswith("E")):
            out.append(f"{code + ': ' if code else ''}{f.get('message') or f.get('path') or f}")
    return out


def status_of(doc: Mapping[str, Any]) -> str:
    """The status the finish reported, kept in the closed document; for a document closed without one, `failed` when
    an attempt failed, else `done`."""
    held = R.store_ext(dict(doc)).get("status")
    if held in STATUSES:
        return held
    return "failed" if any(isinstance(a, dict) and a.get("status") == "failed"
                           for a in doc.get("attempts") or []) else "done"


def run_line(doc: Mapping[str, Any], sha: str) -> dict[str, Any]:
    """The run line of a closed document attached as `sha`. Its dollars are in the document."""
    run = doc["run"]
    task = run.get("task") or {}
    line: dict[str, Any] = {"schema": rows.SCHEMA, "id": run["id"], "task_id": task.get("id") or run["id"],
                            "status": status_of(doc), "started_at": run.get("started_at"),
                            "ended_at": run.get("ended_at"), "document": {"sha256": sha}}
    held = {k: task[k] for k in ("type", "repo") if isinstance(task.get(k), str)}
    if held:
        line["task"] = held
    return {k: v for k, v in line.items() if v is not None}


def finish(app: Any, run: str, *, status: str, ended_at: str, usd: float | None,
           signals: Sequence[Mapping[str, Any]]) -> Finished:
    """Close an open run and write its line, under the run's lock (`run_lock`) from reading it to moving it away.
    NotOpen, ValueError (the run stays open), OSError, StoreLocked, or RuntimeError when the log refused the line or
    kept moving."""
    with run_lock(app.home, run):
        return _finish(app, run, status=status, ended_at=ended_at, usd=usd, signals=signals)


def _finish(app: Any, run: str, *, status: str, ended_at: str, usd: float | None,
            signals: Sequence[Mapping[str, Any]]) -> Finished:
    home = app.home
    doc = load(home, run)
    again = is_closed(doc)
    if not again:
        doc = close(doc, status=status, ended_at=ended_at, usd=usd, signals=signals)
        bad = problems(doc)
        if bad:
            raise ValueError("the run does not pass the OCP check, so it stays open: " + "; ".join(bad[:5]))
        _write(path_of(home, run), doc, new=False)
    data = json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    sha = app.log.attach(data)
    line = run_line(doc, sha)
    bad_line = rows.check_row(line)
    if bad_line:
        raise ValueError("; ".join(bad_line))
    report = app.log.append([line])
    if not report.ok:
        reasons = "; ".join(i.reason or "" for i in report.items)
        raise RuntimeError(f"the log did not take run {line_id(line)}: {reasons}")
    written = report.items[0].status if report.items else "written"
    done = path_of(home, run, FINISHED)
    done.parent.mkdir(parents=True, exist_ok=True)
    os.replace(path_of(home, run), done)
    return Finished(line, doc, again, written)


def evidence(doc: Mapping[str, Any]) -> tuple[str, Any]:
    """(accepted, rejected or unknown, the evidence) of a closed run under its own rule."""
    from ..belief.rules import evidence as of_run, resolve_rule_or_default

    found = of_run(dict(doc), resolve_rule_or_default(dict(doc)), now=datetime.now().astimezone())
    z = getattr(found, "z", None)
    return ("accepted" if z == 1 else "rejected" if z == 0 else "unknown"), found
