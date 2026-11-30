"""The log: what a line is, which lines hold, and what each line points at (`spec/log.md`).

Everything here is pure: it works on lines and bytes that a log hands it. The two logs, in memory and in a folder,
call the same functions, so they take and refuse the same lines.

- `check_line` checks one line alone, when it is appended and when it is read.
- `read` turns the files of a log into one `Snapshot`.
- `plan_append` decides, line by line, what an append writes.
- `resolve` links lines to each other. It is the only code that does.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import AbstractSet, Any, Callable, Iterable, Sequence

from ..harness_runs import rows
from ..ocp import finite
from . import LOG_SCHEMA, warnings
from .canon import canonical, digest, sha256, short
from .times import instant, order
from .values import (MAX_DEPTH, MAX_ID, is_amount, is_name, is_number, is_sha256, loads, near, range_problem,
                     too_deep, unknown)

Line = dict[str, Any]
Attached = Callable[[str], "bytes | None"]  # the bytes of an attached file by its sha256, or None

KINDS = ("run", "score", "decision", "experiment")
RUN_MEMBERS = ("chosen", "document", "replaces")  # what a run line has beyond the row of 0.4.6
CHOSEN_BY = ("plan", "draw", "person")
SCORE_SCALES = ("fraction", "linear")
BETTER = ("higher", "lower")
BY = ("model", "person", "program")
DID = ("adopt", "keep", "take", "overrule", "pick")
EVENTS = ("define", "candidate", "prior", "prior_import", "prior_remove", "study")

_COMMON = ("schema", "kind", "id", "at")
SCORE_MEMBERS = (*_COMMON, "run", "judge", "by", "name", "criterion", "value", "sd", "scale", "range", "better",
                 "rubric", "call", "step", "item", "assignment", "cost", "replaces", "study", "setup", "raw", "ext")
DECISION_MEMBERS = (*_COMMON, "experiment", "did", "candidate", "by", "answer", "as_of", "runs", "target", "why", "ext")
EXPERIMENT_MEMBERS = (*_COMMON, "event", "experiment", "document", "candidate", "statement", "as_of", "study",
                      "target", "by", "ext")


# What a line is.


def kind_of(line: Any) -> str | None:
    """`run`, `score`, `decision` or `experiment`, or None for a thing that is no line."""
    if not isinstance(line, dict):
        return None
    if line.get("schema") == rows.SCHEMA:
        return "run"
    kind = line.get("kind")
    return kind if line.get("schema") == LOG_SCHEMA and kind in KINDS[1:] else None


def line_id(line: Line) -> str:
    """The id of a line. A run line has the id that `row_id` gives its row."""
    return rows.row_id(line) if kind_of(line) == "run" else str(line.get("id"))


def line_time(line: Line) -> str | None:
    """The time of a line: `at`, and for a run line `ended_at`, else `started_at`."""
    if kind_of(line) == "run":
        return line.get("ended_at") or line.get("started_at") or None
    return line.get("at")


def line_order(line: Line) -> tuple[Any, ...]:
    """The sort key of a line: by instant, then by id, then by kind."""
    return (*order(line_time(line), line_id(line)), kind_of(line) or "")


def key_of(row: Line) -> tuple[str, str, str, str] | None:
    """The key of a run line of an experiment: (experiment, arm, task, block). A row with no `pair` is a block of
    its own."""
    if not row.get("experiment") or not row.get("arm"):
        return None
    return (row["experiment"], row["arm"], row["task_id"], row.get("pair") or f"{row['task_id']}@{line_id(row)}")


def named_files(line: Line) -> list[str]:
    """The sha256 of every attached file a line names."""
    held = line.get("document")
    return [held["sha256"]] if isinstance(held, dict) and is_sha256(held.get("sha256")) else []


def replaces_of(row: Line) -> str | None:
    """The id of the run a run line replaces. On a row of no experiment `replaces` is a member of any shape, kept."""
    return row.get("replaces") if row.get("experiment") else None


def unknown_members(line: Line) -> list[str]:
    """The members of a line that its format does not list. They are kept."""
    kind = kind_of(line)
    if kind == "run":
        known = rows.KNOWN if rows.names_flow(line) else rows.NO_FLOW_KNOWN
        return unknown(line, (*known, *RUN_MEMBERS))
    return unknown(line, {"score": SCORE_MEMBERS, "decision": DECISION_MEMBERS,
                          "experiment": EXPERIMENT_MEMBERS}.get(kind or "", ()))


def to_bytes(line: Line) -> bytes:
    """A line as the bytes an append writes, its newline included."""
    return (json.dumps(line, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def new_id(prefix: str, line: Line) -> str:
    """An id for a line that has none yet, made from what it says: two different lines get two ids."""
    return short(prefix, {k: v for k, v in line.items() if k != "id"})


# One line alone.


def check_line(line: Any, *, recorded: bool = False) -> list[str]:
    """Check a line. A recorded score may carry setup from when it was an unrestricted extra member."""
    kind = kind_of(line)
    if kind is None:
        if not isinstance(line, dict):
            return ["line: a JSON object"]
        schema = line.get("schema")
        if schema == LOG_SCHEMA:
            return [f"kind: one of {', '.join(KINDS[1:])}, got {line.get('kind')!r}"]
        return [f"schema: {rows.SCHEMA!r} for a run, {LOG_SCHEMA!r} for every other line, got {schema!r}"]
    try:
        text = canonical(line)
        text.encode("utf-8")
    except RecursionError:
        return [f"line: nested deeper than {MAX_DEPTH}"]
    except (ValueError, UnicodeEncodeError) as exc:
        return [f"line: {exc}"]
    if too_deep(line, text):
        return [f"line: nested deeper than {MAX_DEPTH}"]
    if kind == "run":
        return _check_run(line)
    out: list[str] = []
    if not is_name(line.get("id")):
        out.append(f"id: a name of at most {MAX_ID} characters is required")
    if instant(line.get("at")) is None:
        out.append("at: an RFC 3339 time with an offset is required")
    if "ext" in line and not isinstance(line["ext"], dict):
        out.append("ext: an object")
    if kind == "score":
        return out + _check_score(line, recorded=recorded)
    return out + {"decision": _check_decision, "experiment": _check_experiment}[kind](line)


def _check_run(row: Line) -> list[str]:
    if not row.get("experiment"):
        return rows.check_row(row)
    out = rows.check_row({k: v for k, v in row.items() if k != "outcome"})
    rows._check_outcome(row.get("outcome"), out, True)  # as on a row of a flow: several judges may score one run
    if out:
        return out
    ident = line_id(row)
    if not is_name(row.get("arm")):
        out.append(f"run {ident}: arm is required, the name of the candidate that ran")
    if rows.names_flow(row):
        out.append("flow: a run of an experiment has no flow member")
    for at in ("started_at", "ended_at"):
        if row.get(at) is not None and instant(row[at]) is None:
            out.append(f"{at}: {row[at]!r} is not a time")
    chosen = row.get("chosen")
    if chosen is not None:
        out += chosen_problems(chosen)
    if row.get("document") is not None:
        out += _document_problems(row["document"])
    target = row.get("replaces")
    if target is not None and (not is_name(target, 1000) or target == ident):
        out.append("replaces: the id of another run")
    return out


def chosen_problems(chosen: Any) -> list[str]:
    """Why a value is not the `chosen` of a run: `{by, p, predicted}`. A policy may add members of its own, which a
    runner copies to the row with the others; `block`, the runs that were chosen together, is one."""
    if not isinstance(chosen, dict):
        return ["chosen: an object with by, p and predicted"]
    out = []
    if chosen.get("by") not in CHOSEN_BY:
        out.append(f"chosen.by: one of {', '.join(CHOSEN_BY)}, got {chosen.get('by')!r}")
    p = chosen.get("p")
    if p is not None and not (is_number(p) and 0 < p <= 1):
        out.append("chosen.p: a chance above 0 and at most 1, or null")
    if chosen.get("predicted") is not None and not is_number(chosen["predicted"]):
        out.append("chosen.predicted: a number or null")
    return out


def _document_problems(value: Any) -> list[str]:
    return [] if isinstance(value, dict) and is_sha256(value.get("sha256")) else \
        ["document: an object with sha256, 64 lower case hex characters"]


def _check_score(line: Line, *, recorded: bool) -> list[str]:
    out = []
    if not is_name(line.get("run"), 1000):
        out.append("run: the id of a run line is required")
    for member in ("judge", "name"):
        if not is_name(line.get(member)):
            out.append(f"{member}: a name of at most {MAX_ID} characters is required")
    if "value" not in line:
        out.append("value: a number, or null when the judge gave no score, is required")
    elif line["value"] is not None and not is_number(line["value"]):
        out.append("value: a number or null")
    out += scale_problems(line)
    for member, words in (("better", BETTER), ("by", BY)):
        if line.get(member) is not None and line[member] not in words:
            out.append(f"{member}: one of {', '.join(words)}, got {line[member]!r}")
    for member in ("criterion", "call", "replaces", "study", "rubric"):
        if line.get(member) is not None and not is_name(line[member], 1000):
            out.append(f"{member}: a name")
    if line.get("replaces") is not None and line["replaces"] == line.get("id"):
        out.append("replaces: the id of another reading")
    if line.get("sd") is not None and not is_amount(line["sd"]):
        out.append("sd: a number not below 0")
    if line.get("raw") is not None and not isinstance(line["raw"], dict):
        out.append("raw: an object")
    if not recorded and "setup" in line and not isinstance(line["setup"], dict):
        out.append("setup: a JSON object")
    cost = line.get("cost")
    if cost is not None:
        if not isinstance(cost, dict):
            out.append("cost: an object with usd or minutes")
        else:
            out += [f"cost.{m}: a number not below 0, or null" for m in ("usd", "minutes")
                    if cost.get(m) is not None and not is_amount(cost[m])]
    return out


def scale_problems(reading: Line) -> list[str]:
    """What is wrong with a reading's scale, its range, or its value on them."""
    scale, value = reading.get("scale"), reading.get("value")
    if scale not in SCORE_SCALES:
        return [f"scale: one of {', '.join(SCORE_SCALES)} is required, got {scale!r}"]
    given = reading.get("range")
    if scale == "linear":
        if (why := range_problem(given)) is not None:
            return [f"range: a linear score needs {why}"]
        lo, hi = given
    else:
        if given is not None and (range_problem(given) or given != [0, 1]):
            return ["range: a fraction goes from 0 to 1 and needs no range"]
        lo, hi = 0, 1
    if is_number(value) and not lo <= value <= hi:
        return [f"value: {value!r} is outside {lo!r} to {hi!r}"]
    return []


def _check_as_of(value: Any, members: Sequence[str]) -> list[str]:
    if not isinstance(value, dict) or any(not is_name(value.get(m), 1000) for m in members):
        return [f"as_of: an object with {', '.join(members)}"]
    return []


def _check_decision(line: Line) -> list[str]:
    from .answers import answer_problems, next_problems

    did, out = line.get("did"), []
    if did not in DID:
        return [f"did: one of {', '.join(DID)}, got {did!r}"]
    if not is_name(line.get("experiment")) and not (did == "pick" and line.get("experiment") is None):
        out.append("experiment: the id of an experiment is required")
    if not is_name(line.get("by"), 1000):
        out.append("by: who acted is required")
    if did == "adopt" and not is_name(line.get("candidate")):
        out.append("candidate: the name of the candidate is required")
    elif line.get("candidate") is not None and not is_name(line["candidate"]):
        out.append("candidate: a name")
    elif did == "keep" and line.get("candidate") is not None:
        out.append("candidate: a line that keeps the base names no candidate")
    out += _check_as_of(line.get("as_of"), ("log", "prices", "software"))
    answer, of_next = line.get("answer"), did in ("adopt", "keep", "take")
    if answer is None:
        if of_next:
            out.append("answer: the whole answer that was acted on is required")
    else:
        out += next_problems(answer) if of_next else answer_problems(answer)
        if isinstance(answer, dict) and did != "pick" and answer.get("experiment") != line.get("experiment"):
            out.append(f"answer: it is about experiment {answer.get('experiment')!r}")
    if did == "overrule" and not is_name(line.get("target"), 1000):
        out.append("target: the id of the decision line it overrules is required")
    if did == "take":
        out += _check_taken(line.get("runs"))
    return out


def _check_taken(runs: Any) -> list[str]:
    if not isinstance(runs, list) or not runs:
        return ["runs: the runs that were handed out, at least one"]
    out, seen = [], set()
    for i, run in enumerate(runs):
        if not isinstance(run, dict) or any(not is_name(run.get(m), 1000) for m in ("id", "task_id", "arm", "pair")):
            out.append(f"runs.{i}: an object with id, task_id, arm and pair")
        elif run.get("replaces") is not None and not is_name(run["replaces"], 1000):
            out.append(f"runs.{i}.replaces: the id of a run, or null")
        elif run["id"] in seen:
            out.append(f"runs.{i}: run {run['id']!r} is there twice")
        else:
            seen.add(run["id"])
    return out


def _check_experiment(line: Line) -> list[str]:
    event, out = line.get("event"), []
    if event not in EVENTS:
        return [f"event: one of {', '.join(EVENTS)}, got {event!r}"]
    ident = line.get("experiment")
    if event in ("define", "candidate", "prior") or ident is not None:
        if not is_name(ident):
            out.append("experiment: the id of an experiment is required")
        elif (why := rows.experiment_problem(ident)):
            out.append(f"experiment: {why}")
    if event in ("define", "prior_import", "study"):
        out += _document_problems(line.get("document"))
    if event == "define":
        out += _check_as_of(line.get("as_of"), ("prices", "software"))
    if event == "candidate":
        out += candidate_problems(line.get("candidate"))
    if event == "prior":
        out += statement_problems(line.get("statement"))
    if event == "prior_remove" and not is_name(line.get("target"), 1000):
        out.append("target: the id of the prior or prior_import line it removes is required")
    if event == "study" and not is_name(line.get("study")):
        out.append("study: the id of the judge study is required")
    return out


def candidate_problems(value: Any, where: str = "candidate") -> list[str]:
    """Why a value is not a candidate that joins: `{name, parts, cost_hint_usd}`."""
    if not isinstance(value, dict):
        return [f"{where}: an object with name and parts"]
    out = []
    if not is_name(value.get("name")):
        out.append(f"{where}.name: a name of at most {MAX_ID} characters is required")
    if value.get("parts") is not None and not isinstance(value["parts"], dict):
        out.append(f"{where}.parts: an object")
    if value.get("cost_hint_usd") is not None and not is_amount(value["cost_hint_usd"]):
        out.append(f"{where}.cost_hint_usd: a number of dollars not below 0")
    if value.get("base"):
        out.append(f"{where}.base: a candidate that joins cannot be the base")
    known = ("name", "parts", "cost_hint_usd", "base")
    return out + [f"{where}: unknown member {m!r}{near(m, known)}" for m in unknown(value, known)]


def statement_problems(value: Any) -> list[str]:
    """Why a value is not a stated prior: `{about, candidate, versus, part, value, sd}`."""
    if not isinstance(value, dict):
        return ["statement: an object with about, value and sd"]
    out = []
    if value.get("about") not in ("quality", "cost"):
        out.append(f"statement.about: quality or cost, got {value.get('about')!r}")
    if not is_number(value.get("value")):
        out.append("statement.value: a number is required")
    if not is_amount(value.get("sd")) or value.get("sd") == 0:
        out.append("statement.sd: a number above 0 is required")
    if not is_name(value.get("candidate")) and not is_name(value.get("part")):
        out.append("statement: name the candidate or the part it is about")
    return out


_SOUND: set[str] = set()  # the sha256 of run documents that were checked; what one names never changes


def check_attached(line: Line, data: bytes) -> list[str]:
    """What is wrong between a line and the attached file it names, or with the file."""
    from . import experiment as experiments
    from . import project

    kind = kind_of(line)
    if kind == "experiment" and line.get("event") != "define":
        return []
    try:
        doc = loads(data.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        return [f"document: not JSON: {exc}"]
    if kind == "run":
        run = doc.get("run") if isinstance(doc, dict) else None
        ident = run.get("id") if isinstance(run, dict) else None
        if ident != line_id(line):
            return [f"document: its run has id {ident!r} and the line {line_id(line)!r}; they must be the same"]
        name = sha256(data)
        bad = [] if name in _SOUND else [f"document: {why}" for why in project.document_problems(doc)]
        if not bad:
            _SOUND.add(name)
        return bad
    elif kind == "experiment":
        flow = doc.get("flow") if isinstance(doc, dict) else None
        ident = flow.get("id") if isinstance(flow, dict) else None
        if ident != line.get("experiment"):
            return [f"document: it is experiment {ident!r} and the line names {line.get('experiment')!r}"]
        return [f"document: {why}" for why in experiments.document_problems(doc)]
    return []


# The files of a log.


@dataclass
class Snapshot:
    """What a log holds at one moment. `lines` are the lines that hold and can be used, by time then id. `held` are
    lines kept but not used yet, since an attached file is missing. `problems` are warnings."""

    stamp: str
    lines: list[Line] = field(default_factory=list)
    held: list[Line] = field(default_factory=list)
    files: list[dict[str, Any]] = field(default_factory=list)
    problems: list[dict[str, Any]] = field(default_factory=list)
    duplicates: int = 0
    unknown: int = 0

    def of(self, kinds: Iterable[str] | None = None) -> list[Line]:
        """The usable lines, of the kinds asked for."""
        want = set(KINDS if kinds is None else kinds)
        return [line for line in self.lines if kind_of(line) in want]


def split(data: bytes) -> tuple[list[tuple[int, str]], bytes]:
    """The numbered lines of a file's bytes, and the torn rest after its last newline, empty when there is none.
    Text after the last newline that is whole JSON is a line, not a torn rest. So is text nested too deep to tell: it is
    a line that is refused, and nothing a repair may cut."""
    parts, rest = data.split(b"\n"), b""
    if parts[-1].strip():
        try:
            finite.loads(parts[-1].decode("utf-8"))
        except RecursionError:
            pass
        except (ValueError, UnicodeDecodeError):
            rest = parts.pop()
    out = []
    for n, part in enumerate(parts, 1):
        if part.strip():
            out.append((n, part.decode("utf-8", errors="surrogateescape")))
    return out, rest


def stamp(files: Iterable[tuple[str, bytes]], named: Iterable[str], attached: Attached) -> str:
    """The digest that names one snapshot: every file's name and content, and every attached file a line names."""
    held = []
    for sha in sorted(set(named)):
        data = attached(sha)
        held.append([sha, None if data is None else sha256(data)])
    return digest({"files": sorted([name, sha256(data)] for name, data in files), "attached": held})


def read(files: Sequence[tuple[str, bytes]], attached: Attached) -> Snapshot:
    """The lines of a log's files. The answer does not depend on the order of the files, or of lines in them. Each
    attached file is looked at once, so the stamp is of what was read though a file arrives meanwhile."""
    seen: dict[str, bytes | None] = {}

    def once(sha: str) -> bytes | None:
        if sha not in seen:
            seen[sha] = attached(sha)
        return seen[sha]

    problems: list[dict[str, Any]] = []
    found: dict[str, list[tuple[str, Line]]] = {}  # by id: an id names one line, whatever its kind
    names: set[str] = set()
    counts, duplicates = [], 0

    def refuse(place: str, why: str) -> None:
        problems.append(warnings.make("line_refused", place=place, why=why))

    for name, data in files:
        numbered, rest = split(data)
        if rest:
            problems.append(warnings.make("torn_line", file=name))
        counts.append({"name": name, "lines": len(numbered)})
        for n, text in numbered:
            place = f"{name}:{n}"
            try:
                line = loads(text)
            except ValueError as exc:
                refuse(place, f"not a JSON line: {exc}")
                continue
            why = check_line(line, recorded=True)
            if why:
                ident = f" ({kind_of(line)} {line_id(line)!r})" if kind_of(line) else ""
                refuse(place + ident, "; ".join(why))
                continue
            names.update(named_files(line))
            found.setdefault(line_id(line), []).append((place, line))

    lines: list[Line] = []
    held: list[Line] = []
    for ident, several in sorted(found.items()):
        by_content: dict[str, tuple[str, Line]] = {}
        for place, line in sorted(several, key=lambda item: item[0]):
            text = canonical(line)
            duplicates += text in by_content
            by_content.setdefault(text, (place, line))
        if len(by_content) > 1:
            ranked = sorted(by_content.items(), key=lambda kv: _holds(kv[1][1], kv[0]))
            kept = ranked[0][1]
            for _, (place, _) in ranked[1:]:
                problems.append(warnings.make("duplicate_id", id=ident, kept=kept[0], refused=place))
        else:
            kept = next(iter(by_content.values()))
        place, line = kept
        kind = kind_of(line) or ""
        missing = _missing(line, once)
        if missing is not None:
            held.append(line)
            problems.append(warnings.make("waiting_document", kind=kind, id=ident, waits=missing))
            continue
        bad = [w for sha in named_files(line) for w in check_attached(line, once(sha) or b"")]
        if bad:
            refuse(f"{place} ({kind} {ident!r})", "; ".join(bad))
            continue
        lines.append(line)
    lines.sort(key=line_order)
    held.sort(key=line_order)
    return Snapshot(stamp=stamp(files, names, once), lines=lines, held=held,
                    files=sorted(counts, key=lambda f: (f["name"], f["lines"])),
                    problems=warnings.unique(problems), duplicates=duplicates,
                    unknown=sum(len(unknown_members(line)) for line in (*lines, *held)))


def _holds(line: Line, text: str) -> tuple[Any, ...]:
    """Which of two lines with one id holds: the one with the earlier time, then the smaller sha256."""
    return (*order(line_time(line), "")[:2], sha256(text.encode("utf-8")))


def _missing(line: Line, attached: Attached) -> str | None:
    """The sha256 of a file the line names that is not there, or whose bytes are not what its name says."""
    for sha in named_files(line):
        data = attached(sha)
        if data is None or sha256(data) != sha:
            return sha
    return None


# Appending.


@dataclass
class AppendItem:
    """What an append did with one line: `written`, `unchanged` or `refused`, the reasons, and what to know."""

    kind: str | None
    id: str | None
    status: str
    reason: str | None = None
    notes: list[str] = field(default_factory=list)
    unknown: int = 0


@dataclass
class AppendReport:
    """What an append did. `moved`: the stamp was not the one expected, and nothing was written."""

    items: list[AppendItem] = field(default_factory=list)
    moved: bool = False
    stamp: str = ""

    def count(self, status: str) -> int:
        """How many lines have a status."""
        return sum(item.status == status for item in self.items)

    @property
    def ok(self) -> bool:
        """Nothing was refused and the log had not moved."""
        return not self.moved and not self.count("refused")

    def to_dict(self) -> dict[str, Any]:
        """The report as JSON."""
        return {"moved": self.moved, "stamp": self.stamp, "written": self.count("written"),
                "unchanged": self.count("unchanged"), "refused": self.count("refused"),
                "unknown_members": sum(item.unknown for item in self.items),
                "lines": [{"kind": i.kind, "id": i.id, "status": i.status, "reason": i.reason, "notes": i.notes}
                          for i in self.items]}


def plan_append(snapshot: Snapshot, new: Sequence[Any], attached: Attached) -> tuple[list[Line], list[AppendItem]]:
    """The lines an append writes, and what it says of each line given. A refused line does not stop the others."""
    known = {line_id(line): (kind_of(line), canonical(line)) for line in (*snapshot.lines, *snapshot.held)}
    items: list[AppendItem] = []
    write: list[tuple[AppendItem, Line]] = []
    for line in new:
        kind = kind_of(line)
        # For an occupied score ID the content comparison below decides whether this is a retry.
        occupied = kind == "score" and isinstance(line.get("id"), str) and line["id"] in known
        problems = check_line(line, recorded=occupied)
        if problems:
            ident = line_id(line) if kind else None
            items.append(AppendItem(kind, ident, "refused", "; ".join(problems)))
            continue
        ident = line_id(line)
        text = canonical(line)
        other, before = known.get(ident, (None, None))
        item = AppendItem(kind, ident, "written", unknown=len(unknown_members(line)))
        items.append(item)
        if before is not None:
            item.status = "unchanged" if before == text else "refused"
            if before != text:
                what = f"{kind} {ident!r} is in the log with different content" if other == kind else \
                    f"{ident!r} is the id of a {other} in the log, and this is a {kind}"
                item.reason = (f"{what}; give this one a new id "
                               f"(in the log {short('', before)}, here {short('', text)})")
            continue
        missing = _missing(line, attached)
        bad = ([f"document {missing} is not attached; attach it first"] if missing else
               [w for sha in named_files(line) for w in check_attached(line, attached(sha) or b"")])
        if bad:
            item.status, item.reason = "refused", "; ".join(bad)
            continue
        known[ident] = (kind, text)
        write.append((item, line))
    before = resolve(snapshot.lines, attached)
    unsettled = before.refused.keys() | before.waiting.keys()  # what waits is judged when what it waits for is there

    def linked_with(count: int) -> tuple[Linked, list[tuple[str, str]]]:
        """The log and the first new lines linked, and the lines of the log that those new lines would undo."""
        batch = write[:count]
        ours = {(item.kind, item.id) for item, _ in batch}
        found = resolve([*snapshot.lines, *(line for _, line in batch)], attached, proposed=ours)
        return found, sorted(found.refused.keys() - unsettled - ours)

    while True:  # with one line refused, another may hold, or have nothing left to point at
        linked, undone = linked_with(len(write))
        if undone:  # a line in the log stays: the first new line that would undo one goes, before any other is judged
            low, high = 0, len(write)
            while high - low > 1:
                middle = (low + high) // 2
                low, high = (low, middle) if linked_with(middle)[1] else (middle, high)
            kind, ident = linked_with(high)[1][0]
            bad_lines = [(write[high - 1][0], f"it would undo {kind} {ident!r}, which is in the log")]
        else:
            bad_lines = _at_fault([(item, line, linked.refused[(item.kind, item.id)]) for item, line in write
                                   if (item.kind, item.id) in linked.refused])
        if not bad_lines:
            break
        for item, why in bad_lines:
            item.status, item.reason = "refused", why
        write = [(item, line) for item, line in write if item.status == "written"]
    for item, line in write:
        item.notes = [w["text"] for w in linked.waiting.get((item.kind, item.id), [])] + linked.notes(line)
        if item.unknown:
            item.notes.append(f"kept {item.unknown} unknown member{'s' if item.unknown > 1 else ''}: "
                              f"{', '.join(unknown_members(line))}")
    return [line for _, line in write], items


def _at_fault(bad: list[tuple[AppendItem, Line, str]]) -> list[tuple[AppendItem, str]]:
    """Of the lines that are refused, those that point at no other of them. The rest are looked at again without."""
    ids = {item.id for item, _, _ in bad}
    first = [x for x in bad if not any(isinstance(to, str) and to in ids
                                       for to in (x[1].get("replaces"), x[1].get("target")))]
    return [(item, why) for item, _, why in first or bad]


# Linking.


@dataclass
class Linked:
    """Lines linked to each other. `runs`, `scores`, `decisions` and `setup` hold what can be used; `waiting` and
    `refused` name the rest by (kind, id)."""

    runs: dict[str, Line] = field(default_factory=dict)
    scores: dict[str, list[Line]] = field(default_factory=dict)  # by run id, by time then id
    defines: dict[str, Line] = field(default_factory=dict)  # by experiment id
    setup: list[Line] = field(default_factory=list)  # every experiment line that holds
    decisions: list[Line] = field(default_factory=list)
    experiments: dict[str, Any] = field(default_factory=dict)  # by id, as `experiment.read` gives them
    replaced: dict[str, str] = field(default_factory=dict)  # a run's id, by the id of the run it replaces
    not_failed: dict[str, str] = field(default_factory=dict)  # the run a run names in `replaces`, which did not fail
    taken: set[tuple[str, str, str, str]] = field(default_factory=set)
    waiting: dict[tuple[str, str], list[dict[str, Any]]] = field(default_factory=dict)
    refused: dict[tuple[str, str], str] = field(default_factory=dict)

    def of(self, experiment: str | None) -> list[Line]:
        """The setup lines of an experiment with the ones that name none; with None, the ones that name none."""
        return [line for line in self.setup if line.get("experiment") in (None, experiment)]

    def warnings(self) -> list[dict[str, Any]]:
        """What waits and what was refused, as warnings."""
        out = [w for several in self.waiting.values() for w in several]
        out += [warnings.make("line_refused", place=f"{kind} {ident!r}", why=why)
                for (kind, ident), why in self.refused.items()]
        out += [warnings.make("replaces_not_failed", run=ident, target=target,
                              experiment=self.runs[ident]["experiment"]) for ident, target in self.not_failed.items()]
        for ident, found in sorted(self.experiments.items()):
            out += list(found.problems)
        return warnings.unique(out)

    def notes(self, line: Line) -> list[str]:
        """What to know about a line of an experiment: whether a run was asked for, and whether a score is on the
        experiment's scale."""
        if kind_of(line) == "score":
            return self._score_notes(line)
        if kind_of(line) != "run" or line.get("experiment") not in self.experiments:
            return []
        found, out = self.experiments[line["experiment"]], []
        if line_id(line) in self.not_failed:
            out.append(f"run {self.not_failed[line_id(line)]!r} did not fail, so this run replaces none")
        if line["arm"] not in found.names:
            out.append(f"candidate {line['arm']!r} is not in experiment {found.id!r}: kept as a run not asked for")
        elif not was_asked(line.get("chosen"), key_of(line) in self.taken):
            out.append("kept as a run not asked for")
        if line["task_id"] not in found.tasks and line["task_id"] not in found.held_back:
            out.append(f"task {line['task_id']!r} is not in experiment {found.id!r}: kept, not used")
        return out


    def _score_notes(self, line: Line) -> list[str]:
        from . import readings

        row = self.runs.get(line["run"]) or {}
        found = self.experiments.get(row.get("experiment") or "")
        scoring = found.scoring_of(line["name"]) if found is not None and not line.get("study") else None
        why = readings.scale_differs(line, scoring) if scoring is not None else None
        return [f"not used: {why}"] if why is not None else []


def was_asked(chosen: Any, taken: bool) -> bool:
    """Whether a run was asked for: it was chosen by the plan or by a draw, or its key was in a take."""
    return taken or (isinstance(chosen, dict) and chosen.get("by") in ("plan", "draw"))


def taken_keys(line: Line) -> list[tuple[str, str, str, str]]:
    """The keys a `take` line holds."""
    return [(line["experiment"], run["arm"], run["task_id"], run["pair"]) for run in line.get("runs") or []]


def resolve(lines: Iterable[Line], attached: Attached | None = None, *,
            proposed: AbstractSet[tuple[str, str]] = frozenset()) -> Linked:
    """Link lines: a score to its run, a run to its experiment, a `replaces` to its target, a decision to its
    experiment. With `attached`, the experiments are read too. Only proposed scores must match the embedded setup.
    Existing scores were accepted under the rules of their writer."""
    out = Linked()
    ordered = sorted(lines, key=line_order)
    by_kind: dict[str, list[Line]] = {kind: [] for kind in KINDS}
    for line in ordered:
        by_kind[kind_of(line) or ""].append(line)

    def wait(line: Line, code: str, waits: str) -> None:
        kind, ident = kind_of(line) or "", line_id(line)
        out.waiting.setdefault((kind, ident), []).append(
            warnings.make(code, kind=kind, id=ident, waits=waits))

    def refuse(line: Line, why: str) -> None:
        out.refused[(kind_of(line) or "", line_id(line))] = why

    _link_experiments(by_kind["experiment"], out, wait, refuse)
    if attached is not None:
        _read_experiments(out, attached, refuse)
    rows_by_id = {line_id(line): line for line in by_kind["run"]}
    _link_runs(rows_by_id, out, wait, refuse)
    _link_scores(by_kind["score"], rows_by_id, out, attached, wait, refuse, proposed)
    _link_decisions(by_kind["decision"], out, wait, refuse)
    return out


def _link_experiments(setup: list[Line], out: Linked, wait: Any, refuse: Any) -> None:
    for line in setup:
        if line["event"] != "define":
            continue
        first = out.defines.get(line["experiment"])
        if first is None:
            out.defines[line["experiment"]] = line
        elif first["document"]["sha256"] != line["document"]["sha256"]:
            refuse(line, f"experiment {line['experiment']!r} is defined already, by line {first['id']!r}")
    ids = {line["id"]: line for line in setup}
    for line in setup:
        if (kind_of(line), line["id"]) in out.refused:
            continue
        ident = line.get("experiment")
        if ident is not None and ident not in out.defines:
            wait(line, "waiting_experiment", ident)
            continue
        if line["event"] == "prior_remove":
            target = ids.get(line["target"])
            if target is None:
                wait(line, "waiting_line", line["target"])
                continue
            if target["event"] not in ("prior", "prior_import") or target.get("experiment") != ident:
                refuse(line, f"target {line['target']!r} is not a prior of the same experiment")
                continue
        out.setup.append(line)


def _read_experiments(out: Linked, attached: Attached, refuse: Any) -> None:
    from . import experiment as experiments

    for ident, line in sorted(out.defines.items()):
        data = attached(line["document"]["sha256"])
        if data is None:
            continue
        try:
            doc = loads(data.decode("utf-8"))
            found = experiments.read(doc, out.of(ident))
        except (ValueError, UnicodeDecodeError) as exc:
            refuse(line, f"document: {exc}")
            continue
        out.experiments[ident] = found
        for bad, why in found.refused.items():
            refuse({"schema": LOG_SCHEMA, "kind": "experiment", "id": bad}, why)
    out.setup = [line for line in out.setup if ("experiment", line["id"]) not in out.refused]


def _link_runs(by_id: dict[str, Line], out: Linked, wait: Any, refuse: Any) -> None:
    for ident, row in by_id.items():
        if row.get("experiment") and row["experiment"] not in out.defines:
            wait(row, "waiting_experiment", row["experiment"])
            continue
        target = replaces_of(row)
        if target is not None:
            other = by_id.get(target)
            if other is None:
                wait(row, "waiting_run", target)  # the run is used; only the link waits
            elif key_of(other) != key_of(row):
                refuse(row, f"replaces: run {target!r} has another key; a run replaces one of the same candidate, "
                            "task and block")
                continue
            elif _failed(other) and _loops(ident, by_id):
                refuse(row, f"replaces: run {ident!r} and run {target!r} replace each other")
                continue
        out.runs[ident] = row
    for ident, row in out.runs.items():
        target = replaces_of(row)
        if target in out.runs:
            if _failed(out.runs[target]):
                out.replaced[target] = ident
            else:
                out.not_failed[ident] = target


def _failed(row: Line) -> bool:
    return (row.get("status") or "done") == "failed"


def _loops(start: str, by_id: dict[str, Line]) -> bool:
    seen, at = {start}, replaces_of(by_id[start])
    while at in by_id and _failed(by_id[at]):  # a run that did not fail is not replaced
        if at == start:
            return True
        if at in seen:
            return False
        seen.add(at)
        at = replaces_of(by_id[at])
    return False


def outcome_id(run: str, judge: str, name: str) -> str:
    """The id of a reading that comes from a row's outcome."""
    return f"{run}#outcome/{judge}/{name}"


def _link_scores(scores: list[Line], by_id: dict[str, Line], out: Linked, attached: Attached | None, wait: Any,
                 refuse: Any, proposed: AbstractSet[tuple[str, str]]) -> None:
    from . import readings

    known = {line["id"]: line for line in scores}
    held: dict[str, dict[str, Any] | None] = {}  # the readings a run holds itself, by run

    def own(row: Line) -> dict[str, Any] | None:
        ident = line_id(row)
        if ident not in held:
            held[ident] = _own_readings(row, out, attached)
        return held[ident]

    for line in scores:
        row, target = by_id.get(line["run"]), line.get("replaces")
        if row is None or ("run", line["run"]) in out.refused:
            wait(line, "waiting_run", line["run"])
            continue
        itself = bool(named_files(row)) or line["id"].startswith(f"{line['run']}#outcome/")
        found: dict[str, Any] | None = {}
        if itself or (target is not None and target not in known):
            found = own(row)
            if found is None:  # the readings that the run holds cannot be told yet
                wait(line, "waiting_experiment", row["experiment"])
                continue
        check_setup = ("score", line["id"]) in proposed
        if line["id"] in found and not readings.same(found[line["id"]], line, check_setup=check_setup):
            refuse(line, f"{line['id']!r} is the id of a reading in run {line['run']!r} with different content")
            continue
        if target is not None:
            why = _correction_problem(line, target, known.get(target) or found.get(target))
            if why is not None:
                refuse(line, why)
                continue
        out.scores.setdefault(line["run"], []).append(line)


def _own_readings(row: Line, out: Linked, attached: Attached | None) -> dict[str, Any] | None:
    """The readings that a run holds itself, by id: those of its row's outcome and of its attached document. None while
    its experiment is not there, since it says how they are read."""
    from . import readings

    found = out.experiments.get(row.get("experiment") or "")
    if row.get("experiment") and found is None:
        return None
    return {r["id"]: r for r in (*readings.from_document(row, _document(row, attached), found),
                                 *readings.from_outcome(row, found))}


def _document(row: Line, attached: Attached | None) -> Any:
    data = [attached(sha) for sha in named_files(row)] if attached is not None else []
    try:
        return loads(data[0].decode("utf-8")) if data and data[0] is not None else None
    except (ValueError, UnicodeDecodeError):
        return None


def _correction_problem(line: Line, target: str, other: dict[str, Any] | None) -> str | None:
    if other is None:
        return f"replaces: there is no earlier reading {target!r} of this run, judge and name"
    if any(other[m] != line[m] for m in ("run", "judge", "name")):
        return f"replaces: reading {target!r} is of another run, judge or name"
    earlier = line_order(other) < line_order(line) if kind_of(other) == "score" else \
        order(other.get("at"), "")[:2] <= order(line["at"], "")[:2]
    return None if earlier else f"replaces: reading {target!r} is not an earlier one"


def _link_decisions(decisions: list[Line], out: Linked, wait: Any, refuse: Any) -> None:
    known = {line["id"]: line for line in decisions}
    for line in decisions:
        ident = line.get("experiment")
        if ident is not None and ident not in out.defines:
            wait(line, "waiting_experiment", ident)
            continue
        if line["did"] == "overrule":
            target = known.get(line["target"])
            if target is None:
                wait(line, "waiting_line", line["target"])
                continue
            if target.get("experiment") != ident:
                refuse(line, f"target: decision {line['target']!r} is of another experiment")
                continue
            if not line_order(target) < line_order(line):
                refuse(line, f"target: decision {line['target']!r} is not an earlier one")
                continue
        found = out.experiments.get(ident or "")
        if line["did"] == "keep" and found is not None and found.base is None:
            refuse(line, f"did: experiment {ident!r} has no base to keep")
            continue
        out.decisions.append(line)
        if line["did"] == "take":
            out.taken.update(taken_keys(line))


def overruled(decisions: Sequence[Line]) -> dict[str, str]:
    """The id of each decision that an overrule still in force names, with the id of that overrule."""
    out: dict[str, str] = {}
    for line in sorted(decisions, key=line_order, reverse=True):
        if line["did"] == "overrule" and line["id"] not in out:
            out[line["target"]] = line["id"]
    return out
