"""The lines of a log to and from the study tables.

Not a command, and no reader of files: plain objects in, plain objects out. It imports nothing of the log. Whoever reads
a log gives this module what it holds: the study's definition, the documents of the runs, and the study's readings.

The mapping
-----------
- A study has an id. Its definition is one document, `{rubric, judges, value, items, runs}`: the rubric, the judges and
  the value file, and the rows of items.jsonl and of runs.jsonl, whole, in the schemas of `contracts.py`. Only the
  rubric and the judges are required. A definition holds what one import gave, and a log has one of each: `join` makes
  one of them. `after` names the definitions that a log had when it was given another, by their digests.
- A run is a run line. A run that the definition lists has that row. Any other is made from its document by
  `ocp.run_row`.
- A reading with a number is a score line: `name` is the component, and `judge`, `value`, `call`, `step`, `item`,
  `rubric`, `assignment`, `replaces` and `ext` are as in scores.jsonl. `scale`, `range` and `better` are the
  component's, `at` is `observed_at` and `cost.usd` is `cost_usd`.
- What these members cannot hold goes whole under `raw`, in its own schema, on a line whose value is null: a level, a
  count, a comparison, and a correction that a log would refuse. A comparison is on the line of its run `a`.

Ids. An id is unique in a table of a study, and a line's id in a whole log. So a line that `to_lines` writes is named
`<study>/<kind>/<id>`, with kind `run`, `score` or `pair`, and `tables` takes that name off again. A line that others
wrote keeps the id it has.

Calls. The call of a score line is one of a judge on a run, as "1" and "2" are. The call of a study is one in the whole
study. So the call of a line that others wrote gets its judge, run and step, and that of a line of `to_lines` is kept.
"""

from __future__ import annotations

import copy
import datetime as _dt
import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from .. import contracts as C
from . import ocp

LOG_SCHEMA = "loopmath.log/0.1"
ROW_SCHEMA = "loopmath.harness-runs/0.1"
STUDY_KEY = "dev.loopmath.study"  # the `ext` member of a run line that `to_lines` made
MAX_ID, MAX_NAME = 200, 1000  # the most characters of a line's id, and of its call, its rubric and what it replaces
BY = {"model": "model", "person": "person", "command": "program"}
FRACTIONS = ("binary", "fraction", "items")  # scales whose numbers are on 0 to 1
PAIR = "pair"  # the name of a comparison that has no component
NO_SCORE = "the judge gave no score"
SCALE = "its scale is not the component's"
DIRECTION = "its direction is not the component's"
NO_RUN_ROW = "its run cannot be read as a run of a study"
TWICE = "another line of the study has its id"
UNLIKE = "the definitions of the study in the log give it different content"
_TIME = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})")
_FILE = "the definition"


def run(args: Any) -> int:
    """The adapter is not a command."""
    from ..commands import not_built

    return not_built(args)


@dataclass
class Tables:
    """What a study holds, as its files hold it, and the readings that no table can take: `{id, reason}`."""

    rubric: dict
    judges: dict
    value: dict | None = None
    runs: list[dict] = field(default_factory=list)
    scores: list[dict] = field(default_factory=list)
    pairs: list[dict] = field(default_factory=list)
    items: list[dict] = field(default_factory=list)
    not_used: list[dict] = field(default_factory=list)


@dataclass
class Joined:
    """The definitions of a study as one. `unlike` names the items, the runs and the judges that two of them give
    different content, and `earlier` holds the judges of joined logs that the newest does not have, and which of them
    are anchors."""

    definition: Any
    unlike: dict[str, list[str]] = field(default_factory=dict)
    earlier: dict[str, list] = field(default_factory=dict)


@dataclass
class Lines:
    """What a log needs to hold a study: its definition, and the run and score lines."""

    definition: dict
    runs: list[dict] = field(default_factory=list)
    scores: list[dict] = field(default_factory=list)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def _place(study: str) -> str:
    """A study's part of a line's id. It holds no `/`, so the part that follows starts at the first one."""
    text = study.replace("%", "%25").replace("/", "%2F")
    return text if len(text) <= MAX_ID // 2 else "~" + _digest(study)


def line_id(study: str, kind: str, ident: str) -> str:
    """The id of the line of a run, a reading or a comparison of a study. One that a log cannot hold is a digest."""
    out = f"{_place(study)}/{kind}/{ident}"
    fine = len(out) <= MAX_ID and out == out.strip() and not any(c in out for c in "\n\r\t\x00")
    return out if fine else f"{_place(study)}/{kind}/~{_digest(ident)}"


def own_id(study: str, kind: str, ident: str) -> str | None:
    """The id that `line_id` made a line's id from, or None for a line that others wrote."""
    start = f"{_place(study)}/{kind}/"
    return ident[len(start):] if ident.startswith(start) and len(ident) > len(start) else None


def definition_of(value: Any, file: str = _FILE) -> Tables:
    """A study's definition, checked: tables with its rubric, its judges, its value file, its items and its runs."""
    if not isinstance(value, dict):
        raise C.ContractError(file, "", "not an object", "give a rubric and judges", "type")
    for name in ("rubric", "judges"):
        if value.get(name) is None:
            raise C.ContractError(file, "", f'missing member "{name}"', "add it", "missing_member")
    out = Tables(C.validate_rubric(value["rubric"], f"{file}: rubric"),
                 C.validate_judges(value["judges"], f"{file}: judges"))
    if value.get("value") is not None:
        out.value = C.validate_value(value["value"], f"{file}: value")
    for name, validate, key in (("items", C.validate_item, "id"), ("runs", C.validate_run, "run")):
        rows = value.get(name)
        if rows is None:
            continue
        if not isinstance(rows, list):
            raise C.ContractError(file, name, "not a list", "give a list of rows", "type")
        setattr(out, name, [validate(row, f"{file}: {name}", f"line {n}: ") for n, row in enumerate(rows, 1)])
        ids = [row[key] for row in getattr(out, name)]
        twice = sorted({i for i in ids if ids.count(i) > 1}) if len(set(ids)) < len(ids) else []
        if twice:
            raise C.ContractError(file, name, f'"{twice[0]}" is given twice', f"give every one its own {key}",
                                  "duplicate")
    return out


def join(definitions: Mapping[str, Any]) -> Joined:
    """The definitions of one study, by their digests and the newest last, as one. The items and the runs are those of
    all of them, the rubric and the judges those of the newest, and the value file the newest there is. An item or a run
    that two of them give different content is not in it: which of the two is right is not guessed. Nor is it of a
    judge, unless one definition of the judge came after the other. Definitions that each came after the others are of
    one log, whose judges are those of the newest alone."""
    if len(definitions) == 1:
        return Joined(*definitions.values())
    found = {sha: definition_of(value) for sha, value in definitions.items()}
    newest = list(found.values())[-1]
    out: dict[str, Any] = {"rubric": newest.rubric, "judges": newest.judges}
    out["value"] = next((one.value for one in reversed(found.values()) if one.value is not None), None)
    unlike: dict[str, list[str]] = {}
    for name, key in (("items", "id"), ("runs", "run")):
        rows: dict[str, dict] = {}
        given = [row for one in found.values() for row in getattr(one, name)]
        bad = {row[key] for row in given if not same(rows.setdefault(row[key], row), row)}
        out[name] = [row for ident, row in rows.items() if ident not in bad]
        unlike[name] = sorted(bad)
    judges: dict[str, dict[str, dict]] = {}
    for sha, one in found.items():
        for row in one.judges["judges"]:
            judges.setdefault(row["id"], {})[sha] = row
    unlike["judges"], earlier = [], {"judges": [], "anchor": []}
    after = {sha: _after(one) for sha, one in definitions.items()}
    joined = any(a not in after[b] and b not in after[a] for a in after for b in after if a != b)
    for ident, by in sorted(judges.items()):
        past = {sha for other in by for sha in after[other]}
        last = [row for sha, row in by.items() if sha not in past]
        if any(not same(row, last[0]) for row in last):
            unlike["judges"].append(ident)
        elif joined and not any(row["id"] == ident for row in newest.judges["judges"]):
            sha, row = list(by.items())[-1]
            earlier["judges"].append(row)
            earlier["anchor"] += [ident] if ident in found[sha].judges["anchor"] else []
    return Joined(out, unlike, earlier)


def _after(definition: Mapping[str, Any]) -> list[str]:
    after = definition.get("after")
    return [sha for sha in after if isinstance(sha, str)] if isinstance(after, list) else []


def judges_of(joined: Joined, rows: Iterable[Mapping[str, Any]]) -> dict:
    """The judges of a study with these readings and comparisons: those of its newest definition, and of the others
    those that gave a row. One that two definitions give different content is left out while there is another."""
    judges, gave = definition_of(joined.definition).judges, {row["judge"] for row in rows}
    earlier = [row for row in joined.earlier.get("judges", ()) if row["id"] in gave]
    kept = [row for row in (*judges["judges"], *earlier) if row["id"] not in joined.unlike.get("judges", ())]
    ids = {row["id"] for row in kept}
    anchor = [ident for ident in (*judges["anchor"], *joined.earlier.get("anchor", ())) if ident in ids]
    return {**judges, "judges": kept, "anchor": anchor} if kept else judges


# ---------------------------------------------------------------------------------------------------
# A log's lines to the tables

def tables(study: str, definition: Any, documents: Mapping[str, dict],
           readings: Iterable[Mapping[str, Any]]) -> Tables:
    """The tables of a study, from its definition, the document of every run by the id of its line, and its readings (a
    score line without `schema` and `kind`). The answer does not depend on the order of the readings. The runs that the
    definition lists come first, in its order, then the others in the order of the documents. Of several definitions, as
    `join` gives them, what two give different content is not used, nor is a reading of it."""
    joined = definition if isinstance(definition, Joined) else Joined(definition)
    out = definition_of(joined.definition)
    readings = sorted(readings, key=lambda r: (_instant(r["at"]), r["id"]))
    bad = {name: set(joined.unlike.get(name, ())) for name in ("runs", "items", "judges")}
    out.not_used += [{"id": ident, "reason": UNLIKE} for idents in bad.values() for ident in sorted(idents)]
    names = _run_names(study, [*out.runs, *({"run": ident} for ident in sorted(bad["runs"]))], documents, readings)
    listed = {row["run"] for row in out.runs} | bad["runs"]
    unread: set[str] = set()
    for line, document in documents.items():
        if line not in names or names[line] in listed:
            continue
        try:
            row = {**ocp.run_row(document, line), "schema": C.SCHEMA_RUNS, "run": names[line]}
            out.runs.append(C.validate_run(row, line))
        except C.ContractError:
            unread.add(line)
    ids = _names(study, "score", [r["id"] for r in readings])
    for reading in readings:  # a whole record says its own id, also where its line's id is a digest
        record = reading.get("raw")
        whole = isinstance(record, dict) and record.get("schema") in (C.SCHEMA_SCORES, C.SCHEMA_PAIRS)
        if whole and isinstance(record.get("id"), str):
            ids[reading["id"]] = record["id"]
    taken: dict[str, set[str]] = {"scores": set(), "pairs": set()}
    for reading in readings:
        try:
            why = NO_RUN_ROW if reading["run"] in unread else None
            if why is None:
                table, row = _record(study, reading, names) or ("scores", None)
                why = _why_not(reading, out.rubric) if row is None else None
                if row is not None and ids.get(reading.get("replaces")) in taken[table]:  # the line corrects another
                    row["replaces"] = ids[reading["replaces"]]
                if why is None:
                    row = row or C.validate_score(_score(study, reading, out.rubric, names, ids),
                                                  f"line {reading['id']}")
                    why = TWICE if row["id"] in taken[table] else _of_unlike(row, bad)
                if why is None:
                    taken[table].add(row["id"])
                    getattr(out, table).append(row)
        except C.ContractError as exc:
            why = str(exc)
        if why is not None:
            out.not_used.append({"id": reading["id"], "reason": why})
    out.judges = judges_of(joined, [*out.scores, *out.pairs])
    return out


def _of_unlike(row: Mapping[str, Any], bad: Mapping[str, set[str]]) -> str | None:
    """Why a row cannot be used whose run, item or judge the definitions give different content, or None."""
    for what, name, members in (("run", "runs", ("run", "a", "b")), ("item", "items", ("item",)),
                                ("judge", "judges", ("judge",))):
        found = [row[m] for m in members if row.get(m) in bad[name]]
        if found:
            return f'its {what} "{found[0]}" is not used: {UNLIKE}'
    return None


def _record(study: str, reading: Mapping[str, Any], names: Mapping[str, str]) -> tuple[str, dict] | None:
    """The table and the row of a reading that holds a whole record, else None. The runs of one that others wrote may be
    named by their lines."""
    record = reading.get("raw")
    schema = record.get("schema") if isinstance(record, dict) else None
    if schema not in (C.SCHEMA_SCORES, C.SCHEMA_PAIRS):
        return None
    pair = schema == C.SCHEMA_PAIRS
    ours = own_id(study, "pair" if pair else "score", reading["id"]) is not None
    runs = {} if ours else {m: names.get(record[m], record[m]) for m in (("a", "b") if pair else ("run",))
                            if isinstance(record.get(m), str)}
    row = {**copy.deepcopy(record), **runs}
    place = f"line {reading['id']}: raw"
    return ("pairs", C.validate_pair(row, place)) if pair else ("scores", C.validate_score(row, place))


def _names(study: str, kind: str, idents: Iterable[str]) -> dict[str, str]:
    """The study's own id of each line, by the line's id. Two lines never get one id: where a name that was taken off is
    another line's whole id, the line keeps its own."""
    idents = list(dict.fromkeys(idents))
    whole = {i for i in idents if own_id(study, kind, i) is None}
    out = {}
    for ident in idents:
        own = own_id(study, kind, ident)
        out[ident] = ident if own is None or own in whole else own
    return out


def _run_names(study: str, runs: Sequence[Mapping[str, Any]], documents: Mapping[str, Any],
               readings: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """The study's own id of each run that the study reads, by the id of its line. A run that the definition lists has
    the line that `to_lines` wrote, else the line of that id."""
    out: dict[str, str] = {}
    for row in runs:
        line = run_line(study, row["run"], documents)
        if line is not None:
            out[line] = row["run"]
    named = [r["run"] for r in readings]
    for reading in readings:  # both runs of a comparison
        record = reading.get("raw")
        if isinstance(record, dict) and record.get("schema") == C.SCHEMA_PAIRS:
            both = [record[m] for m in ("a", "b") if isinstance(record.get(m), str)]
            if own_id(study, "pair", reading["id"]) is not None:
                both = [run_line(study, run, documents) for run in both]
            named += [line for line in both if line in documents]
    rest = [line for line in dict.fromkeys(named) if line not in out]
    taken = {*out.values(), *(row["run"] for row in runs)}
    for line, own in _names(study, "run", rest).items():
        out[line] = line if own in taken else own
    return out


def place_of(document: dict) -> tuple[str, str] | None:
    """The task and the arm of a run, or None when its document is no run of a study."""
    try:
        row = ocp.run_row(document, "")
    except C.ContractError:
        return None
    return row["input"], row["arm"]


def run_line(study: str, ident: str, lines: Iterable[str]) -> str | None:
    """The id of the line of a run of a study, of those in a log: the one `to_lines` writes, else the one of that id."""
    held = lines if isinstance(lines, (Mapping, set, frozenset)) else set(lines)
    made = line_id(study, "run", ident)
    return made if made in held else ident if ident in held else None


def _why_not(reading: Mapping[str, Any], rubric: dict) -> str | None:
    """Why a reading that is no whole record cannot be a row of scores.jsonl, or None."""
    if reading.get("value") is None:
        return NO_SCORE
    comp = C.component(rubric, _component(reading))
    if comp is None:
        return None  # the check of the study names it
    scale = _scale(comp)
    given = {m: reading.get(m) for m in ("scale", "range")}
    if scale is None or given["scale"] != scale["scale"] or (
            scale["scale"] == "linear" and list(given["range"] or ()) != scale["range"]):
        return SCALE
    return DIRECTION if (reading.get("better") or comp["better"]) != comp["better"] else None


def _component(reading: Mapping[str, Any]) -> str:
    return reading["name"] if reading.get("criterion") is None else reading["criterion"]


def _scale(comp: Mapping[str, Any]) -> dict | None:
    """The scale of a score line of a component, or None when no number is on it."""
    kind = comp["scale"]["kind"]
    if kind in FRACTIONS:
        return {"scale": "fraction"}
    return {"scale": "linear", "range": list(comp["scale"]["range"])} if kind == "linear" else None


def _score(study: str, reading: Mapping[str, Any], rubric: dict, runs: Mapping[str, str],
           ids: Mapping[str, str]) -> dict:
    ours = own_id(study, "score", reading["id"]) is not None
    step = reading.get("step") or C.FINAL
    given = reading.get("call")
    call = given if ours and given is not None else reading["id"] if given is None else \
        f"{reading['judge']} {runs[reading['run']]} {step} {given}"
    row = {"schema": C.SCHEMA_SCORES, "id": ids[reading["id"]], "run": runs[reading["run"]], "step": step,
           "component": _component(reading), "judge": reading["judge"], "call": call, "value": reading["value"],
           "rubric": reading.get("rubric") or C.rubric_ref(rubric), "observed_at": reading["at"],
           "item": reading.get("item"), "assignment": reading.get("assignment")}
    target = reading.get("replaces")
    if target is not None:
        row["replaces"] = ids.get(target) or own_id(study, "score", target) or target
    cost = reading.get("cost")
    if isinstance(cost, dict) and cost.get("usd") is not None:
        row["cost_usd"] = cost["usd"]
    if isinstance(reading.get("ext"), dict):
        row["ext"] = copy.deepcopy(reading["ext"])
    return row


# ---------------------------------------------------------------------------------------------------
# The tables to a log's lines

def to_lines(study: str, given: Tables, before: Any = None, documents: Mapping[str, dict] | None = None) -> Lines:
    """The lines of a study's tables, with a definition that holds these tables alone. `before` is the definition that
    the log has already, and `documents` the documents of the runs in it, by the id of the line.

    A run whose line is in the log already is not written again: the one that this function wrote, or one of the run's
    own id with its task and its arm. A run or an item that the log has with other content is a refusal."""
    held = documents or {}
    old = definition_of(before) if before is not None else None
    definition = {"rubric": given.rubric, "judges": given.judges}
    if given.value is not None:
        definition["value"] = given.value
    every = {}
    for name, key in (("items", "id"), ("runs", "run")):
        every[name] = merge(getattr(old, name) if old else [], getattr(given, name), name, key)
        if getattr(given, name):
            definition[name] = list(getattr(given, name))
    out = Lines(definition)
    ours = {row["run"] for row in given.runs}
    at: dict[str, str] = {}
    taken: set[str] = set()  # the lines of other runs of the study
    for row in every["runs"]:
        line = run_line(study, row["run"], held)
        if line is None or line in taken or (
                line == row["run"] and place_of(held[line]) != (row["input"], row["arm"])):
            line = line_id(study, "run", row["run"])
            if row["run"] in ours:
                out.runs.append(_row(study, line, row))
        at[row["run"]] = line
        taken.add(line)

    def of(run: str) -> str:
        """The line of a run: one the definition lists, or one that is in the log alone."""
        return at.get(run) or run_line(study, run, held) or line_id(study, "run", run)

    kinds = {judge["id"]: BY[judge["kind"]] for judge in given.judges["judges"]}
    scores: dict[str, dict] = {}
    for row in sorted(given.scores, key=lambda r: (_instant(r["observed_at"]), r["id"])):
        line = scores[row["id"]] = _line(study, "score", row, of(row["run"]), row["component"], kinds)
        comp = C.component(given.rubric, row["component"])
        target = row.get("replaces")
        scale = _plain(study, row, comp, line)
        if scale is None or (target is not None and not _corrects(line, scores.get(target))):
            line.update(value=None, scale="fraction", raw=copy.deepcopy(row))
            continue
        line.update(value=row["value"], **scale, better=comp["better"], call=row["call"])
        if target is not None:
            line["replaces"] = scores[target]["id"]
        line.update({m: copy.deepcopy(row[m]) for m in ("item", "assignment", "ext") if row.get(m) is not None})
        if row["step"] != C.FINAL:
            line["step"] = row["step"]
    out.scores += scores.values()
    for row in given.pairs:
        name = row["component"] or C.overall_component(given.rubric, row["step"]) or PAIR
        out.scores.append({**_line(study, "pair", row, of(row["a"]), name, kinds), "value": None, "scale": "fraction",
                           "raw": copy.deepcopy(row)})
    return out


def _plain(study: str, row: Mapping[str, Any], comp: Mapping[str, Any] | None, line: Mapping[str, Any]) -> dict | None:
    """The scale of the line of a reading that the plain members of a score line can hold, else None."""
    scale = _scale(comp) if comp is not None and "of" not in row and not isinstance(row["value"], str) else None
    if scale is None or line["id"] != f"{_place(study)}/score/{row['id']}" or line["at"] != row["observed_at"]:
        return None
    low, high = scale.get("range") or (0, 1)
    names = [row[m] for m in ("call", "rubric", "replaces") if m in row]
    fine = all(n.strip() and len(n) <= MAX_NAME and not any(c in n for c in "\n\r\t\x00") for n in names)
    return scale if fine and low <= row["value"] <= high else None


def same(one: Any, two: Any) -> bool:
    """Whether two JSON values are equal. A truth value is no number: `true` is not 1, as 1 is 1.0."""
    if isinstance(one, dict) and isinstance(two, dict):
        return one.keys() == two.keys() and all(same(one[k], two[k]) for k in one)
    if isinstance(one, list) and isinstance(two, list):
        return len(one) == len(two) and all(map(same, one, two))
    return isinstance(one, bool) == isinstance(two, bool) and one == two


def merge(old: Sequence[dict], new: Sequence[dict], name: str, key: str) -> list[dict]:
    """The rows of a table and new ones, by their key. One that is there with other content is a refusal."""
    held = {row[key]: row for row in old}
    for row in new:
        if not same(held.setdefault(row[key], row), row):
            raise C.ContractError(name, f'"{row[key]}"', "it is in the study already with other content",
                                  f"give a changed one a new {key}", "changed")
    return list(held.values())


def _row(study: str, line: str, row: Mapping[str, Any]) -> dict:
    out: dict = {"schema": ROW_SCHEMA, "id": line, "task_id": row["input"], "arm": row["arm"]}
    if row.get("cost_usd") is not None:
        out["cost"] = {"usd": row["cost_usd"]}
    out["ext"] = {STUDY_KEY: {"study": study, "run": row["run"], "simulated": row["simulated"]}}
    return out


def _line(study: str, kind: str, row: Mapping[str, Any], line: str, name: str, kinds: Mapping[str, str]) -> dict:
    at = row["observed_at"]
    out: dict = {"schema": LOG_SCHEMA, "kind": "score", "id": line_id(study, kind, row["id"]), "run": line,
                 "judge": row["judge"], "name": name, "study": study, "rubric": row["rubric"],
                 "at": at if _TIME.fullmatch(at) else _instant(at).isoformat()}
    if row["judge"] in kinds:
        out["by"] = kinds[row["judge"]]
    if row.get("cost_usd") is not None:
        out["cost"] = {"usd": row["cost_usd"]}
    return out


def _corrects(line: Mapping[str, Any], target: Mapping[str, Any] | None) -> bool:
    """Whether a log takes a line as a correction of another: an earlier one of the same run, judge and name."""
    return (target is not None and target is not line and all(target[m] == line[m] for m in ("run", "judge", "name"))
            and (_instant(target["at"]), target["id"]) < (_instant(line["at"]), line["id"]))


def _instant(text: str) -> _dt.datetime:
    found = _dt.datetime.fromisoformat(text[:-1] + "+00:00" if text.endswith("Z") else text)
    return found.astimezone(_dt.timezone.utc)
