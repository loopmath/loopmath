"""One reading: one judge, one run, one score name, one call.

A reading keeps the fields of its score line or row outcome and records which input supplied it. The same selection
rule chooses the readings that feed an experiment and puts them on 0 to 1.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping

from . import warnings
from .canon import sha256
from .lines import SCORE_MEMBERS, outcome_id, line_id, line_time
from .times import START, order
from .values import MAX_ID, is_number, same_json

Reading = dict[str, Any]

JUDGE_KEY = "dev.loopmath.judge"  # as `flows.judges.JUDGE_EXT`, the range of a linear score
READING_KEY = "dev.loopmath.reading"
OUTCOME = "outcome"  # the judge of a row's outcome that names none
DIRECT_OUTCOME = "direct_outcome"
ROW_SCORE = "row_score"
JUDGE_ORIGIN = "judge"
_ON_SIGNAL = ("name", "value", "better", "scale", "at")  # what a signal has a place for
# Members that hold no free text of the judge's own.
_LABELS = ("id", "run", "judge", "by", "criterion", "sd", "rubric", "call", "step", "item", "assignment", "cost",
           "replaces", "study", "better", "scale", "range", "at", "origin")

# Why a reading is not used.
STUDY = "it belongs to a judge study"
JUDGE = "the experiment does not list the judge"
NAME = "the experiment does not list the score"
OTHER = "the goal reads another score"
SCALE = "its scale is not the experiment's"
DIRECTION = "its direction is not the experiment's"
OUTSIDE = "its value is outside the scale"
REPLACED = "a later reading replaces it"
NULL = "the judge gave no score"
REPEAT = "a newer reading of the same judge is used"
TOTAL = "the judge gave a total"
WEIGHT = "the experiment gives its criterion no weight"


def from_line(line: dict[str, Any]) -> Reading:
    """The reading of a score line."""
    reading = {k: v for k, v in line.items() if k not in ("schema", "kind")}
    reading["origin"] = JUDGE_ORIGIN
    return reading


def to_line(reading: Reading) -> dict[str, Any]:
    """The score line of a reading that has every member a line needs."""
    from . import LOG_SCHEMA

    return {"schema": LOG_SCHEMA, "kind": "score", **{k: v for k, v in reading.items() if k != "origin"}}


def from_outcome(row: dict[str, Any], experiment: Any) -> list[Reading]:
    """The readings in a row's outcome. A row of no experiment gives none: its outcome is read as it always was."""
    out = row.get("outcome")
    if not isinstance(out, dict) or experiment is None:
        return []
    run, at = line_id(row), out.get("observed_at") or line_time(row)
    goal = experiment.goal.score

    def one(origin: str, judge: str, name: str, value: Any, *, scale: str | None = None, better: str | None = None,
            when: str | None = None) -> Reading:
        known = experiment.scoring_of(name)
        reading: Reading = {"id": outcome_id(run, judge, name), "run": run, "judge": judge, "name": name,
                            "value": value, "better": better or (known.better if known else "higher"),
                            "at": when or at, "origin": origin}
        on = scale or (known.scale if known else None)
        if on is not None:
            reading["scale"] = on
        if on == "linear" and known is not None and known.range is not None:
            reading["range"] = list(known.range)  # a row has no member for it, so it has the experiment's
        return reading

    found: list[Reading] = []
    if "accepted" in out and isinstance(out["accepted"], bool):
        found.append(one(DIRECT_OUTCOME, out.get("by") or OUTCOME, goal, int(out["accepted"]),
                         scale="fraction", better="higher"))
    if "score" in out:
        judge, name = out.get("judge") or OUTCOME, out.get("name") or goal
        found.append(one(ROW_SCORE, judge, name, out["score"], scale=out.get("scale"), better=out.get("better")))
        for other, value in (out.get("scores") or {}).items():
            if other != name:
                found.append(one(ROW_SCORE, judge, other, value))
    judges = out.get("judges")
    for item in judges if isinstance(judges, list) else []:
        if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"]:
            score = item.get("score")
            if score is None or is_number(score):
                found.append(one(JUDGE_ORIGIN, item["id"], goal, score, when=item.get("observed_at")))
    _number(found)
    return found


def _number(found: list[dict[str, Any]], most: int | None = None) -> None:
    """Give each reading of one outcome an id of its own, or each signal of one document. The first keeps the plain one;
    a further one has its number after it, in four digits, so that of two at one time the later in the list is the
    newer. `most` is how long an id may be."""
    taken = {reading["id"] for reading in found}
    plain: set[str] = set()
    for reading in found:
        ident, n = reading["id"], 1
        if ident not in plain:
            plain.add(ident)
            continue
        while reading["id"] in taken:
            n += 1
            reading["id"] = f"{ident[:most and most - 5]}/{n:04d}"
        taken.add(reading["id"])


def from_document(row: dict[str, Any], document: Any, experiment: Any) -> list[Reading]:
    """The judges' scores in the document that a run line names."""
    run = document.get("run") if isinstance(document, dict) else None
    signals = attached_signals(run.get("signals") if isinstance(run, dict) else None)
    found = [from_signal(s, line_id(row), experiment) for s in signals]
    return [r for r in found if r is not None]


def attached_signals(signals: Any) -> list[Any]:
    """Copy incoming signals with distinct ids. An attached reading always comes from a judge."""
    out = [dict(s) if isinstance(s, dict) else s for s in signals] if isinstance(signals, list) else []
    for signal in out:
        ext = signal.get("ext") if isinstance(signal, dict) else None
        reading = ext.get(READING_KEY) if isinstance(ext, dict) else None
        if isinstance(reading, dict) and "origin" in reading:
            signal["ext"] = {**ext, READING_KEY: {**reading, "origin": JUDGE_ORIGIN}}
    _number([s for s in out if isinstance(s, dict) and isinstance(s.get("id"), str)], MAX_ID)
    return out


def same(one: Reading, other: Reading, *, check_setup: bool = True) -> bool:
    """Whether a score agrees with its embedded reading. Only new submissions also have to agree on setup."""
    if not all(one.get(m) == other.get(m) for m in ("run", "judge", "name", "criterion", "value")):
        return False
    if not check_setup:
        return True
    return ("setup" in one) == ("setup" in other) and same_json(one.get("setup"), other.get("setup"))


def of_run(row: dict[str, Any], experiment: Any, scores: Iterable[dict[str, Any]]) -> list[Reading]:
    """Every reading of one run: those in its row, and those of its score lines."""
    own = from_outcome(row, experiment)
    ids = {reading["id"] for reading in own}
    return [*own, *(from_line(line) for line in scores if line["id"] not in ids)]


def reading_order(reading: Reading) -> tuple[Any, ...]:
    """The sort key of a reading: by instant, then by id."""
    return order(reading.get("at"), reading["id"])


def select(readings: Iterable[Reading], experiment: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The readings that feed an experiment, and the rest with the reason.

    Each used item holds `{run, judge, rubric, call, by, name, value, sd, at, ids, criteria, partial, origin}`.
    `value` and `sd` are on 0 to 1, higher is better. `criteria` holds the judge's criteria on 0 to 1.
    `partial` is true when it gave only some of them. `rubric` and `call` are as the readings gave them, or
    None. Of two judge readings of one call the newer is used. A direct outcome is selected separately.
    Each skipped item is `{id, run, judge, name, why}`.
    """
    ordered = sorted(readings, key=reading_order)
    replaced = {(r["run"], r["replaces"]) for r in ordered if r.get("replaces") and not r.get("study")}
    judges = {j.id: j for j in experiment.judges}
    skipped: list[dict[str, Any]] = []

    def skip(reading: Reading, why: str) -> None:
        skipped.append({"id": reading["id"], "run": reading["run"], "judge": reading["judge"],
                        "name": reading["name"], "why": why})

    groups: dict[tuple[str, str, str | None, str | None, str], dict[str | None, Reading]] = {}
    for reading in ordered:
        why = _why_not(reading, experiment, judges, replaced)
        if why is not None:
            skip(reading, why)
            continue
        # A direct result and a judge's opinion of it can coexist, even in the same call.
        source = DIRECT_OUTCOME if reading.get("origin") == DIRECT_OUTCOME else JUDGE_ORIGIN
        group = (reading["run"], reading["judge"], reading.get("rubric"), reading.get("call"), source)
        of = groups.setdefault(group, {})
        criterion = reading.get("criterion")
        if criterion in of:
            skip(of[criterion], REPEAT)
        of[criterion] = reading
    used = []
    for group in sorted(groups, key=lambda key: [(v is not None, v or "") for v in key]):
        run, judge, rubric, call, _ = group
        of = groups[group]
        total = of.pop(None, None)
        if total is not None:
            for reading in of.values():
                skip(reading, TOTAL)
        item = _total(run, judge, judges[judge].by, total, of, experiment)
        if item is not None:
            used.append({**item, "rubric": rubric, "call": call})
        else:
            for reading in of.values():
                skip(reading, WEIGHT)
    skipped.sort(key=lambda s: (s["run"], s["id"]))
    return used, skipped


def scoring_evidence(
    selected: Iterable[Mapping[str, Any]],
) -> tuple[dict[str, tuple[float, float]], list[Mapping[str, Any]]]:
    """The observed run qualities and the separate readings used to estimate judge bias and noise."""
    direct, judged = {}, []
    for reading in selected:
        if reading.get("origin") == DIRECT_OUTCOME:
            direct[reading["run"]] = (reading["value"], 0.0)
        else:
            judged.append(reading)
    return direct, judged


def scale_differs(reading: Reading, scoring: Any) -> str | None:
    """Why a reading is not on the scale and in the direction of an experiment's score, or None."""
    if reading.get("scale") != scoring.scale or (scoring.scale == "linear" and
                                                 list(reading.get("range") or ()) != list(scoring.range)):
        return SCALE
    return DIRECTION if (reading.get("better") or "higher") != scoring.better else None


def _why_not(reading: Reading, experiment: Any, judges: dict[str, Any],
             replaced: set[tuple[str, str]]) -> str | None:
    if reading.get("study"):
        return STUDY
    if reading["judge"] not in judges:
        return JUDGE
    scoring = experiment.scoring_of(reading["name"])
    if scoring is None:
        return NAME
    if reading["name"] != experiment.goal.score:
        return OTHER
    why = scale_differs(reading, scoring)
    if why is not None:
        return why
    if (reading["run"], reading["id"]) in replaced:
        return REPLACED
    if reading.get("value") is None:
        return NULL
    lo, hi = scoring.bounds
    return None if lo <= reading["value"] <= hi else OUTSIDE


def unit(value: float, scoring: Any) -> float:
    """A value of a score on 0 to 1, higher is better."""
    lo, hi = scoring.bounds
    part = (value - lo) / (hi - lo)
    return 1.0 - part if scoring.better == "lower" else part


def _total(run: str, judge: str, by: str, total: Reading | None, of: dict[Any, Reading],
           experiment: Any) -> dict[str, Any] | None:
    """What one judge said of one run, or None when the experiment weighs no criterion that it gave."""
    scoring = experiment.scoring_of(experiment.goal.score)
    lo, hi = scoring.bounds
    sds = {c: None if r.get("sd") is None else r["sd"] / (hi - lo) for c, r in of.items()}
    criteria = {c: unit(r["value"], scoring) for c, r in sorted(of.items())}
    out = {"run": run, "judge": judge, "by": by, "name": experiment.goal.score, "criteria": criteria, "partial": False,
           "origin": total.get("origin", JUDGE_ORIGIN) if total is not None else JUDGE_ORIGIN}
    if total is not None:
        out.update(value=unit(total["value"], scoring), sd=None if total.get("sd") is None else total["sd"] / (hi - lo),
                   at=total.get("at"), ids=[total["id"]])
        return out
    stated = dict(experiment.criteria)
    weights = {c: stated.get(c, 0.0) if stated else 1.0 for c in criteria}
    whole = math.fsum(weights.values())
    if whole <= 0:
        return None
    weights = {c: w / whole for c, w in weights.items()}
    known = [(weights[c] * sds[c]) ** 2 for c in criteria if sds[c] is not None]
    newest = max(of.values(), key=reading_order)
    out.update(value=math.fsum(weights[c] * criteria[c] for c in criteria),
               sd=math.sqrt(math.fsum(known)) if known else None, at=newest.get("at"),
               ids=sorted(r["id"] for r in of.values()), partial=bool(set(stated) - set(criteria)))
    return out


def skipped_warnings(skipped: Iterable[dict[str, Any]], used: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """The warnings for what `select` left out, one per reason, and for judges that gave only some criteria."""
    counts: dict[str, int] = {}
    for item in skipped:
        counts[item["why"]] = counts.get(item["why"], 0) + 1
    quiet = (REPEAT, REPLACED, TOTAL, OTHER, NULL)  # the rule at work, and nothing to fix
    out = [warnings.make("reading_skipped", count=n, why=why) for why, n in sorted(counts.items()) if why not in quiet]
    return out + [warnings.make("criteria_partial", judge=u["judge"], run=u["run"]) for u in used if u["partial"]]


# A reading as a signal of an OCP run, and back.


def _signal_id(ident: str) -> str:
    return ident if len(ident) <= MAX_ID else "sig_" + sha256(ident.encode("utf-8"))[:32]


def to_signal(reading: Reading, default: str = START) -> dict[str, Any]:
    """The OCP score signal of a reading. A reading with no time is observed at `default`, and says so."""
    ident = reading["id"]
    fits = len(ident) <= MAX_ID
    signal: dict[str, Any] = {"id": _signal_id(ident), "kind": "score",
                              "name": reading["name"], "value": reading.get("value"),
                              "observed_at": reading.get("at") or default, "tier": "reported",
                              "source": {"kind": "user" if reading.get("by") == "person" else "judge",
                                         "ref": reading["judge"]}}
    if reading.get("better") is not None:
        signal["better"] = reading["better"]
    if reading.get("scale") is not None:
        signal["scale"] = reading["scale"]
    ext: dict[str, Any] = {}
    if reading.get("range") is not None:
        ext[JUDGE_KEY] = {"range": list(reading["range"])}
    rest = {k: v for k, v in reading.items() if k not in (*_ON_SIGNAL, "id", "judge", "range")}
    if not fits:
        rest["id"] = ident
    if reading.get("at") is None:
        rest["at"] = None
    if reading.get("better") is None and "better" in reading:
        rest["better"] = None
    ext[READING_KEY] = rest
    signal["ext"] = ext
    return signal


def from_signal(signal: dict[str, Any], run: str | None = None, experiment: Any = None) -> Reading | None:
    """The reading of a signal of a run's document, or None for a signal that is no judge's score. `run` is the id of
    the run's line. A signal that `to_signal` did not make may leave out its scale, range and direction: they are then
    the experiment's, as with a row's outcome."""
    if not isinstance(signal, dict):
        return None
    ext = signal.get("ext") if isinstance(signal.get("ext"), dict) else {}
    rest, judge = ext.get(READING_KEY), ext.get(JUDGE_KEY)
    source = signal.get("source") if isinstance(signal.get("source"), dict) else {}
    value = signal.get("value")
    if signal.get("kind") != "score" or source.get("kind") not in ("judge", "user") or not (
            isinstance(source.get("ref"), str) and source["ref"]) or not (value is None or is_number(value)):
        return None
    if not all(isinstance(signal.get(m), str) and signal[m] for m in ("id", "name", "observed_at")):
        return None
    out: Reading = {"id": signal["id"], "judge": source["ref"], "name": signal["name"], "value": value,
                    "at": signal["observed_at"], "origin": JUDGE_ORIGIN}
    for member in ("better", "scale"):
        if member in signal:
            out[member] = signal[member]
    span = judge.get("range") if isinstance(judge, dict) else None
    if isinstance(span, list) and len(span) == 2 and all(map(is_number, span)) and span[0] < span[1]:
        out["range"] = list(span)
    if isinstance(rest, dict):
        out.update({k: v for k, v in rest.items() if k not in ("id", "judge", "name", "value", "scale", "range")})
        if isinstance(rest.get("id"), str) and _signal_id(rest["id"]) == signal["id"]:
            out["id"] = rest["id"]
    else:
        known = experiment.scoring_of(out["name"]) if experiment is not None else None
        out.setdefault("better", known.better if known is not None else "higher")
        if known is not None:
            out.setdefault("scale", known.scale)
            if out["scale"] == "linear" and known.range is not None:
                out.setdefault("range", list(known.range))
        if source["kind"] == "user":
            out["by"] = "person"
    if run is not None:
        out["run"] = run
    return out if isinstance(out.get("run"), str) else None


def holds_text(reading: Reading) -> bool:
    """Whether a reading keeps text that its writer chose: a study record, or a member the format does not list."""
    more = {k: v for k, v in reading.items() if k not in _LABELS and k not in ("name", "value")}
    return any(_text(v) for k, v in more.items() if k in ("raw", "ext", "setup") or k not in SCORE_MEMBERS)


def _text(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value)
    if isinstance(value, dict):
        return any(_text(v) for v in value.values())
    return isinstance(value, list) and any(_text(v) for v in value)
