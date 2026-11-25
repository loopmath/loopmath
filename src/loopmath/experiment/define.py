"""The input file of an experiment, on its way into the log: what is wrong with it, in the words of the file, and what
differs from the experiment that has its id already."""

from __future__ import annotations

import copy
import json
import re
from typing import Any, Iterator, Mapping

from ..contracts import experiment as experiments
from ..contracts.experiment import EXPERIMENT_KEY, INPUT, BadInput, Candidate, Experiment
from ..contracts.lines import Line, Snapshot, kind_of, line_order, resolve
from ..contracts.pipeline import TRIES
from ..contracts.values import is_number, same_json
from ..ocp import finite
from ..output import counted
from .parts import resolved

NAMED = 6  # how many differences a message names
CUT = 60  # how much of a value a message shows


class Taken(ValueError):
    """The id is that of an experiment with another input."""


class Pending(ValueError):
    """Earlier define lines of an id are in the log, and what they say is not here. `waits`: their documents. `own`:
    whether the id is that of the experiment that is made, and not of the one it is made from."""

    def __init__(self, message: str, waits: list[str], own: bool = True) -> None:
        super().__init__(message)
        self.waits, self.own = waits, own


class NotWritten(ValueError):
    """The log refused the line."""


class LogMoved(RuntimeError):
    """The log changed after it was read, so nothing was written. Try again."""

    def __init__(self) -> None:
        super().__init__(f"the log moved {TRIES} times while the line was written, so nothing was written")


# An input made from that of another experiment.


def from_old(old: Experiment, ident: str, changes: Any) -> dict[str, Any]:
    """The input of an old experiment under a new id, with the top level members of `changes` in place of its own.
    Raises BadInput when the two cannot be put together; what they make is not checked here."""
    if not old.input:
        raise BadInput([f"experiment {old.id!r} was not made from an input file, so there is none to start from"])
    if not isinstance(changes, Mapping):
        raise BadInput(["the changes are a JSON object, with members of the input"])
    if changes.get("id") is not None and not same_json(changes["id"], ident):
        raise BadInput(unprintable(changes["id"], "id") or
                       [f"id: the new experiment is {_short(ident)}, and the changes say {_short(changes['id'])}"])
    kept = dict(old.input)
    if kept.get("criteria") is not None:  # they have an order, and a document sorts the members of an object
        kept["criteria"] = {name: kept["criteria"][name] for name, _ in old.criteria}
    return copy.deepcopy({**kept, **changes, "id": ident})


def left_out(old: Experiment, new: Experiment | None) -> dict[str, Any]:
    """What an old experiment has beside its input, and a new one made from that input does not: the candidates that
    joined it, and the number of priors stated for it. A candidate is the same one when its name and its parts are, with
    the base's value of each it does not mention. `conflicting`: those whose name the new one has with other parts."""
    there = {} if new is None else {c.name: _parts(new, c) for c in new.candidates}
    missing = [c.name for c in old.candidates
               if c.joined and not (c.name in there and same_json(_parts(old, c), there[c.name]))]
    return {"candidates": missing, "conflicting": [name for name in missing if name in there],
            "priors": sum(p.get("experiment") == old.id for p in old.priors)}


def _parts(found: Experiment, c: Candidate) -> dict[str, Any]:
    return resolved(c.parts, None if found.base is None else found.candidate(found.base))


def clone(log: Any, old: str, new: str, changes: Any, *, at: str, prices: Any) -> tuple[Line, bool, dict[str, Any]]:
    """Make a new experiment from an old one. What the two say is read at one moment, and the new one is written at it:
    when the log changes in between, both are read again. Gives the line that holds, whether it was written now, and
    what was left out. Raises what `from_old`, `define_line` and `put` do, and LogMoved."""
    for _ in range(TRIES):
        found, seen = source(log, old)
        line, data = define_line(from_old(found, new, changes), at=at, prices=prices)
        try:
            line, written = put(log, line, data, seen)
        except LogMoved:
            continue
        held = holding(log, log.snapshot(), new)
        return line, written, left_out(found, None if held is None else held[1])
    raise LogMoved


def source(log: Any, ident: str) -> tuple[Experiment, Snapshot]:
    """An experiment of a log, and what the log held when it was read. Raises Pending when an earlier define line of it
    waits for its document, since that line holds when it comes."""
    seen = log.snapshot()
    linked = resolve(seen.lines, log.attached)
    found = linked.experiments.get(ident)
    if found is None:
        raise NotWritten(f"the log has no experiment {ident!r} that can be read")
    waiting = waiting_before(seen, linked.defines[ident])
    if waiting:
        raise Pending(f"experiment {ident!r} has an earlier define line in the log, and what it says is not here: "
                      + waits_said(waiting), [held["document"]["sha256"] for held in waiting], own=False)
    return found, seen


# What is wrong with an input file.


def define_line(given: Any, *, at: str, prices: Any) -> tuple[Line, bytes]:
    """`contracts.experiment.define_line`, where every problem names a member of the input file. Raises BadInput."""
    problems = _unreadable(given) or experiments.input_problems(given)
    if problems:
        raise BadInput(problems)
    try:
        line, data = experiments.define_line(given, at=at, prices=prices)
        wrong = experiments.document_problems(finite.loads(data.decode("utf-8")))  # it must be read back
    except BadInput as exc:  # the input's own problems are told above, so these are the OCP check's
        wrong = exc.problems
    if wrong:
        raise BadInput([in_the_input(text, given) for text in wrong])
    return line, data


def _unreadable(given: Any) -> list[str]:
    """What the check of the input cannot look at: text that is not Unicode, a task id that is no text, and a list or an
    object where the name of a score belongs."""
    out = unprintable(given)
    if out or not isinstance(given, Mapping):
        return out
    tasks = given.get("tasks")
    ids = tasks.get("ids") if isinstance(tasks, Mapping) else None
    if isinstance(ids, list):
        out += [f"tasks.ids.{i}: a task id is text, got {_short(v)}" for i, v in enumerate(ids) if not isinstance(v, str)]
    judges = given.get("judges") if isinstance(given.get("judges"), list) else []
    for where, held in (("goal", given.get("goal")), *((f"judges.{i}", j) for i, j in enumerate(judges))):
        if isinstance(held, Mapping) and isinstance(held.get("score"), (list, dict)):
            out.append(f"{where}.score: the name of a score in scoring")
    return out


def unprintable(value: Any, where: str = "") -> list[str]:
    """Each member whose text cannot be printed, so that no other message may quote it."""
    return [f"{at}: text with half a character in it (a lone surrogate)" for at in _halves(value, where)]


def _halves(value: Any, where: str) -> Iterator[str]:
    """The members whose text cannot be written as UTF-8."""
    if isinstance(value, str):
        if not _whole(value):
            yield where or "the input"
    elif isinstance(value, Mapping):
        for name, held in value.items():
            at = _join(where, name if _whole(name) else ascii(name))
            if not _whole(name):
                yield at
            yield from _halves(held, at)
    elif isinstance(value, list):
        for i, held in enumerate(value):
            yield from _halves(held, _join(where, str(i)))


def _whole(text: str) -> bool:
    return not any("\ud800" <= c <= "\udfff" for c in text)


def _join(where: str, step: str) -> str:
    return f"{where}.{step}" if where else step


_IN_FLOW = re.compile(r"\$\['flow'\]((?:\['[^']*'\]|\[\d+\])*): (.*)", re.DOTALL)
_STEP = re.compile(r"\['([^']*)'\]|\[(\d+)\]")
_TASKS = {"holdout": "held_back"}
_JUDGE = {"kind": "by"}


def in_the_input(text: str, given: Mapping[str, Any]) -> str:
    """A refusal of the flow document, about the member of the input file that caused it."""
    found = _IN_FLOW.fullmatch(text)
    if found is None:
        said = text.removeprefix(f"flow.ext.{EXPERIMENT_KEY}: ")
        return said if re.split(r"[.:]", said)[0] in INPUT else f"the input: {text}"
    member = _member([name or index for name, index in _STEP.findall(found[1])], given)
    if member == "goal.margin" and is_number(given["goal"].get("margin")):
        return _margin(given)
    return f"{member}: {found[2]}"


def _member(steps: list[str], given: Mapping[str, Any]) -> str:
    """The member of the input file that a place in the flow document was made from."""
    top, *rest = steps or [""]
    if top == "objective":
        return ".".join(["goal", *rest[:1]])
    if top == "acceptance_rule":
        return "goal.accept_at"
    if top == "inputs":
        return ".".join(["tasks", *(_TASKS.get(s, s) for s in rest)])
    if top == "judges":
        return _judge_member(rest, given)
    if top == "configuration":
        return "candidates"
    if top == "ext":
        rest = rest[1:]
        top = rest[0] if rest else ""
        return ".".join(rest) if top in INPUT else "the input"
    return top if top in INPUT else "the input"


def _judge_member(rest: list[str], given: Mapping[str, Any]) -> str:
    """A judge takes its scale and range from the score it gives; an experiment with no judges has one for its goal."""
    judges, scores = given.get("judges") or [], [s["name"] for s in given["scoring"]]
    index, *more = rest or [""]
    judge = judges[int(index)] if index and judges else {}
    if not judges or more[:1] in (["range"], ["scale"]):
        score = judge.get("score") or given["goal"].get("score") or scores[0]
        return ".".join(["scoring", str(scores.index(score)), *(m for m in more[:1] if m in ("range", "scale"))])
    return ".".join(["judges", *([index] if index else []), *(_JUDGE.get(m, m) for m in more[:1])])


def _margin(given: Mapping[str, Any]) -> str:
    margin = given["goal"]["margin"]
    if margin == 0:
        return ("goal.margin: a margin of 0 cannot be used, because no number of runs can show that nothing at all is "
                "lost. Write the most you would give up of the score for a lower cost, as a number above 0")
    score = given["goal"].get("score") or given["scoring"][0]["name"]
    scoring = next(s for s in given["scoring"] if s["name"] == score)
    lo, hi = scoring["range"] if scoring["scale"] == "linear" else (0, 1)
    return (f"goal.margin: a margin of {_short(margin)} cannot be used, because it is so small a part of the range of "
            f"{score}, {_short(lo)} to {_short(hi)}, that no plan holds enough runs to check it. Write a larger one")


# What is in the log.


def put(log: Any, line: Line, data: bytes, seen: Snapshot | None = None) -> tuple[Line, bool]:
    """Write a define line and the document it names, unless the experiment is there. Gives the line that holds, and
    whether it was written now. `seen`: what the log held when the line was made, if it must still hold that. Raises
    Taken when the id has another input, Pending when that cannot be known yet, LogMoved when the log does not hold
    what was seen any more, and NotWritten."""
    now = log.snapshot() if seen is None else seen
    held = holding(log, now, line["experiment"])
    if held is None:
        _none_pending(now, line)
        log.attach(data)
        report = log.append([line], expect=None if seen is None else seen.stamp)
        if report.moved:
            raise LogMoved
        if report.ok:
            return line, report.count("written") == 1
        # One that waited for this very document, or came in between.
        held = holding(log, log.snapshot(), line["experiment"])
        if held is None:
            raise NotWritten("; ".join(item.reason or "" for item in report.items))
    first, found = held
    given = finite.loads(data.decode("utf-8"))["flow"]["ext"][EXPERIMENT_KEY]["input"]
    before = found.input if found is not None else {}
    if first["document"] != line["document"] and not same_json(before, given):
        raise Taken(f"experiment {line['experiment']!r} is defined already, with another input: "
                    + what_differs(before, given))
    return first, False


def holding(log: Any, seen: Snapshot, ident: str) -> tuple[Line, Experiment | None] | None:
    """The define line that holds an id in what a log held, with its experiment. None when no line does."""
    linked = resolve(seen.lines, log.attached)
    line = linked.defines.get(ident)
    return None if line is None else (line, linked.experiments.get(ident))


def _none_pending(seen: Snapshot, line: Line) -> None:
    """Raises Pending when an earlier define line of the id waits for a document other than this one. The earliest line
    of an id holds, so when that document comes it is what the experiment says, whatever was run under this one."""
    waiting = waiting_before(seen, line)
    if waiting:
        raise Pending(f"experiment {line['experiment']!r} is in the log already, and what it says is not here: "
                      + waits_said(waiting), [held["document"]["sha256"] for held in waiting])


def waiting_before(seen: Snapshot, line: Line) -> list[Line]:
    """The define lines of an id in a log that are before this one and wait for a document other than its own."""
    return [held for held in seen.held if kind_of(held) == "experiment" and held.get("event") == "define"
            and held["experiment"] == line["experiment"] and line_order(held) < line_order(line)
            and held["document"]["sha256"] != line["document"]["sha256"]]


def waits_said(waiting: list[Line]) -> str:
    """Which document each of several define lines waits for."""
    return "; ".join(f"its define line of {held['at']} waits for document {held['document']['sha256']}"
                     for held in waiting)


def what_differs(before: Any, now: Any, where: str = "") -> str:
    """The differences in one text. Of many, the first few and how many more there are."""
    return _first(differences(before, now, where))


def differences(before: Any, now: Any, where: str = "") -> list[str]:
    """What differs between the input in the log and one that is given, each with its member."""
    if isinstance(before, Mapping) and isinstance(now, Mapping):
        out: list[str] = []
        for name in sorted({*before, *now}):
            at = _join(where, name)
            if name not in now:
                out.append(f"{at} is {_short(before[name])} in the log and left out here")
            elif name not in before:
                out.append(f"{at} is left out in the log and {_short(now[name])} here")
            else:
                out += differences(before[name], now[name], at)
        return out
    if isinstance(before, list) and isinstance(now, list):
        if len(before) != len(now):
            return [f"{where} has {counted(len(before), 'entry', 'entries')} in the log and {len(now)} here"]
        return [text for i, pair in enumerate(zip(before, now)) for text in differences(*pair, _join(where, str(i)))]
    return [] if same_json(before, now) else [f"{where} is {_short(before)} in the log and {_short(now)} here"]


def _first(several: list[str]) -> str:
    more = len(several) - NAMED
    return "; ".join(several[:NAMED]) + (f"; and {counted(more, 'difference')} more" if more > 0 else "")


def _short(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return text if len(text) <= CUT else text[:CUT - 3] + "..."
