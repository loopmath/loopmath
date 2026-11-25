"""`self import`: the data of 0.4.6, once, into the log (D24).

Every finished run becomes a run line with its document attached. A frontier, a check, a screen or a flow becomes an
experiment, and its runs are in it. A line's times come from the old records, so importing a folder twice writes nothing
the second time.
"""

from __future__ import annotations

import errno
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from ..contracts import experiment as experiments
from ..contracts.canon import sha256
from ..contracts.lines import Line, check_attached, check_line, key_of, kind_of, line_id, named_files, plan_append
from . import old_experiments
from .old_experiments import CannotBe, OldExperiment, run_line
from .old_home import OldHome, OldRun, left
from .scores import qualities

PAYLOAD = "loopmath.import/1"
SHOWN = 5  # how many ids the text names of those that share a reason
SAME = 1e-9  # two qualities that differ by less are one
OF_A_RUN = {"outcome": ("accepted", "by", "score", "judge", "name", "scale", "better", "scores", "judges"),
            "cost": ("usd", "complete", "partial_usd"), "chosen": ("by", "p", "predicted")}


class BadFlow(ValueError):
    """A flow folder that was named cannot be read."""


@dataclass
class Target:
    """What an import writes to: a log, with the prices and the scorer that `score show` would take. `files` are the
    documents that may be attached, by sha256."""

    log: Any
    snapshot: Any
    prices: Any
    scorer: Any
    files: dict[str, bytes]
    known: dict[str, Line] = field(init=False)
    defined: dict[str, list[str]] = field(init=False)  # the document of each experiment

    def __post_init__(self) -> None:
        self.known = {line_id(line): line for line in (*self.snapshot.lines, *self.snapshot.held)}
        self.defined = {line["experiment"]: named_files(line) for line in self.known.values()
                        if kind_of(line) == "experiment" and line.get("event") == "define"}

    def attached(self, sha: str) -> bytes | None:
        return self.files[sha] if sha in self.files else self.log.attached(sha)

    def define(self, found: OldExperiment) -> Line:
        """The line that defines an experiment. Its document may be attached from now on."""
        line, data = experiments.define_line(found.input, at=found.at, prices=self.prices)
        self.files[named_files(line)[0]] = data
        return line

    def about(self, experiment: str, runs: Iterable[str]) -> list[Line]:
        """The lines of the log that say something of an experiment, or of one of those runs."""
        named = {ident for ident, line in self.known.items() if line.get("experiment") == experiment}.union(runs)
        return [line for ident, line in self.known.items() if ident in named or line.get("run") in named
                or kind_of(line) == "experiment" and not line.get("experiment")]


@dataclass
class Plan:
    """What an import does. `alone` is why a run is imported on its own though 0.4.6 had it in an experiment."""

    experiments: list[OldExperiment] = field(default_factory=list)
    left: list[dict[str, str]] = field(default_factory=list)
    alone: dict[str, str] = field(default_factory=dict)
    in_experiment: dict[str, OldExperiment] = field(default_factory=dict)  # by run id


def load_flows(paths: Iterable[Path]) -> list[Any]:
    """The flow folders that were named. Raises BadFlow."""
    from ..flows import folder as folders

    out = []
    for path in paths:
        try:
            out.append(folders.load(path))
        except ValueError as exc:
            raise BadFlow(str(exc)) from None
    return out


# What is there.


def plan(old: OldHome, flows: Sequence[Any], into: Target) -> Plan:
    """The experiments of an old home, and for each run whether it is in one. A run is in the first that has it: a line
    has one id, so a run is imported once."""
    out = Plan(left=list(old.left))
    for make, records, name in ((old_experiments.frontier, old.records["frontiers"], "frontier"),
                                (old_experiments.check, old.records["checks"], "check"),
                                (old_experiments.screen, old.records["screens"], "screen")):
        more = () if name == "frontier" else (old.config,)
        for rec in records:
            _add(out, old.runs, into, name, str(rec.get(name)), make, rec, old.runs, *more)
    for folder in flows:
        _add(out, old.runs, into, "flow", folder.flow.id, old_experiments.flow, folder, old.runs)
    given = {folder.flow.id for folder in flows}
    there = {held.get("id") for run in old.runs.values() if isinstance(held := run.doc["run"].get("flow"), Mapping)}
    for ident in sorted(str(x) for x in there - given if x):
        out.left.append(left("flow", ident, "its folder is not in the old home, so its runs are imported on their own; "
                             "to have them in an experiment, name the folder with --flow at the first import"))
    return out


def _add(out: Plan, runs: Mapping[str, OldRun], into: Target, what: str, ident: str, make: Any, *given: Any) -> None:
    try:
        found = make(*given)
        if any(one.id == found.id for one in out.experiments):
            raise CannotBe("another experiment of this import has that id")
        for run in [run for run in found.runs if run in out.in_experiment]:
            other = out.in_experiment[run]
            found.left[run] = f"it is in {other.of} {other.id} already"
            del found.runs[run]
        found = _as_it_was(found, runs, into)
    except (ValueError, TypeError, KeyError, AttributeError) as exc:  # CannotBe, or a record not as 0.4.6 wrote it
        why = str(exc) if isinstance(exc, CannotBe) else f"its record cannot be read: {exc!r}"
        out.left.append(left(what, ident, f"it cannot be an experiment, and its runs are imported on their own: {why}"))
        return
    out.in_experiment.update((run, found) for run in found.runs)
    for run, why in found.left.items():
        if run not in out.in_experiment:
            out.alone.setdefault(run, why)
    out.left += [left(kind, name, why) for kind, name, why in found.missing]
    out.experiments.append(found)


# The scores.


def _as_it_was(found: OldExperiment, runs: Mapping[str, OldRun], into: Target) -> OldExperiment:
    """The experiment in a way in which each run keeps the score that 0.4.6 read of it: with the readings of its judges,
    or else with that score alone. One that the log has is as it is there. CannotBe when there is no such way."""
    ways = [found, old_experiments.as_read(found)]
    before = into.defined.get(found.id)
    if before is not None:
        ways = [one for one in ways if named_files(into.define(one)) == before]
        if not ways:
            raise CannotBe("the log has an experiment of that id with another definition")
    reasons = []
    for one in ways:
        why = _moved(one, runs, into)
        if why is None:
            return one
        reasons.append(why)
    if before is None:
        raise CannotBe(reasons[0])
    [one] = ways
    stay = {run: line for run, line in one.runs.items() if run in into.known}
    alone = {run: f"with it in {one.of} {one.id}, {reasons[0]}" for run in one.runs if run not in stay}
    return replace(one, runs=stay, left={**one.left, **alone})


def _moved(found: OldExperiment, runs: Mapping[str, OldRun], into: Target) -> str | None:
    """Which run of an experiment would have another score than 0.4.6 read, or None. An experiment that the log does not
    have is judged with all its runs first, so that an import says the same when it finds them in the log."""
    lines = {run: run_line(runs[run], members, found.id) for run, members in found.runs.items()}
    lines = {run: line for run, line in lines.items() if not _problems(line, runs[run].data)}
    there = {run for run, line in lines.items() if run in into.known and _changed(into.known[run], runs[run]) is None
             and _other(into.known[run], line) is None}
    new = lines.keys() - into.known.keys()
    defined = found.id in into.defined
    for written in ([] if defined else [lines.keys() - there]) + [new]:
        if not written:
            continue
        log = {line_id(line): line for line in into.about(found.id, lines)}
        log.update((run, lines[run]) for run in written)
        define = [] if defined else [into.define(found)]
        told = qualities([*log.values(), *define], into.attached, into.prices, found.id, into.scorer)
        was = old_experiments.wanted(found)
        differ = sorted(run for run in there | written if not _same(told.get(run), was[run]))
        if differ:
            more = f", and {len(differ) - 1} more differ" if len(differ) > 1 else ""
            return (f"run {differ[0]} would have {_said(told.get(differ[0]))}, and loopmath 0.4 read "
                    f"{_said(was[differ[0]])} on 0 to 1{more}")
    return None


def _same(one: float | None, other: float | None) -> bool:
    return one is other if one is None or other is None else math.isclose(one, other, rel_tol=0.0, abs_tol=SAME)


def _said(value: float | None) -> str:
    return "no score" if value is None else f"the score {value:.10g}"


def _other(before: Line, line: Line) -> str | None:
    """What of a run's line in the log is not what this import would write: where it is in its experiment, or what it
    says of the run. None when they are the same, whatever else the line in the log has."""
    if before.get("experiment") != line.get("experiment"):
        return f"in experiment {before.get('experiment')!r}"
    if key_of(before) != key_of(line):
        return "under another candidate, task or block"
    one, two = _facts(before), _facts(line)
    differ = [name for name in {**one, **two} if one.get(name) != two.get(name)]
    return f"with another {', '.join(differ)}" if differ else None


def _facts(line: Line) -> dict[str, Any]:
    """What a run's line says of the run, member by member."""
    out = {"status": line.get("status") or "done", "replaces": line.get("replaces")}
    for member, names in OF_A_RUN.items():
        out.update({f"{member}.{name}": (line.get(member) or {}).get(name) for name in names})
    if out["cost.usd"] is None:  # else the dollars do not come from the tokens
        out["cost.tokens"] = (line.get("cost") or {}).get("tokens")
    return out


# Writing.


def write(log: Any, old: OldHome, flows: Sequence[Any], prices: Any, scorer: Any) -> dict[str, Any]:
    """Import an old home into a log, and say what was done. A file is attached only when a line that the log takes
    names it, so what is refused leaves nothing."""
    snapshot = log.snapshot()
    for part in snapshot.problems:
        if part["code"] == "log_unreadable":  # an append would say so, and the files would be there by then
            raise OSError(errno.EIO, f"nothing was written, since a part of the log cannot be read ({part['why']})",
                          part["place"])
    into = Target(log, snapshot, prices, scorer, {sha256(run.data): run.data for run in old.runs.values()})
    made = plan(old, flows, into)
    status, defines = _define(made, into)
    counts = {"written": 0, "unchanged": 0}
    new: list[Line] = []
    for run in old.runs.values():
        line = _line(made, run)
        if run.id in into.known:
            counts["unchanged"] += _there(made, into.known[run.id], run, line)
        elif line is not None:
            new.append(line)
    write_lines, items = plan_append(snapshot, [*defines, *new], into.attached)
    _refused(made, items)
    named = {sha for line in (*write_lines, *snapshot.held) for sha in named_files(line)}  # what waits has it again
    for sha, data in into.files.items():
        if sha in named:
            log.attach(data)
    done = log.append(write_lines).items if write_lines else []
    _refused(made, done)  # another program may have written meanwhile
    counts["written"] = sum(1 for item in done if item.kind == "run" and item.status == "written")
    counts["unchanged"] += sum(1 for item in done if item.kind == "run" and item.status == "unchanged")
    counts["not_imported"] = len({item["id"] for item in made.left if item["what"] == "run"})
    return _payload(old, made, status, counts)


def _there(made: Plan, before: Line, run: OldRun, line: Line | None) -> bool:
    """Whether a run that the log has is the one this import would write. If not, it is listed."""
    why = _changed(before, run)
    if why is not None:
        _not_in(made, run.id, why)
        return False
    found = made.in_experiment.get(run.id)
    if found is None or line is None:
        return True
    if not before.get("experiment"):
        made.in_experiment.pop(run.id)
        made.alone[run.id] = (f"an earlier import wrote it on its own, so it cannot be in {found.of} {found.id} now: "
                              "a run has one line")
        return True
    other = _other(before, line)
    if other is not None:
        _not_in(made, run.id, f"the log has it {other}, so it cannot be in {found.of} {found.id} as it was: a run has "
                              "one line")
    return other is None


def _line(made: Plan, run: OldRun) -> Line | None:
    """The line to write for a run, or None when the log cannot hold it."""
    found = made.in_experiment.get(run.id)
    line = run_line(run, found.runs[run.id], found.id) if found else run_line(run)
    problems = _problems(line, run.data)
    if problems and found is not None:
        made.in_experiment.pop(run.id)
        made.alone[run.id] = f"its line cannot be in {found.of} {found.id}: {'; '.join(problems)}"
        line = run_line(run)
        problems = _problems(line, run.data)
    if problems:
        _not_in(made, run.id, f"the log cannot hold it: {'; '.join(problems)}")
        return None
    return line


def _problems(line: Line, data: bytes) -> list[str]:
    return check_line(line) or check_attached(line, data)


def _refused(made: Plan, items: Iterable[Any]) -> None:
    """List the runs the log does not take."""
    for item in items:
        if item.status == "refused" and item.kind == "run":
            _not_in(made, str(item.id), f"the log refuses it: {item.reason}")


def _not_in(made: Plan, run: str, why: str) -> None:
    made.left.append(left("run", run, why))
    made.alone.pop(run, None)
    made.in_experiment.pop(run, None)


def _define(made: Plan, into: Target) -> tuple[dict[str, str], list[Line]]:
    """What becomes of each define line, and those to write. An experiment that cannot be written has its runs on their
    own."""
    status = {found.id: "unchanged" if found.id in into.defined else "written" for found in made.experiments}
    lines = [into.define(found) for found in made.experiments if status[found.id] == "written"]
    for item, line in zip(plan_append(into.snapshot, lines, into.attached)[1], list(lines)):
        if item.status == "refused":
            found = next(f for f in made.experiments if f.id == line["experiment"])
            made.experiments.remove(found)
            made.left.append(left(found.of, found.id, f"the log refuses it: {item.reason}; its runs that the log does "
                                                      "not have are imported on their own"))
            for run in found.runs:
                made.in_experiment.pop(run, None)
            status.pop(found.id, None)
            lines.remove(line)
    return status, lines


def _changed(before: Line, run: OldRun) -> str | None:
    """Why a run that the log has cannot be imported again, or None when it is there as it is."""
    if kind_of(before) != "run":
        return f"the log has a {kind_of(before)} with its id"
    if named_files(before) == [sha256(run.data)]:
        return None
    return ("the log has it with another document: it has changed in the old home since it was imported, and a line of "
            "the log does not change")


# What to say.


def _payload(old: OldHome, made: Plan, status: Mapping[str, str], counts: Mapping[str, int]) -> dict[str, Any]:
    inside: dict[str, int] = {}
    for found in made.in_experiment.values():
        inside[found.id] = inside.get(found.id, 0) + 1
    return {"schema": PAYLOAD, "from": str(old.path), "runs": dict(counts),
            "experiments": [{"experiment": f.id, "was": f.of, "status": status[f.id],
                             "candidates": len(f.input["candidates"]), "tasks": len(f.input["tasks"]["ids"]),
                             "runs": inside.get(f.id, 0)} for f in made.experiments],
            "on_their_own": _by_reason({"what": "run", "id": run, "why": why} for run, why in made.alone.items()),
            "not_imported": _by_reason(made.left)}


def _by_reason(items: Iterable[Mapping[str, str]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[str]] = {}
    for item in items:
        groups.setdefault((item["what"], item["why"]), []).append(item["id"])
    return [{"what": what, "why": why, "ids": sorted(ids)} for (what, why), ids in groups.items()]


def text(payload: Mapping[str, Any]) -> str:
    """What an import did, for people."""
    runs = payload["runs"]
    out = [f"runs: {runs['written']} written, {runs['unchanged']} there already, {runs['not_imported']} not imported"]
    out += [f"experiment {e['experiment']} (a {e['was']}): {e['candidates']} candidates, {e['tasks']} tasks, "
            f"{e['runs']} runs, {'written' if e['status'] == 'written' else 'there already'}"
            for e in payload["experiments"]]
    for title, member in (("imported on their own", "on_their_own"), ("not imported", "not_imported")):
        if payload[member]:
            out += ["", f"{title}:"]
            out += [f"  {item['what']} {_ids(item['ids'])}: {item['why']}" for item in payload[member]]
    return "\n".join(out)


def _ids(ids: Sequence[str]) -> str:
    more = len(ids) - SHOWN
    return ", ".join(ids[:SHOWN]) + (f" and {more} more" if more > 0 else "")
