"""`self import`: the data of 0.4.6, once, into the log (D24).

Every finished run becomes a run line with its document attached. A frontier, a check, a screen or a flow becomes an
experiment, and its runs are in it. A line's times come from the old records, so importing a folder twice writes nothing
the second time.
"""

from __future__ import annotations

import errno
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from ..contracts import experiment as experiments
from ..contracts.canon import sha256
from ..contracts.lines import Line, check_attached, check_line, key_of, kind_of, line_id, named_files, plan_append
from . import old_experiments
from .old_experiments import CannotBe, OldExperiment, run_line
from .old_home import OldHome, OldRun, left

PAYLOAD = "loopmath.import/1"
SHOWN = 5  # how many ids the text names of those that share a reason


class BadFlow(ValueError):
    """A flow folder that was named cannot be read."""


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


def plan(old: OldHome, flows: Sequence[Any] = ()) -> Plan:
    """The experiments of an old home, and for each run whether it is in one. A run is in the first that has it: a line
    has one id, so a run is imported once."""
    out = Plan(left=list(old.left))
    for make, records, name in ((old_experiments.frontier, old.records["frontiers"], "frontier"),
                                (old_experiments.check, old.records["checks"], "check"),
                                (old_experiments.screen, old.records["screens"], "screen")):
        more = () if name == "frontier" else (old.config,)
        for rec in records:
            _add(out, name, str(rec.get(name)), make, rec, old.runs, *more)
    for folder in flows:
        _add(out, "flow", folder.flow.id, old_experiments.flow, folder, old.runs)
    given = {folder.flow.id for folder in flows}
    there = {held.get("id") for run in old.runs.values() if isinstance(held := run.doc["run"].get("flow"), Mapping)}
    for ident in sorted(str(x) for x in there - given if x):
        out.left.append(left("flow", ident, "its folder is not in the old home, so its runs are imported on their own; "
                             "to have them in an experiment, name the folder with --flow at the first import"))
    return out


def _add(out: Plan, what: str, ident: str, make: Any, *given: Any) -> None:
    try:
        found = make(*given)
    except (ValueError, TypeError, KeyError, AttributeError) as exc:  # CannotBe, or a record not as 0.4.6 wrote it
        why = str(exc) if isinstance(exc, CannotBe) else f"its record cannot be read: {exc!r}"
        out.left.append(left(what, ident, f"it cannot be an experiment, and its runs are imported on their own: {why}"))
        return
    for run in list(found.runs):
        if run in out.in_experiment:
            other = out.in_experiment[run]
            found.left[run] = f"it is in {other.of} {other.id} already"
            del found.runs[run]
        else:
            out.in_experiment[run] = found
    for run, why in found.left.items():
        if run not in out.in_experiment:
            out.alone.setdefault(run, why)
    out.left += [left(kind, name, why) for kind, name, why in found.missing]
    out.experiments.append(found)


# Writing.


def write(log: Any, old: OldHome, flows: Sequence[Any], prices: Any) -> dict[str, Any]:
    """Import an old home into a log, and say what was done. A file is attached only when a line that the log takes
    names it, so what is refused leaves nothing."""
    made = plan(old, flows)
    snapshot = log.snapshot()
    for part in snapshot.problems:
        if part["code"] == "log_unreadable":  # an append would say so, and the files would be there by then
            raise OSError(errno.EIO, f"nothing was written, since a part of the log cannot be read ({part['why']})",
                          part["place"])
    known = {line_id(line): line for line in (*snapshot.lines, *snapshot.held)}
    files = {sha256(run.data): run.data for run in old.runs.values()}

    def there(sha: str) -> bytes | None:
        return files[sha] if sha in files else log.attached(sha)

    status, defines = _define(snapshot, made, known, files, prices, there)
    counts = {"written": 0, "unchanged": 0}
    new: list[Line] = []
    for run in old.runs.values():
        line = _line(made, run)
        if run.id in known:
            counts["unchanged"] += _there(made, known[run.id], run, line)
        elif line is not None:
            new.append(line)
    write_lines, items = plan_append(snapshot, [*defines, *new], there)
    _refused(made, items)
    named = {sha for line in (*write_lines, *snapshot.held) for sha in named_files(line)}  # what waits has it again
    for sha, data in files.items():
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
    if found is None or line is None or before == line:
        return True
    if not before.get("experiment"):
        made.in_experiment.pop(run.id)
        made.alone[run.id] = (f"an earlier import wrote it on its own, so it cannot be in {found.of} {found.id} now: "
                              "a run has one line")
        return True
    where = (f"in experiment {before['experiment']!r}" if before["experiment"] != found.id
             else "under another candidate, task or block" if key_of(before) != key_of(line)
             else "with another outcome or status")
    _not_in(made, run.id, f"the log has it {where}, so it cannot be in {found.of} {found.id} as it was: a run has one "
                          "line")
    return False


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


def _define(snapshot: Any, made: Plan, known: Mapping[str, Line], files: dict[str, bytes], prices: Any, there: Any,
            ) -> tuple[dict[str, str], list[Line]]:
    """What becomes of each define line, and those to write. Their documents go to `files`. An experiment that cannot be
    written has its runs on their own."""
    defined = {line["experiment"]: named_files(line) for line in known.values()
               if kind_of(line) == "experiment" and line.get("event") == "define"}
    status: dict[str, str] = {}
    lines: list[Line] = []
    for found in list(made.experiments):
        line, data = experiments.define_line(found.input, at=found.at, prices=prices)
        files[named_files(line)[0]] = data
        if found.id not in defined:
            lines.append(line)
            status[found.id] = "written"
            defined[found.id] = named_files(line)
        elif defined[found.id] == named_files(line):
            status[found.id] = "unchanged"
        else:
            _drop(made, found, "the log has an experiment of that id with another definition")
    for item, line in zip(plan_append(snapshot, lines, there)[1], list(lines)):
        if item.status == "refused":
            found = next(f for f in made.experiments if f.id == line["experiment"])
            _drop(made, found, f"the log refuses it: {item.reason}")
            status.pop(found.id, None)
            lines.remove(line)
    return status, lines


def _drop(made: Plan, found: OldExperiment, why: str) -> None:
    made.experiments.remove(found)
    made.left.append(left(found.of, found.id, f"{why}; its runs that the log does not have are imported on their own"))
    for run in found.runs:
        made.in_experiment.pop(run, None)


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
