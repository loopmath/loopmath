"""The runner of the made up customer: the part that makes the runs `next` hands out.

`made_up` draws each run from the truth the scenario plants. `command` gives the same work to a command, as a
customer's own adapter would do it (`self drill --runner CMD`). The command is started once for each answer that
hands out runs. It reads one JSON object on its standard input:

    {"schema": "loopmath.drill-runs/1", "runs": [...], "scenario": {...}, "minute": 7}

`runs` are the runs as `next --json` handed them out. `scenario` names the made up experiment: its value on every
axis, and its seed. `minute` is the minute of the experiment at which the first of the runs starts. The command
prints one JSON object for each run, each on a line of its own, in any order:

    {"row": {...}, "scores": [...], "late": [...]}

`row` is the run's row (spec/harness-runs.md), under the id that was handed out. `scores` are the score lines
that are there at once, and `late` those that come later. Both may be left out.

This module is that command for the made up runner: `python -m loopmath.kit.thin.runner`.
"""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
from dataclasses import asdict
from typing import Any, Callable, Mapping, Sequence

from loopmath.contracts.builders import Drawn, draw_run

from .frame import Frame, frame
from .guard import own_process
from .matrix import Scenario

SCHEMA = "loopmath.drill-runs/1"
APART = 3  # minutes between the starts of two runs
PATIENCE = 600  # seconds a runner gets for the runs of one answer

Runner = Callable[[Sequence[Mapping[str, Any]], int], list[Drawn]]  # the runs, and the minute the first starts


class RunnerFailed(Exception):
    """The runner did not give what it was asked for."""


def made_up(fr: Frame, seed: int | None = None) -> Runner:
    """Draws each run from the truth the scenario plants. With a `seed` of its own it is the runner of a second
    machine: its run of a key is another draw than the first machine's run of that key."""
    seed = fr.scenario.seed if seed is None else seed

    def make(runs: Sequence[Mapping[str, Any]], minute: int) -> list[Drawn]:
        return [draw_run(fr.truth, fr.plan, run, seed, minute=minute + APART * i) for i, run in enumerate(runs)]

    return make


def command(line: str, fr: Frame) -> Runner:
    """Gives the runs to a command, and reads what it prints."""
    argv = shlex.split(line)

    def make(runs: Sequence[Mapping[str, Any]], minute: int) -> list[Drawn]:
        asked = {"schema": SCHEMA, "runs": list(runs), "scenario": asdict(fr.scenario), "minute": minute}
        try:
            with own_process():  # the customer's own runner, not a part of the application
                done = subprocess.run(argv, input=json.dumps(asked), capture_output=True, text=True, timeout=PATIENCE)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RunnerFailed(f"`{line}` did not run: {exc}") from exc
        if done.returncode != 0:
            raise RunnerFailed(f"`{line}` exited {done.returncode}: {done.stderr.strip()[-300:]}")
        return _read(done.stdout, [run["id"] for run in runs], line)

    return make


def _read(text: str, ids: list[str], line: str) -> list[Drawn]:
    """What the command printed, in the order of the runs that were asked for."""
    found: dict[str, Drawn] = {}
    for n, printed in enumerate(filter(None, map(str.strip, text.splitlines())), start=1):
        try:
            said = json.loads(printed)
            row = said["row"]
            ident = row["id"]
        except (ValueError, KeyError, TypeError):
            raise RunnerFailed(f"`{line}`: line {n} of what it printed is not an object with a `row`") from None
        if ident not in ids or ident in found:
            raise RunnerFailed(f"`{line}` gave a row for run {ident}, which it was not asked for, or gave it twice")
        found[ident] = Drawn(row, list(said.get("scores") or []), list(said.get("late") or []), said.get("quality"))
    missing = [ident for ident in ids if ident not in found]
    if missing:
        raise RunnerFailed(f"`{line}` gave no row for {len(missing)} of {len(ids)} runs, first {missing[0]}")
    return [found[ident] for ident in ids]


def main() -> int:
    """The made up runner as a command. It also prints `quality`, the truth of each run, which only the made up
    judges look at when they read a run again."""
    asked = json.load(sys.stdin)
    if asked.get("schema") != SCHEMA:
        print(f"error: the input is not {SCHEMA}", file=sys.stderr)
        return 1
    for drawn in made_up(frame(Scenario(**asked["scenario"])))(asked["runs"], asked["minute"]):
        print(json.dumps({"row": drawn.row, "scores": drawn.scores, "late": drawn.late, "quality": drawn.quality}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
