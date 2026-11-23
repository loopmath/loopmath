"""What to run next in one comparison of two arms of a run log (`loopmath rows next`, experimental).

A loop round your own agent runner asks, launches the runs it is given, appends one row per finished run
(`loopmath.harness_runs.append`) and asks again, until the answer is no longer `run`:

    ask(rows, tasks, base, cand) -> {"action": "run" | "adopt" | "reject" | "hold", "runs": [...], ...}

`ask` adds no statistics. It selects the comparison's rows from the log, lists the runs a planned pair still
lacks, and asks `loopmath.gate.decide`, whose answer it passes on. It imports no runner and reads only
`loopmath.harness-runs/0.1` rows (spec/harness-runs.md); docs/integration.md has a worked loop.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

from ..harness_runs import check_log, read
from ..harness_runs.check import arm_of

SCHEMA = "loopmath.rows.next/1"


class Refused(ValueError):
    """The comparison's rows cannot be planned on. `problems` are sentences that name the rows by their place
    in the log, from 1, as `check_log`'s do."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = problems


def plan(tasks: Sequence[str], r_max: int) -> dict[str, str]:
    """The planned pairs, in order, as `{pair key: task id}`: pair `i` (from 0) is on task `i mod T` of the `T`
    tasks and has the key `<task_id>#<i // T + 1>`, so every task is run once before any is run twice."""
    tasks = list(tasks)
    if not tasks or len(set(tasks)) < len(tasks) or not all(isinstance(task, str) and task for task in tasks):
        raise ValueError("tasks: one task id or more, each a string, each once")
    return {f"{tasks[i % len(tasks)]}#{i // len(tasks) + 1}": tasks[i % len(tasks)] for i in range(r_max)}


def _gain(decision: dict[str, Any]) -> float | None:
    """The mean gain a gate decision states, or None: compare states a mean from two scored pairs on."""
    mean = (decision["comparison"].get("gain") or {}).get("mean")
    return float(mean) if isinstance(mean, (int, float)) else None


def ask(rows: Iterable[dict[str, Any]], tasks: Sequence[str], base: str, cand: str, *, rule: str = "score:judge",
        r_max: int = 8, experiment: str | None = None, veto: Iterable[str] = ()) -> dict[str, Any]:
    """What to do next in the comparison of the arms `base` and `cand` on `tasks`, from the rows of one log.

    The comparison's rows are those of the two arms, in `experiment`, on a planned pair key (`plan`). Every other
    row is left out, so a log may hold more arms, more experiments and runs outside the plan. Without
    `experiment` the two arms' rows must be in one experiment, which is then the one read. A pair is complete
    when both arms have a row on it.

    - No complete pair is scored on both sides under `rule`: one more pair.
    - Else `gate.decide` on the rows of the complete pairs, under `GatePolicy(rule=rule, r_max=r_max)`. Its
      `replicate` asks for `n_more` pairs; its `adopt` and `reject` pass through.
    - `veto` names scores in `outcome.scores` (one judge each, say). On an adopt the gate is asked again, on the
      same rows, under `score:NAME` for each; a gain whose mean is missing or below 0 turns the adopt into `hold`.

    The answer, JSON-ready: `schema`; `action`; `runs`, the missing sides of the next incomplete planned pairs,
    in order, each `{"task_id", "arm", "pair"}` (a stored row is never asked for again, and a run that ended
    before its row was written is asked for once more); `why`; `pairs` (`planned`, `complete`, `scored`);
    `arms`, `check_log`'s summaries of the comparison's rows; `gate`, the gate's decision as JSON, or None when
    it was not asked; and `veto`, each named score's mean gain, or None when no veto was asked on an adopt.
    `hold` means nothing is decided and no run is left to launch: a person looks.

    Raises `Refused` for rows `check_log` finds a problem among, and for a row whose task is not its pair's.
    Raises `ValueError` for an `r_max` under 2 (the gate adopts from 2 pairs on), for what the gate refuses (a
    rule the rows cannot be read under, mixed score scales) and for two arms with rows in more than one
    experiment when none is named.
    """
    from ..compare import check_rule, observe
    from ..gate import GatePolicy, decide

    if base == cand:
        raise ValueError(f"base and cand are both {base!r}: a comparison is of two arms")
    if isinstance(r_max, bool) or not isinstance(r_max, int) or r_max < 2:
        raise ValueError(f"r_max must be a whole number of pairs, 2 or more: the gate adopts from 2 on (got {r_max!r})")
    policy = GatePolicy(rule=rule, r_max=r_max)
    planned = plan(tasks, r_max)
    veto = (veto,) if isinstance(veto, str) else tuple(veto)
    mine = [(n, row) for n, row in enumerate(rows, 1) if arm_of(row) in (base, cand)]
    if experiment is None:
        named = list(dict.fromkeys(row.get("experiment") for _, row in mine))
        if len(named) > 1:
            raise ValueError(f"arms {base!r} and {cand!r} have rows in {len(named)} experiments ("
                             + ", ".join("none" if name is None else repr(name) for name in named)
                             + "): name the comparison's experiment")
        experiment = named[0] if named else None
    mine = [(n, row) for n, row in mine if row.get("experiment") == experiment and row.get("pair") in planned]
    report = check_log([row for _, row in mine], places=[n for n, _ in mine])
    problems = report["problems"] + [
        f"row {n}: on pair {row['pair']!r}, which is planned on task {planned[row['pair']]!r}, and its task is "
        f"{row['task_id']!r}; a planned pair is one task" for n, row in mine if row["task_id"] != planned[row["pair"]]]
    if problems:
        raise Refused(problems)

    sides = {(row["pair"], arm_of(row)): row for _, row in mine}
    complete = [key for key in planned if (key, base) in sides and (key, cand) in sides]
    base_rows, cand_rows = [sides[key, base] for key in complete], [sides[key, cand] for key in complete]

    def scored(row: dict[str, Any]) -> bool:
        try:
            return observe(row, rule).outcome is not None  # the gate's own reading of a run
        except ValueError:  # a direction the rule does not have: the gate refuses it, for the whole input
            return True

    n_scored = sum(scored(sides[key, base]) and scored(sides[key, cand]) for key in complete)
    gate, gains, more = None, None, 0
    if not n_scored:
        if any(arm["scored"] for arm in report["arms"]):  # scores, and none of this rule's name: the rule is refused
            check_rule(rule, [row for _, row in mine], [])
        action, more, why = "run", 1, f"no pair is scored on both sides under the rule {rule} yet"
    else:
        decision = decide(base_rows, cand_rows, policy)
        gate, why = decision.to_json(), "; ".join(decision.reasons)
        action, more = ("run", decision.n_more) if decision.action == "replicate" else (decision.action, 0)
    if action == "adopt" and veto:
        gains = {name: _gain(decide(base_rows, cand_rows, GatePolicy(rule=f"score:{name}", r_max=r_max)).to_json())
                 for name in veto}
        if any(gain is None or gain < 0 for gain in gains.values()):
            action, why = "hold", "the judges split: the gain is " + ", ".join(
                f"{'missing' if gain is None else format(gain, '+.3g')} on {name}" for name, gain in gains.items())
    runs = [{"task_id": planned[key], "arm": arm, "pair": key}
            for key in [key for key in planned if key not in complete][:more]
            for arm in (base, cand) if (key, arm) not in sides]
    if action == "run" and not runs:
        action, why = "hold", f"{why}; all {len(planned)} planned pairs are run"
    return {"schema": SCHEMA, "action": action, "runs": runs, "why": why,
            "pairs": {"planned": len(planned), "complete": len(complete), "scored": n_scored},
            "arms": report["arms"], "gate": gate, "veto": gains}


# ================================================================ loopmath rows next
def read_tasks(path: str | Path) -> list[str]:
    """The task ids of a tasks file: JSON lines, each an id or an object with an `id`. Raises ValueError."""
    try:
        lines = Path(path).expanduser().read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"--tasks {path}: cannot read: {exc}") from None
    tasks = []
    for n, line in enumerate(lines, 1):
        if line.strip():
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"--tasks {path}:{n}: not JSON ({exc.msg})") from None
            task = value.get("id") if isinstance(value, dict) else value
            if not isinstance(task, str) or not task:
                raise ValueError(f"--tasks {path}:{n}: a task is an id, or an object with an id")
            tasks.append(task)
    return tasks


def _lines(answer: dict[str, Any], base: str, cand: str) -> list[str]:
    """The answer as text: what to do, the runs to launch, the pairs so far, and why."""
    from ..harness_runs.commands import _counted, _listed

    runs, pairs = answer["runs"], answer["pairs"]
    n_pairs = len({run["pair"] for run in runs})
    head = {"run": f"run {_counted(len(runs), 'run')}, for {_counted(n_pairs, 'more pair')}",
            "adopt": f"adopt {cand}", "reject": f"reject {cand}, keep {base}",
            "hold": "hold: nothing is decided and no run is left to launch"}[answer["action"]]
    reasons = (answer["gate"] or {}).get("reasons") or []
    why = reasons if "; ".join(reasons) == answer["why"] else [answer["why"]]  # the gate's reasons, a line each
    return [f"rows next: {head}",
            *_listed([f"task {run['task_id']}, arm {run['arm']}, pair {run['pair']}" for run in runs], "run"),
            f"pairs: {pairs['planned']} planned, {pairs['complete']} complete, {pairs['scored']} scored on both sides",
            f"why: {why[0]}", *(f"  {reason}" for reason in why[1:])]


def rows_next(args: argparse.Namespace) -> int:
    """`loopmath rows next FILE --base A --cand B --tasks T`: `ask` on the rows of FILE. Exit 0 with the answer,
    whatever its action; exit 1 for a file that does not read and for a comparison `ask` refuses."""
    from ..harness_runs.commands import _counted, _listed
    from ..store.commands import _error, _out

    path = Path(args.file).expanduser()
    try:
        answer = ask(read(path), read_tasks(args.tasks), args.base, args.cand, rule=args.rule, r_max=args.r_max,
                     experiment=args.experiment, veto=args.veto or ())
    except Refused as exc:
        message = f"{path}: {_counted(len(exc.problems), 'problem')} in the comparison's rows"
        code = _error(args, "rows.next", message, 1, file=str(path), problems=exc.problems)
        print("\n".join(_listed(exc.problems, "problem")), file=sys.stderr)
        return code
    except ValueError as exc:
        return _error(args, "rows.next", re.sub(r"^r_max\b", "--r-max", str(exc)), 1, file=str(path))
    return _out(args, "rows.next", {"ok": True, "file": str(path), **answer}, _lines(answer, args.base, args.cand))
