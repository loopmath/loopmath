"""What to run next in one comparison of two arms of a run log (`loopmath rows next`, experimental).

A loop round your own agent runner asks, launches the runs it is given, appends one row per finished run
(`loopmath.harness_runs.append`) and asks again, until the answer is no longer `run`:

    ask(rows, tasks, base, cand) -> {"action": "run" | "adopt" | "reject" | "hold", "runs": [...], ...}

`ask` adds no statistics. It selects the comparison's rows from the log, lists the runs a planned pair still
lacks, and asks an engine that ships: `loopmath.gate.decide`, whose answer it passes on, or, with a `margin`,
`loopmath.compare.paired` and the flow check's rule. It imports no runner and reads only
`loopmath.harness-runs/0.1` rows (spec/harness-runs.md); docs/integration.md has a worked loop.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

from ..harness_runs import check_log, read
from ..harness_runs.check import arm_of
from ..harness_runs.rows import _number, experiment_problem

SCHEMA = "loopmath.rows.next/1"
FLAGS = {"r_max": "--r-max", "experiment": "--experiment", "veto": "--veto", "margin": "--margin",
         "loss_margin": "--margin"}  # what a refusal's first word is called on the command line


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
    named = all(isinstance(task, str) and task.strip() for task in tasks)  # ids a row can carry (`check_row`)
    if not tasks or not named or len(set(tasks)) < len(tasks):
        raise ValueError("tasks: one task id or more, each a string, each once")
    return {f"{tasks[i % len(tasks)]}#{i // len(tasks) + 1}": tasks[i % len(tasks)] for i in range(r_max)}


def _gain(decision: dict[str, Any]) -> float | None:
    """The mean gain a gate decision states, or None: compare states a mean from two scored pairs on. It is
    rounded to six places and keeps its sign: a mean under 0 by less than that is -0.0."""
    mean = (decision["comparison"].get("gain") or {}).get("mean")
    return float(mean) if isinstance(mean, (int, float)) else None


def _below(gain: float | None) -> bool:
    """Whether a veto score's gain turns an adopt down: missing, or under 0 by any amount (the sign, not the
    rounded size)."""
    return gain is None or math.copysign(1.0, gain) < 0


def _stated(gain: float | None) -> str:
    if gain is None:
        return "missing"
    return "under 0 by less than 0.000001" if not gain and _below(gain) else format(gain, "+.3g")


def _declares(row: dict[str, Any], name: str) -> bool:
    """Whether the row's outcome names the score, scored or not: a declared null is a score that is not in yet."""
    out = row.get("outcome") if isinstance(row.get("outcome"), dict) else {}
    scores = out.get("scores") if isinstance(out.get("scores"), dict) else {}
    return name in scores or ("score" in out and (out.get("name") or "judge") == name)


def ask(rows: Iterable[dict[str, Any]], tasks: Sequence[str], base: str, cand: str, *, rule: str = "score:judge",
        r_max: int = 8, experiment: str | None = None, veto: Iterable[str] = (),
        margin: float | None = None) -> dict[str, Any]:
    """What to do next in the comparison of the arms `base` and `cand` on `tasks`, from the rows of one log.

    The comparison's rows are those of the two arms, in `experiment`, on a planned pair key (`plan`). Every other
    row is left out, so a log may hold more arms, more experiments and runs outside the plan. Without
    `experiment` the two arms' planned rows must be in one experiment, which is then the one read. A pair is
    complete when both arms have a row on it.

    A run is read as compare reads it, but for an outage: a failed run with no verdict of its own
    (`outcome.accepted`) is unscored under every rule, never a rejection. Its row still fills its planned side.

    - No complete pair is scored on both sides under `rule`: one more pair. (Under a `margin` the complete
      pairs' dollars are asked about first, see below.)
    - Else `gate.decide` on the rows of the complete pairs, under `GatePolicy(rule=rule, r_max=r_max)`. Its
      `replicate` asks for `n_more` pairs; its `adopt` and `reject` pass through.
    - `veto` names scores in `outcome.scores` (one judge each, say). On an adopt the gate is asked again, on the
      same rows, under `score:NAME` for each; a gain whose mean is missing or below 0 turns the adopt into `hold`.
    - `margin` asks the cost question instead, which the gate cannot (its floor is 0 or more): is the candidate
      cheaper, and worse by less than `margin` on the score `rule` names? `compare.paired` gives P(candidate
      minus base > -margin) and P(cheaper) on the complete pairs, and the flow check's rule decides
      (`flows.check.decide`, always as `one_look_early_reject`): reject at any look when either is at most 0.05;
      adopt only at the final look, all `r_max` pairs scored and priced, when both are at least 0.95, else
      reject there. Dollars are read on every complete pair, scored or not, so a dearer candidate is rejected
      while its scores are still out. A run with no dollars never adopts, nor do dollars compare states no
      cost range for. More pairs come in the gate's batches (`GatePolicy.look_points`).

    The answer, JSON-ready: `schema`; `action`; `runs`, the missing sides of the next incomplete planned pairs,
    in order, each `{"task_id", "arm", "pair"}` (a stored row is never asked for again, and a run that ended
    before its row was written is asked for once more); `why`; `pairs` (`planned`, `complete`, `scored`);
    `arms`, `check_log`'s summaries of the comparison's rows; `gate`, the gate's decision as JSON, or None when
    it was not asked; `veto`, each named score's mean gain, or None when no veto was asked on an adopt; and
    `margin`, None or `{"loss", "p_no_worse", "p_cheaper", "threshold", "stop"}`. A number JSON cannot hold (a
    total past the largest float) is None. `hold` means nothing is decided and no run is left to launch: a
    person looks.

    Raises `Refused` for rows `check_log` finds a problem among, and for a row whose task is not its pair's.
    Raises `ValueError`, before any run is asked for, for an arm or an experiment no row can carry, an `r_max`
    under 2 (the gate adopts from 2 pairs on), a rule or a veto name that does not parse, and a `margin` that is
    not above 0, has no score rule or comes with a veto; and for what the engines refuse on the rows (a rule
    they cannot be read under, mixed score scales) and for two arms with planned rows in more than one
    experiment when none is named.
    """
    from dataclasses import replace

    from ..compare import check_rule, observe, paired, resolve_rule, score_rule
    from ..gate import GatePolicy, decide

    if not all(isinstance(arm, str) and arm for arm in (base, cand)):
        raise ValueError(f"base and cand: each the name of an arm, a non-empty string (got {base!r} and {cand!r})")
    if base == cand:
        raise ValueError(f"base and cand are both {base!r}: a comparison is of two arms")
    if experiment is not None:
        given = isinstance(experiment, str) and experiment
        if why := experiment_problem(experiment) if given else f"a name, not empty, or none (got {experiment!r})":
            raise ValueError(f"experiment: {why}")
    if isinstance(r_max, bool) or not isinstance(r_max, int) or r_max < 2:
        raise ValueError(f"r_max must be a whole number of pairs, 2 or more: the gate adopts from 2 on (got {r_max!r})")
    resolve_rule(rule)  # a rule that does not parse is refused here, before the first pair is bought
    sr = score_rule(rule)
    veto = (veto,) if isinstance(veto, str) else tuple(veto)
    for name in veto:
        if not isinstance(name, str) or not name or ":" in name:
            raise ValueError(f"veto {name!r}: the name of a score, with no colon; it is asked as the rule score:NAME")
    if margin is not None:
        if veto:
            raise ValueError("margin with a veto: a veto is on the gate's adopt, and under a margin the gate is not "
                             "asked; give one of them")
        if not (_number(margin) and margin > 0):
            raise ValueError(f"margin {margin!r}: the score loss the candidate may have, a number above 0")
        if sr is None:
            raise ValueError(f"margin goes with a score rule (score:NAME), and the rule is {rule}")
    policy = GatePolicy(rule=rule, r_max=r_max)
    planned = plan(tasks, r_max)
    mine = [(n, row) for n, row in enumerate(rows, 1) if arm_of(row) in (base, cand) and row.get("pair") in planned]
    if experiment is None:
        named = list(dict.fromkeys(row.get("experiment") for _, row in mine))
        if len(named) > 1:
            raise ValueError(f"arms {base!r} and {cand!r} have rows in {len(named)} experiments ("
                             + ", ".join("none" if name is None else repr(name) for name in named)
                             + "): name the comparison's experiment")
        experiment = named[0] if named else None
    mine = [(n, row) for n, row in mine if row.get("experiment") == experiment]
    report = check_log([row for _, row in mine], places=[n for n, _ in mine])
    problems = report["problems"] + [
        f"row {n}: on pair {row['pair']!r}, which is planned on task {planned[row['pair']]!r}, and its task is "
        f"{row['task_id']!r}; a planned pair is one task" for n, row in mine if row["task_id"] != planned[row["pair"]]]
    if problems:
        raise Refused(problems)
    if any(arm["scored"] for arm in report["arms"]) and not (sr and any(_declares(row, sr[0]) for _, row in mine)):
        check_rule(rule, [row for _, row in mine], [])  # scores, and none this rule reads: refused, as the gate does

    sides = {(row["pair"], arm_of(row)): row for _, row in mine}
    complete = [key for key in planned if (key, base) in sides and (key, cand) in sides]
    base_rows, cand_rows = [sides[key, base] for key in complete], [sides[key, cand] for key in complete]

    def seen(row: dict[str, Any], rule: Any) -> Any:
        """Compare's reading of a run, but for an outage, which compare reads as a rejection."""
        run = observe(row, rule)
        own = isinstance(row.get("outcome"), dict) and isinstance(row["outcome"].get("accepted"), bool)
        return replace(run, outcome=None) if run.failed and run.outcome is False and not own else run

    def compare(base_runs: list[Any], cand_runs: list[Any], **how: Any) -> Any:
        return paired([seen(row, how["rule"]) for row in base_runs], [seen(row, how["rule"]) for row in cand_runs],
                      **how)

    def scored(row: dict[str, Any]) -> bool:
        try:
            return seen(row, rule).outcome is not None  # the reading the engines are given
        except ValueError:  # a direction the rule does not have: the gate refuses it, for the whole input
            return True

    n_scored = sum(scored(sides[key, base]) and scored(sides[key, cand]) for key in complete)
    gate, gains, cost, more = None, None, None, 0
    if not (n_scored if margin is None else complete):
        action, more, why = "run", 1, f"no pair is scored on both sides under the rule {rule} yet"
    elif margin is None:
        decision = decide(base_rows, cand_rows, policy, compare=compare, observe=seen)
        gate, why = decision.to_json(), "; ".join(decision.reasons)
        action, more = ("run", decision.n_more) if decision.action == "replicate" else (decision.action, 0)
    else:
        from ..flows.check import REJECT_AT, THRESHOLD, cost_range, look_state
        from ..flows.check import decide as within_margin

        c = compare(base_rows, cand_rows, rule=rule, loss_margin=margin, max_pairs=r_max, lookahead=False)
        look = look_state(len(complete), r_max, len(complete) - n_scored, c.outcomes_only)
        action, stop = within_margin(c.p_better, c.p_cheaper, look, THRESHOLD, rule="one_look_early_reject")
        ranged = None if any(c.counts["no_cost"].values()) else cost_range(c)  # priced, and compare states no range
        unknown = f"every run has a dollar cost, but {ranged}, and" if ranged else "a run has no dollar cost, so"
        said = {"cap": f"the final look, and not both are at least {THRESHOLD:g}",
                "cost unknown": f"{unknown} the candidate cannot be shown cheaper: keep the base",
                None: f"the candidate is adopted only at the final look, all {r_max} pairs scored and priced",
                "decided": f"both are at least {THRESHOLD:g} at the final look" if action == "adopt" else
                f"one is at most {REJECT_AT:g}, a reject at any look"}[stop]
        some = f", {n_scored} of them scored" if n_scored < len(complete) else ""
        why = (f"P(the score loss is under {margin:g}) is {_p(c.p_better)} and P(cheaper) is {_p(c.p_cheaper)}, on "
               f"{len(complete)} of {r_max} pairs{some}; {said}")
        cost = {"loss": margin, "p_no_worse": c.p_better, "p_cheaper": c.p_cheaper, "threshold": THRESHOLD,
                "stop": stop}
        if action == "more":
            action = "run"  # with no pair scored yet, one pair at a time, as without a margin
            more = next((n for n in policy.look_points() if n > len(complete)), len(complete)) - len(complete)
            more = more if n_scored else 1
    if action == "adopt" and veto:
        gains = {name: _gain(decide(base_rows, cand_rows, GatePolicy(rule=f"score:{name}", r_max=r_max),
                                    compare=compare, observe=seen).to_json()) for name in veto}
        if any(map(_below, gains.values())):
            action, why = "hold", "the judges split: the gain is " + ", ".join(
                f"{_stated(gain)} on {name}" for name, gain in gains.items())
    missing = [key for key in planned if (key, base) not in sides or (key, cand) not in sides][:more] if more else []
    runs = [{"task_id": planned[key], "arm": arm, "pair": key}
            for key in missing for arm in (base, cand) if (key, arm) not in sides]
    if action == "run" and not runs:
        action, why = "hold", f"{why}; all {len(planned)} planned pairs are run"
    answer = {"schema": SCHEMA, "action": action, "runs": runs, "why": why,
              "pairs": {"planned": len(planned), "complete": len(complete), "scored": n_scored},
              "arms": report["arms"], "gate": gate, "veto": gains, "margin": cost}
    # strict JSON: a total past the largest float (two costs of 1e308 summed) is unknown, None, never Infinity
    return json.loads(json.dumps(answer), parse_constant=lambda name: None)


def _p(p: float | None) -> str:
    return "not known" if p is None else f"{p:.3f}"


# ================================================================ loopmath rows next
def read_tasks(path: str | Path) -> list[str]:
    """The task ids of a tasks file: JSON lines, each an id or an object with an `id`. Raises ValueError."""
    try:
        lines = Path(path).expanduser().read_text(encoding="utf-8").split("\n")  # as `read` splits a log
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
                     experiment=args.experiment, veto=args.veto or (), margin=args.margin)
    except Refused as exc:
        message = f"{path}: {_counted(len(exc.problems), 'problem')} in the comparison's rows"
        code = _error(args, "rows.next", message, 1, file=str(path), problems=exc.problems)
        print("\n".join(_listed(exc.problems, "problem")), file=sys.stderr)
        return code
    except ValueError as exc:
        said = re.sub(r"^\w+\b", lambda word: FLAGS.get(word[0], word[0]), str(exc))  # in the flags' words
        return _error(args, "rows.next", said, 1, file=str(path))
    return _out(args, "rows.next", {"ok": True, "file": str(path), **answer}, _lines(answer, args.base, args.cand))
