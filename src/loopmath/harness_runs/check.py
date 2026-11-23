"""What the rows of one run log must agree on, and what the log holds (`loopmath rows check`).

`check_row` sees one row. Four rules need the others: a run is one row, an arm keeps one harness, a pair
holds one run of each arm, and a pair is one task. `check_log` checks them and counts each arm's runs.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

from .rows import _number, names_flow, row_id

SHOWN = 5  # the most rows one problem lists before "and N more"


def _places(places: list[int]) -> str:
    """`row 3`, `rows 3 and 7`, `rows 1, 2, 3, 4, 5 and 9 more`: rows by their place in the log, from 1."""
    if len(places) == 1:
        return f"row {places[0]}"
    if len(places) > SHOWN:
        return f"rows {', '.join(map(str, places[:SHOWN]))} and {len(places) - SHOWN} more"
    return f"rows {', '.join(map(str, places[:-1]))} and {places[-1]}"


def _each(groups: dict[Any, list[int]]) -> str:
    """`'a' (rows 1 and 2), 'b' (row 3)`: each value with the rows that give it."""
    return ", ".join(f"{value!r} ({_places(places)})" for value, places in groups.items())


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _of(experiment: str | None) -> str:
    return f" of experiment {experiment!r}" if experiment else ""


def harness_identity(row: dict[str, Any]) -> str | None:
    """What tells a row's harness from another: its record's `digest`, else the string it gives, else None."""
    harness = row.get("harness")
    return _text(harness.get("digest")) if isinstance(harness, dict) else _text(harness)


def _score(row: dict[str, Any]) -> tuple[str, float] | None:
    """(the name, the value) of the row's own score, a verdict being `accepted` 1 or 0; None without one."""
    out = row.get("outcome")
    if not isinstance(out, dict):
        return None
    if isinstance(out.get("accepted"), bool):
        return "accepted", float(out["accepted"])
    if _number(out.get("score")):
        return _text(out.get("name")) or "judge", float(out["score"])
    return None


def _scored(row: dict[str, Any]) -> bool:
    """Whether the row holds a score: its own, or, on a row naming a flow, one of its judges'."""
    if _score(row) is not None:
        return True
    out = row.get("outcome")
    judges = out.get("judges") if names_flow(row) and isinstance(out, dict) else None
    return isinstance(judges, list) and any(isinstance(j, dict) and j.get("score") is not None for j in judges)


def _usd(row: dict[str, Any]) -> float | None:
    """The row's dollars when they are a complete total, else None: an unknown cost is never 0."""
    cost = row.get("cost")
    if not isinstance(cost, dict) or cost.get("complete") is False or not _number(cost.get("usd")):
        return None
    return float(cost["usd"])


def _spread(by_task: dict[Any, list[float]]) -> tuple[float | None, int]:
    """(the score's standard deviation within tasks, pooled over the tasks scored twice or more; those tasks)."""
    repeated = [values for values in by_task.values() if len(values) >= 2]
    if not repeated:
        return None, 0
    squares = math.fsum((x - math.fsum(values) / len(values)) ** 2 for values in repeated for x in values)
    return math.sqrt(squares / (sum(map(len, repeated)) - len(repeated))), len(repeated)


def _arm(experiment: str | None, arm: str | None, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """One arm's summary. `harness` is its identity when its rows give one and the same, else null."""
    failed = [row for row in rows if row.get("status") == "failed"]
    usd = [u for u in map(_usd, rows) if u is not None]
    by_task: dict[Any, list[float]] = {}
    for row in rows:
        score = _score(row)
        if score is not None:  # one task's scores of one name: a verdict and a score never mix
            by_task.setdefault((row.get("task_id"), score[0]), []).append(score[1])
    spread, repeated = _spread(by_task)
    identities = {harness_identity(row) for row in rows}
    return {"experiment": experiment, "arm": arm, "runs": len(rows), "failed": len(failed),
            "scored": sum(map(_scored, rows)), "failed_unscored": sum(not _scored(row) for row in failed),
            "priced": len(usd), "mean_usd": math.fsum(usd) / len(usd) if usd else None,
            "harness": identities.pop() if len(identities) == 1 else None,
            "spread": spread, "repeated_tasks": repeated}


def check_log(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """`{"rows": N, "problems": [...], "arms": [...]}` for the rows of one log, each a checked row as `read` and
    `row` give them.

    A problem is a sentence that names its rows by their place in `rows`, from 1:

    - two rows with one row id (`row_id`): a run is written once;
    - an arm of one experiment with two harness identities, or with one on only some of its rows;
    - two rows of one arm on one pair of one experiment;
    - one pair key on two tasks.

    `arms` has one summary per experiment and arm, in the order they first appear; rows without an arm are the
    arm null. Each gives `runs`, `failed`, `scored`, `failed_unscored` (failed runs with no score, as an outage
    leaves them), `priced` (runs whose dollars are a complete total), `mean_usd` over those, `harness` and
    `spread`: the score's standard deviation within tasks, pooled over the `repeated_tasks` scored twice or more,
    null when there is none. A verdict counts as the score 1 or 0.
    """
    rows = list(rows)
    ids: dict[str, list[int]] = {}
    arms: dict[tuple[str | None, str | None], list[dict[str, Any]]] = {}
    harnesses: dict[tuple[str | None, str], dict[str | None, list[int]]] = {}
    sides: dict[tuple[str | None, str, str], list[int]] = {}
    tasks: dict[tuple[str | None, str], dict[Any, list[int]]] = {}
    for n, row in enumerate(rows, 1):
        experiment, arm, pair = _text(row.get("experiment")), _text(row.get("arm")), _text(row.get("pair"))
        ids.setdefault(row_id(row), []).append(n)
        arms.setdefault((experiment, arm), []).append(row)
        if arm:
            harnesses.setdefault((experiment, arm), {}).setdefault(harness_identity(row), []).append(n)
        if pair:
            tasks.setdefault((experiment, pair), {}).setdefault(row.get("task_id"), []).append(n)
            if arm:
                sides.setdefault((experiment, pair, arm), []).append(n)

    problems = [f"{_places(places)}: the same row id, {rid!r}; a run is written once, as one row"
                for rid, places in ids.items() if len(places) > 1]
    for (experiment, arm), given in harnesses.items():
        stated = {identity: places for identity, places in given.items() if identity is not None}
        if len(stated) > 1:
            problems.append(f"arm {arm!r}{_of(experiment)}: {len(stated)} harness identities, {_each(stated)}; "
                            "an arm is one config and keeps one harness")
        elif stated and None in given:
            problems.append(f"arm {arm!r}{_of(experiment)}: harness {_each(stated)} and none on "
                            f"{_places(given[None])}; an arm states its harness on every row or on none")
    problems += [f"{_places(places)}: arm {arm!r} {len(places)} times on pair {pair!r}{_of(experiment)}; "
                 "a pair holds one run of each arm"
                 for (experiment, pair, arm), places in sides.items() if len(places) > 1]
    problems += [f"pair {pair!r}{_of(experiment)}: on {len(on)} tasks, {_each(on)}; a pair is one task"
                 for (experiment, pair), on in tasks.items() if len(on) > 1]
    return {"rows": len(rows), "problems": problems,
            "arms": [_arm(experiment, arm, group) for (experiment, arm), group in arms.items()]}
