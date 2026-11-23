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


def arm_of(row: dict[str, Any]) -> str | None:
    """The arm a row ran: its `arm`, or None. A row that names a flow ran the flow's `arm`, else its own, else
    `base` (spec section 10)."""
    if names_flow(row):
        return _text(row["flow"].get("arm")) or _text(row.get("arm")) or "base"
    return _text(row.get("arm"))


def _score(row: dict[str, Any]) -> tuple[tuple[str, str], float] | None:
    """(what the row's own outcome measures, its value): `("verdict", "accepted")` with 1 or 0, or `("score",
    NAME)` with the score. None without one. A verdict and a score named `accepted` are two measures."""
    out = row.get("outcome")
    if not isinstance(out, dict):
        return None
    if isinstance(out.get("accepted"), bool):
        return ("verdict", "accepted"), float(out["accepted"])
    if _number(out.get("score")):
        return ("score", _text(out.get("name")) or "judge"), float(out["score"])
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


def _mean(values: list[float]) -> float:
    """The mean. When the sum is past what a float holds it is taken in parts: 1e308 twice has the mean 1e308."""
    try:
        return math.fsum(values) / len(values)
    except OverflowError:
        return math.fsum(x / len(values) for x in values)


def _spread(groups: Iterable[list[float]]) -> float | None:
    """The standard deviation within the groups of two or more values, pooled. None when there is no such group,
    and when the result is past what a float holds. The values are scaled by a power of two first, which is
    exact, so that no square overflows or vanishes: scores near 1e200 and near 1e-200 both have a spread."""
    repeated = [values for values in groups if len(values) >= 2]
    if not repeated:
        return None
    exponent = math.frexp(max(abs(x) for values in repeated for x in values))[1]
    squares: list[float] = []
    for values in repeated:
        scaled = [math.ldexp(x, -exponent) for x in values]
        mean = math.fsum(scaled) / len(scaled)
        squares += [(x - mean) ** 2 for x in scaled]
    try:
        return math.ldexp(math.sqrt(math.fsum(squares) / (len(squares) - len(repeated))), exponent)
    except OverflowError:
        return None


def _arm(experiment: str | None, arm: str | None, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """One arm's summary. `harness` is its identity when its rows give one and the same, else null. `spread` is
    of one measure: when the arm's rows hold a verdict and a score, or scores of two names, they do not pool
    and it is null."""
    failed = [row for row in rows if row.get("status") == "failed"]
    usd = [u for u in map(_usd, rows) if u is not None]
    measured: dict[tuple[str, str], dict[Any, list[float]]] = {}
    for row in rows:
        score = _score(row)
        if score is not None:
            measured.setdefault(score[0], {}).setdefault(row.get("task_id"), []).append(score[1])
    repeated = {task for by_task in measured.values() for task, values in by_task.items() if len(values) >= 2}
    identities = {harness_identity(row) for row in rows}
    return {"experiment": experiment, "arm": arm, "runs": len(rows), "failed": len(failed),
            "scored": sum(map(_scored, rows)), "failed_unscored": sum(not _scored(row) for row in failed),
            "priced": len(usd), "mean_usd": _mean(usd) if usd else None,
            "harness": identities.pop() if len(identities) == 1 else None,
            "spread": _spread(next(iter(measured.values())).values()) if len(measured) == 1 else None,
            "repeated_tasks": len(repeated)}


def check_log(rows: Iterable[dict[str, Any]], places: Iterable[int] | None = None) -> dict[str, Any]:
    """`{"rows": N, "problems": [...], "arms": [...]}` for the rows of one log, each a checked row as `read` and
    `row` give them.

    A problem is a sentence that names its rows by their place in `rows`, from 1 (by `places`, one per row, when
    `rows` is a selection from a longer log):

    - two rows with one row id (`row_id`): a run is written once;
    - an arm of one experiment with two harness identities, or with one on only some of its rows;
    - two rows of one arm on one pair of one experiment;
    - one pair key on two tasks.

    A row's arm is `arm_of` it: a row that names a flow has its flow's arm, `base` when it states none.

    `arms` has one summary per experiment and arm, in the order they first appear; rows without an arm are the
    arm null. Each gives `runs`, `failed`, `scored`, `failed_unscored` (failed runs with no score, as an outage
    leaves them), `priced` (runs whose dollars are a complete total), `mean_usd` over those, `harness`,
    `repeated_tasks` (the tasks scored twice or more on one measure) and `spread`: the score's standard
    deviation within those tasks, pooled. A verdict counts as the score 1 or 0. `spread` is null when no task
    was scored twice, when the arm's scores are not all one measure (a verdict and a score, or scores of two
    names, do not pool), and when it is past what a float holds.
    """
    rows = list(rows)
    ids: dict[str, list[int]] = {}
    arms: dict[tuple[str | None, str | None], list[dict[str, Any]]] = {}
    harnesses: dict[tuple[str | None, str], dict[str | None, list[int]]] = {}
    sides: dict[tuple[str | None, str, str], list[int]] = {}
    tasks: dict[tuple[str | None, str], dict[Any, list[int]]] = {}
    for n, row in zip(range(1, len(rows) + 1) if places is None else places, rows, strict=True):
        experiment, arm, pair = _text(row.get("experiment")), arm_of(row), _text(row.get("pair"))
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
