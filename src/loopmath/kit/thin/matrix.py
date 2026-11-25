"""The scenarios of the thin tier, made from axes (plans/02-thin-path.md section 6.3).

A scenario is one value on each axis and a seed. The quick tier is the base scenario and every single change from
it. The full tier holds every pair of values at least once, each on several seeds.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from itertools import combinations
from typing import Iterator

AXES: dict[str, tuple[str, ...]] = {
    "truth": ("gain_0.30", "gain_0.10", "no_gain", "loss_0.10"),
    "goal": ("quality", "cost_cap", "margin", "per_accepted"),
    "candidates": ("2", "4", "2_no_base", "4_no_base"),
    "dollars": ("paid", "tokens", "missing_fifth", "missing_all"),
    "scores": ("one_judge", "pass_fail", "two_judges", "one_late", "all_late", "stated_sd", "correction"),
    "machines": ("one", "two"),
    "fault": ("none", "kill_restart", "same_line_twice", "same_id_other_content", "unasked_run",
              "unlisted_candidate", "invented_run_id", "failed_run", "torn_last_line", "broken_middle_line",
              "score_no_scale", "score_unknown_run", "score_wrong_scale", "adapter_twice", "new_price_table",
              "retry_of_good_run", "acts_against", "same_id_two_files"),
}


@dataclass(frozen=True)
class Scenario:
    """One value on each axis, and the seed of its world. The first value of each axis is the base."""

    truth: str = AXES["truth"][0]
    goal: str = AXES["goal"][0]
    candidates: str = AXES["candidates"][0]
    dollars: str = AXES["dollars"][0]
    scores: str = AXES["scores"][0]
    machines: str = AXES["machines"][0]
    fault: str = AXES["fault"][0]
    seed: int = 1

    def __post_init__(self) -> None:
        for axis, values in AXES.items():
            if getattr(self, axis) not in values:
                raise ValueError(f"{axis}: {getattr(self, axis)!r} is not one of {', '.join(values)}")

    @property
    def name(self) -> str:
        """What differs from the base, and the seed: `base.s1`, `goal=margin+fault=failed_run.s2`."""
        changed = [f"{f.name}={getattr(self, f.name)}" for f in fields(self)
                   if f.name != "seed" and getattr(self, f.name) != f.default]
        return ("+".join(changed) or "base") + f".s{self.seed}"


def quick(seed: int = 1) -> list[Scenario]:
    """The base scenario and every single change from it."""
    base = Scenario(seed=seed)
    return [base] + [replace(base, **{axis: value}) for axis, values in AXES.items() for value in values[1:]]


def full(seeds: tuple[int, ...] = (1, 2, 3)) -> list[Scenario]:
    """Every pair of values at least once, each scenario on every seed."""
    return [Scenario(**row, seed=seed) for row in pairwise(AXES) for seed in seeds]


def pairwise(axes: dict[str, tuple[str, ...]]) -> list[dict[str, str]]:
    """Rows that together hold every pair of values of two axes. Greedy, and the same on every machine: a row
    starts from the first pair not yet held, and each other axis takes the value that adds the most new pairs."""
    names = list(axes)
    place = {(axis, value): (names.index(axis), axes[axis].index(value)) for axis in names for value in axes[axis]}
    todo = {frozenset((x, y)) for a, b in combinations(names, 2)
            for x in ((a, v) for v in axes[a]) for y in ((b, v) for v in axes[b])}
    rows: list[dict[str, str]] = []
    while todo:
        start = min(todo, key=lambda pair: sorted(place[item] for item in pair))
        row = dict(start)
        for axis in names:
            if axis not in row:
                row[axis] = max(axes[axis], key=lambda v: (_gain(todo, row, axis, v), -axes[axis].index(v)))
        todo -= set(_pairs(row))
        rows.append({axis: row[axis] for axis in names})
    return rows


def _pairs(row: dict[str, str]) -> Iterator[frozenset]:
    return (frozenset(pair) for pair in combinations(row.items(), 2))


def _gain(todo: set, row: dict[str, str], axis: str, value: str) -> int:
    return sum(frozenset(((axis, value), item)) in todo for item in row.items())
