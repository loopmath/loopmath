"""The planted truths of the error study, and what each truth says is right.

A cell is one goal, one family of truths, a number of candidates and a form of score. A family gives, for a seed, the
truth the made up customer runs (`contracts.builders.Truth`) and the plan of its experiment. `facts` says, from the
truth alone, which candidates meet the goal against the base, and what each is worth under the goal, so that a verdict
can be called right or wrong and its regret counted.

The base is `c0`. The other candidates are `c1` and on. Every candidate costs 1 dollar a run on average unless the
family says otherwise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from statistics import NormalDist
from typing import Any, Mapping

import numpy as np

from ..contracts import builders, goals
from ..contracts.builders import Arm, Plan, Truth
from ..contracts.experiment import Goal

TASKS = 24
TASK_SD = 0.15
BASE_QUALITY = 0.5
MARGIN = 0.1
ACCEPT_AT = 0.5
CHEAPER = 0.7  # what a cheaper candidate costs, as a share of the base's dollars
CAP = 0.8  # the cost cap of the capped quality goal (family `over_cap`), in dollars a run
BOUNDARY = 1e-9  # how far inside the margin the truths read it

GOALS: dict[str, dict[str, Any]] = {
    "best_under_cost": {"kind": "best_under_cost"},
    "cheapest_within_margin": {"kind": "cheapest_within_margin", "margin": MARGIN},
    "cost_per_accepted": {"kind": "cost_per_accepted", "accept_at": ACCEPT_AT},
}

# The families. A null family is one where no candidate meets the goal; the lines are tuned on those.
FAMILIES: dict[str, str] = {
    "equal": "every candidate is the base again: the same quality and the same dollars",
    "at_margin": "every other candidate is cheaper (0.7 of the dollars) and exactly the margin worse, so it does not "
                 "meet the goal",
    "parts": "the candidates are a grid of two parts and no part changes anything",
    "no_dollars": "every candidate is the base again, and one of them never states its dollars",
    "one_best": "one candidate is better by the gain (with cheapest_within_margin: as good and cheaper), the rest are "
                "the base again",
    "just_under": "one candidate is better by the gain and every other one is better by 0.7 of it",
    "drawn": "each candidate's gain is drawn from a normal with mean 0 and sd 0.05 (with cheapest_within_margin, its "
             "dollars too), so some meet the goal and some do not",
    "over_cap": "the goal of quality with a cost cap of 0.8 dollars a run: the base costs 0.7 dollars, every other "
                "candidate is better by the gain and costs 1 dollar, over the cap, so none meets the goal",
}
NULLS = ("equal", "at_margin", "parts", "no_dollars", "over_cap")


@dataclass(frozen=True)
class Cell:
    """One row of the study: a goal, a family, how many candidates (the base counted), the form of a score (`line`
    for a score from a judge, `accepted` for pass or fail), the gain where the family has one, and the experiment's
    budget in blocks (None: the experiment states none, and ends at its default size)."""

    goal: str
    family: str
    n: int
    form: str = "line"
    gain: float = 0.1
    blocks: int | None = None
    engine: str = "real"  # which engine the study gives the application: "real", or "exact" for the fake normal one

    @property
    def name(self) -> str:
        """A name for files and tables."""
        size = "" if self.blocks is None else f"-b{self.blocks}"
        gain = f"-g{self.gain:g}" if self.family in ("one_best", "just_under") else ""
        return f"{self.goal}-{self.family}-n{self.n}-{self.form}{gain}{size}-{self.engine}"

    @property
    def null(self) -> bool:
        """Whether no candidate meets the goal in this family."""
        return self.family in NULLS

    def to_dict(self) -> dict[str, Any]:
        """The cell as data."""
        return {"goal": self.goal, "family": self.family, "n": self.n, "form": self.form, "gain": self.gain,
                "blocks": self.blocks, "engine": self.engine}

    @classmethod
    def of(cls, data: Mapping[str, Any]) -> "Cell":
        """A cell from its data."""
        return cls(**{k: data[k] for k in ("goal", "family", "n", "form", "gain", "blocks", "engine") if k in data})


@dataclass(frozen=True)
class Facts:
    """What the truth says. `quality` is each candidate's true mean quality over the search tasks, on 0 to 1; with pass
    or fail it is the true share of runs that pass. `usd` is its true mean dollars a run, None when they are never
    stated. `meets` lists the candidates that meet the goal against the base. `value` is what each is worth under the
    goal, higher is better, in the goal's own units: quality points, or dollars saved a run, or dollars saved for each
    accepted result."""

    quality: dict[str, float]
    usd: dict[str, float | None]
    meets: tuple[str, ...]
    value: dict[str, float]
    base: str = "c0"
    decidable: bool = True  # False: the goal reads cost and some candidate never states its dollars
    best: str | None = field(default=None)

    def to_dict(self) -> dict[str, Any]:
        return {"quality": self.quality, "usd": self.usd, "meets": list(self.meets), "value": self.value,
                "base": self.base, "decidable": self.decidable, "best": self.best}


def names(n: int) -> list[str]:
    """The candidates of a cell, the base first."""
    return [f"c{i}" for i in range(n)]


def grid(n: int) -> list[dict[str, str]]:
    """Parts for `n` candidates as a grid of two parts, as square as `n` allows, the base at the corner."""
    rows = max(1, int(math.isqrt(n)))
    while n % rows:
        rows -= 1
    cols = n // rows
    return [{"model": f"m{i // cols}", "prompt": f"p{i % cols}"} for i in range(n)]


def truth_of(cell: Cell, seed: int) -> Truth:
    """The truth a seed plants in a cell."""
    shifts = builders.task_shifts([f"t{i:02d}" for i in range(TASKS)], TASK_SD, seed)
    every = names(cell.n)
    parts = grid(cell.n) if cell.family == "parts" else [{"prompt": f"v{i}"} for i in range(cell.n)]
    arms = {name: Arm(BASE_QUALITY, 1.0, parts[i], base=i == 0) for i, name in enumerate(every)}
    last = every[-1]
    family, gain = cell.family, cell.gain
    if family == "at_margin":
        arms = {n: a if a.base else replace(a, quality=BASE_QUALITY - MARGIN, usd=CHEAPER) for n, a in arms.items()}
    elif family == "no_dollars":
        arms[last] = replace(arms[last], usd=None)
    elif family == "over_cap":
        arms = {n: replace(a, usd=CHEAPER) if a.base else replace(a, quality=BASE_QUALITY + gain)
                for n, a in arms.items()}
    elif family == "one_best":
        arms[last] = replace(arms[last], usd=CHEAPER) if cell.goal == "cheapest_within_margin" else \
            replace(arms[last], quality=BASE_QUALITY + gain)
    elif family == "just_under":
        for name in every[1:]:
            step = gain if name == last else 0.7 * gain
            arms[name] = replace(arms[name], usd=1.0 - (1 - CHEAPER) * step / gain) \
                if cell.goal == "cheapest_within_margin" else replace(arms[name], quality=BASE_QUALITY + step)
    elif family == "drawn":
        rng = builders.generator(seed, "drawn", cell.goal, cell.n)
        for name in every[1:]:
            shift = float(rng.normal(0.0, 0.05))
            if cell.goal == "cheapest_within_margin":
                arms[name] = replace(arms[name], quality=BASE_QUALITY - MARGIN / 2 + shift,
                                     usd=float(np.exp(rng.normal(math.log(0.85), 0.2))))
            else:
                arms[name] = replace(arms[name], quality=BASE_QUALITY + shift)
    return Truth(arms, shifts)


def plan_of(cell: Cell, seed: int, sure: float | None = None) -> Plan:
    """The plan of a cell's experiment. The seed of the experiment is the seed of the path, so the policy's own draws
    change from path to path. `sure`: the experiment states its own line."""
    budget = None if cell.blocks is None else {"runs": cell.blocks * cell.n}
    more: dict[str, Any] = {"seed": seed} if sure is None else {"seed": seed, "sure": sure}
    return Plan(goal=goal_spec(cell), form=cell.form, budget=budget, more=more)


def goal_spec(cell: Cell) -> dict[str, Any]:
    """The goal of a cell's experiment, as its define line states it."""
    held = dict(GOALS[cell.goal])
    if cell.family == "over_cap":
        held["cost_cap_usd"] = CAP
    return held


def pass_share(truth: Truth, name: str, judge_noise: float) -> float:
    """The true share of a candidate's runs that pass: a run passes when its reading is at least `ACCEPT_AT`."""
    arm, sd = truth.arms[name], math.sqrt(truth.run_sd ** 2 + judge_noise ** 2)
    cut = NormalDist()
    return math.fsum(1 - cut.cdf((ACCEPT_AT - arm.quality - arm.tasks.get(t, 0.0) - shift) / sd)
                     for t, shift in truth.tasks.items()) / len(truth.tasks)


def goal_of(cell: Cell, base: str) -> Goal:
    """The contract's goal that judges the truths of a cell. Equal numbers are equal to 12 places, so that the noise of
    floating point sums is not read as a difference. A candidate exactly the margin worse is read as worse, as the
    capability tests read it (the contract's `meets` takes the margin itself as within), so the margin is read 1e-9
    inside."""
    held = goal_spec(cell)
    if "margin" in held:
        held["margin"] -= BOUNDARY
    return Goal(score="quality", base=base, **held)


def facts(cell: Cell, truth: Truth) -> Facts:
    """What the truth says is right in a cell."""
    every, base = list(truth.arms), names(cell.n)[0]
    noise = math.sqrt(math.fsum(r.noise ** 2 for r in truth.judges.values()) / len(truth.judges))
    accepted = cell.form == "accepted" or cell.goal == "cost_per_accepted"
    quality = {n: pass_share(truth, n, noise) if accepted else builders.mean_quality(truth, n) for n in every}
    usd = {n: truth.arms[n].usd for n in every}
    judged = goal_of(cell, base)
    reads_cost = judged.reads_cost  # the contract's flag: a goal with cost in it, a capped quality goal included

    def worth(name: str) -> float:
        q, c = quality[name], usd[name]
        if cell.goal == "best_under_cost":
            return q
        if c is None:
            return -math.inf
        return -c if cell.goal == "cheapest_within_margin" else (-c / q if q > 0 else -math.inf)

    def meets(name: str) -> bool:  # `goals.meets` on the true numbers
        q, c, qb, cb = quality[name], usd[name], quality[base], usd[base]
        if reads_cost and (c is None or cb is None):
            return False
        ask = [round(float(v), 12) if v is not None else math.nan for v in (q, c, qb, cb)]
        return bool(goals.meets(judged, *ask))

    value = {n: worth(n) for n in every}
    good = tuple(n for n in every if n != base and meets(n))
    best = max(good, key=lambda n: (value[n], n)) if good else None
    decidable = not reads_cost or all(c is not None for c in usd.values())
    return Facts(quality, usd, good, value, base, decidable, best)
