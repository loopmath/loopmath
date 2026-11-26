"""From a scenario to what the made up customer needs: a planted truth, a plan, the experiment's input file, and
what must hold at the end (plans/02-thin-path.md section 6.3, plans/03-widen.md section 6.4).

The truth and the plan are those of `loopmath.contracts.builders`, so the kit draws a run as every other test's
builder does. Every number of the kit's scenarios is here and nowhere else.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from loopmath.contracts import error_rates, prices
from loopmath.contracts.builders import Arm, Plan, Reader, Truth, experiment_input, task_shifts

from .matrix import Scenario

TASKS = tuple(f"t{i}" for i in range(1, 9))
BLOCKS = 60  # the planned size of a kit experiment, in blocks
BASE_QUALITY = 0.50
SHIFT = {"gain_0.30": 0.30, "gain_0.10": 0.10, "no_gain": 0.0, "loss_0.10": -0.10}
OTHERS_BELOW = 0.15  # candidates that are neither the base nor the planted one sit this far under the base
RUN_SD, TASK_SD, COST_SD = 0.15, 0.10, 0.2
CAP_USD = 0.16
TRAP = (0.35, 0.30)  # under a cost cap, one more candidate is this much better than the base, at this many dollars
CRASH_SHARE = 0.10  # under the fault `failed_run`
NO_USD_SHARE = 0.2  # under `missing_fifth`
LATE_SHARE = 0.25  # under `one_late`
STATED_SD = 0.12  # not the sd a scorer falls back to (`fakes.SCORER_SD`), so a line that lost its sd shows
MARGIN = 0.05  # on 0 to 1; the input states it on the scale of the scores
SPAN = (1.0, 5.0)  # under a margin the judges score from 1 to 5; pass or fail has no scale of its own
ACCEPT_AT = 0.5
PRICED_MODEL = "claude-sonnet-5"  # the model a run names when it states tokens and no dollars
COST_GOALS = ("cost_cap", "margin", "per_accepted")
CLEAR = 0.30  # a truth this far on the right side of the goal must be found
ADOPT_AT_LEAST = 0.90  # how often a clear gain must be found: the kit's own limit
# How often a candidate may be adopted where none truly meets the goal: the rate that the table of lines aims at
# (`contracts.error_rates`, from the study of `loopmath.errors`). The study calls it a target, not a bound.
ADOPT_AT_MOST = error_rates.ALPHA
COUNT = {"2": 2, "4": 4, "2_no_base": 2, "4_no_base": 4, "30": 30}  # every other value of `candidates` has four
BULK = 30  # with 30 candidates the runner hands in this many results at a time; else one
HELD_BACK = TASKS[-2:]  # under `held_back`
# The parts of four candidates, in the order of their names. Every truth is a sum over parts: `v2` is the planted
# change, and `r2` or `t2` puts a candidate under the base. Under `overlapping_parts` the prompt and the retrieval
# always change together.
PARTS: dict[str, tuple[dict[str, str], ...]] = {
    "shared_parts": ({"prompt": "v1", "retrieval": "r1"}, {"prompt": "v2", "retrieval": "r1"},
                     {"prompt": "v1", "retrieval": "r2"}, {"prompt": "v3", "retrieval": "r2"}),
    "identical_parts": ({"prompt": "v1", "retrieval": "r1"}, {"prompt": "v2", "retrieval": "r1"},
                        {"prompt": "v1", "retrieval": "r2"}, {"prompt": "v1", "retrieval": "r2"}),
    "overlapping_parts": ({"prompt": "v1", "retrieval": "r1", "tools": "t1"},
                          {"prompt": "v2", "retrieval": "r2", "tools": "t1"},
                          {"prompt": "v1", "retrieval": "r1", "tools": "t2"},
                          {"prompt": "v3", "retrieval": "r3", "tools": "t2"}),
}
REPEATS = 3  # under `repeats`, how often the judge reads each run
PERSON = {"share": 0.25, "noise": 0.03, "minutes": 2.0}  # under `person`, the person who reads a part of the runs
# Under `weighted_criteria`: each criterion's shift from the total, and its weight. The weighted mean of the shifts
# is 0, so the quality of a candidate is what it is with no criteria; with equal weights it would be 0.02 lower.
CRITERIA, WEIGHTS = {"correct": 0.04, "clear": -0.08}, {"correct": 2.0, "clear": 1.0}
RUBRICS = ("r@1", "r@2")  # under `rubric_change`, the version the judge reads with before and after the change
PRIOR_SD = 0.02  # under `stated_prior`: the customer states the true gain of the planted candidate, this sure
EARLIER = 12  # under `earlier_scores`: how many scores of each candidate the customer has from before the experiment
OLD_RUNS, OLD_USD = 6, 0.10  # under `old_data`: the finished runs in a root folder of loopmath 0.4, and what each cost
PRICE_MOVE = 1.5  # under `model_priced`, from the middle on every rate of the price table is this many times as high


@dataclass(frozen=True)
class Frame:
    """What one scenario plants. `winner` is the candidate the truth favours, `base` is None when the experiment
    has none, and `trap` is a candidate that would win on quality and breaks the cost cap. `late` is a candidate
    that the input file leaves out and that joins in the middle. `twins` have identical parts."""

    scenario: Scenario
    truth: Truth
    plan: Plan
    experiment: dict[str, Any]  # the input file, as the customer writes it
    base: str | None
    winner: str
    expects: dict[str, Any]
    trap: str | None = None
    late: str | None = None
    twins: tuple[str, ...] = ()

    @property
    def names(self) -> list[str]:
        """The candidates the experiment lists, with one that joins late."""
        return list(self.truth.arms)

    @property
    def bulk(self) -> int:
        """How many results the runner hands in with one command."""
        return BULK if len(self.truth.arms) >= BULK else 1

    @property
    def traps(self) -> tuple[str, ...]:
        """The trap, and with it a candidate that has the very same parts."""
        return () if self.trap is None else self.twins if self.trap in self.twins else (self.trap,)


def tokens_for(usd: float) -> dict[str, int]:
    """Token counts that the packaged price table prices at `usd`: ten input tokens for each output token."""
    rate = prices.load().rates[PRICED_MODEL]
    out = usd * 1e6 / (10 * rate["input"] + rate["output"])
    return {"input": round(10 * out), "output": round(out)}


def frame(s: Scenario) -> Frame:
    count, has_base = COUNT.get(s.candidates, 4), not s.candidates.endswith("no_base")
    first, free = "old" if has_base else "one", s.dollars == "free"
    names = [first, "new"] + [f"alt{i}" for i in range(1, count - 1)]
    quality = {first: BASE_QUALITY, "new": BASE_QUALITY + SHIFT[s.truth]}
    quality.update({name: BASE_QUALITY - OTHERS_BELOW for name in names[2:]})
    # Quality alone decides the truth under every goal. Under a cap both are under it. Under a margin the
    # planted candidate is the cheaper one, so it is the answer whenever its quality is within the margin.
    usd = {name: 0.0 if free else 0.15 for name in names}
    if s.goal == "cost_cap" and not free:
        usd.update({first: 0.14, "new": 0.12})
    elif s.goal == "margin" and not free:
        usd.update({first: 0.20, "new": 0.12})
    trap = names[2] if s.goal == "cost_cap" and count > 2 and not free else None  # a free run breaks no cap
    if trap:
        quality[trap], usd[trap] = BASE_QUALITY + TRAP[0], TRAP[1]
    parts = {name: dict(held) for name, held in zip(names, PARTS.get(s.candidates, ()))}
    twins = tuple(names[2:4]) if s.candidates == "identical_parts" else ()
    if twins:  # one set of parts has one truth
        quality[twins[1]], usd[twins[1]] = quality[twins[0]], usd[twins[0]]
    if s.dollars == "model_priced":  # a candidate with no part but its model would be the same thing as every other
        parts = {name: {**(parts.get(name) or {"prompt": name}), "model": PRICED_MODEL} for name in names}

    def arm(name: str) -> Arm:
        held, base = parts.get(name, {}), name == first and has_base
        if s.dollars in ("tokens", "model_priced"):
            return Arm(quality[name], usd[name], held, base, tokens=tokens_for(usd[name]), model=PRICED_MODEL)
        return Arm(quality[name], None if s.dollars == "missing_all" else usd[name], held, base)

    reader = Reader(noise=0.05, sd=STATED_SD if s.scores == "stated_sd" else None,
                    calls=REPEATS if s.scores == "repeats" else 1)
    if s.scores == "pass_fail":  # a team that writes pass or fail on the row declares no judge
        judges = {"outcome": reader}
    elif s.scores == "two_judges":
        judges = {"j1": reader, "j2": Reader(bias=0.05, noise=0.10)}
    elif s.scores == "person":
        judges = {"j1": reader, "p1": Reader(by="person", **PERSON)}
    else:
        judges = {"j1": reader}
    weighted = s.scores == "weighted_criteria"
    truth = Truth(
        arms={name: arm(name) for name in names}, tasks=task_shifts(TASKS, TASK_SD, s.seed), judges=judges,
        run_sd=RUN_SD, cost_sd=COST_SD, no_usd=NO_USD_SHARE if s.dollars == "missing_fifth" else 0.0,
        failed=CRASH_SHARE if s.fault == "failed_run" else 0.0,
        late={"one_late": LATE_SHARE, "all_late": 1.0}.get(s.scores, 0.0), criteria=CRITERIA if weighted else {})
    span = SPAN if s.goal == "margin" and s.scores != "pass_fail" else None
    lo, hi = span or (0.0, 1.0)
    goal = {
        "quality": {"kind": "best_under_cost"},
        "cost_cap": {"kind": "best_under_cost", "cost_cap_usd": CAP_USD},
        "margin": {"kind": "cheapest_within_margin", "margin": round(MARGIN * (hi - lo), 4)},
        "per_accepted": {"kind": "cost_per_accepted", "accept_at": ACCEPT_AT},
    }[s.goal]
    plan = Plan(
        id="kit-" + s.name.replace("=", "-").replace("+", "-").replace(".", "-"), goal=goal, range=span,
        held_back=HELD_BACK if s.tasks == "held_back" else (),
        blocks=BLOCKS, form="accepted" if s.scores == "pass_fail" else "line",
        budget={"runs": BLOCKS * len(names)},
        more={"seed": s.seed, **({"criteria": dict(WEIGHTS)} if weighted else {})})
    given, late = experiment_input(truth, plan), names[-1] if s.candidates == "joins_late" else None
    given["candidates"] = [held for held in given["candidates"] if held["name"] != late]
    return Frame(s, truth, plan, given, first if has_base else None, "new", _expects(s, has_base), trap, late, twins)


def _expects(s: Scenario, has_base: bool) -> dict[str, Any]:
    """What must hold at the end, over seeds. `verdict` is the word for the planted candidate. A goal with cost
    in it and no dollars at all cannot be decided: then no verdict of that kind may come, and cost must be named
    as not checked. A price table that moves under a cost cap moves the truth itself, so no rate is asked. Where
    every run is free, a goal that looks for the cheaper candidate has no single answer, and no rate is asked."""
    decided = "adopt" if has_base else "best"
    if s.goal in COST_GOALS and s.dollars == "missing_all":
        return {"decidable": False, "verdict": decided, "never": True, "not_checked": "cost"}
    if s.goal == "cost_cap" and (s.dollars, s.fault) in (("tokens", "new_price_table"), ("model_priced", s.fault)):
        return {"decidable": False, "verdict": decided}
    if s.goal in ("margin", "per_accepted") and s.dollars == "free":  # no candidate is cheaper than another
        return {"decidable": False, "verdict": decided}
    # How far the truth is on the right side of the goal. The margin goal allows a loss up to the margin.
    side = SHIFT[s.truth] + (MARGIN if s.goal == "margin" else 0.0)
    out: dict[str, Any] = {"decidable": True, "verdict": decided, "side": round(side, 4)}
    if side >= CLEAR:
        out["at_least"] = ADOPT_AT_LEAST
    elif side <= -0.10:
        out["at_most"] = ADOPT_AT_MOST
    # No candidate truly meets the goal: the planted one does not, and every other one is worse than the base or
    # breaks the cap. The target is about adopting against a base; the study did not measure a goal with none.
    out["none_meets"] = side <= 0 and has_base
    return out
