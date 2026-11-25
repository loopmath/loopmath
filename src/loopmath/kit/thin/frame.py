"""From a scenario to what the made up customer needs: a planted truth, a plan, the experiment's input file, and
what must hold at the end (plans/02-thin-path.md section 6.3).

The truth and the plan are those of `loopmath.contracts.builders`, so the kit draws a run as every other test's
builder does. Every number of the thin tier is here and nowhere else.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from loopmath.contracts import prices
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
ADOPT_AT_LEAST, ADOPT_AT_MOST = 0.90, 0.05  # first guesses; stage 3 turns them into a promise


@dataclass(frozen=True)
class Frame:
    """What one scenario plants. `winner` is the candidate the truth favours, `base` is None when the experiment
    has none, and `trap` is a candidate that would win on quality and breaks the cost cap."""

    scenario: Scenario
    truth: Truth
    plan: Plan
    experiment: dict[str, Any]  # the input file, as the customer writes it
    base: str | None
    winner: str
    expects: dict[str, Any]
    trap: str | None = None

    @property
    def names(self) -> list[str]:
        """The candidates the experiment lists."""
        return list(self.truth.arms)


def tokens_for(usd: float) -> dict[str, int]:
    """Token counts that the packaged price table prices at `usd`: ten input tokens for each output token."""
    rate = prices.load().rates[PRICED_MODEL]
    out = usd * 1e6 / (10 * rate["input"] + rate["output"])
    return {"input": round(10 * out), "output": round(out)}


def frame(s: Scenario) -> Frame:
    count, has_base = int(s.candidates[0]), not s.candidates.endswith("no_base")
    first = "old" if has_base else "one"
    names = [first, "new"] + [f"alt{i}" for i in range(1, count - 1)]
    quality = {first: BASE_QUALITY, "new": BASE_QUALITY + SHIFT[s.truth]}
    quality.update({name: BASE_QUALITY - OTHERS_BELOW for name in names[2:]})
    # Quality alone decides the truth under every goal. Under a cap both are under it. Under a margin the
    # planted candidate is the cheaper one, so it is the answer whenever its quality is within the margin.
    usd = {name: 0.15 for name in names}
    if s.goal == "cost_cap":
        usd.update({first: 0.14, "new": 0.12})
    elif s.goal == "margin":
        usd.update({first: 0.20, "new": 0.12})
    trap = names[2] if s.goal == "cost_cap" and count > 2 else None
    if trap:
        quality[trap], usd[trap] = BASE_QUALITY + TRAP[0], TRAP[1]

    def arm(name: str) -> Arm:
        if s.dollars == "tokens":
            return Arm(quality[name], usd[name], base=name == first and has_base, tokens=tokens_for(usd[name]),
                       model=PRICED_MODEL)
        return Arm(quality[name], None if s.dollars == "missing_all" else usd[name], base=name == first and has_base)

    reader = Reader(noise=0.05, sd=STATED_SD if s.scores == "stated_sd" else None)
    if s.scores == "pass_fail":  # a team that writes pass or fail on the row declares no judge
        judges = {"outcome": reader}
    elif s.scores == "two_judges":
        judges = {"j1": reader, "j2": Reader(bias=0.05, noise=0.10)}
    else:
        judges = {"j1": reader}
    truth = Truth(
        arms={name: arm(name) for name in names}, tasks=task_shifts(TASKS, TASK_SD, s.seed), judges=judges,
        run_sd=RUN_SD, cost_sd=COST_SD, no_usd=NO_USD_SHARE if s.dollars == "missing_fifth" else 0.0,
        failed=CRASH_SHARE if s.fault == "failed_run" else 0.0,
        late={"one_late": LATE_SHARE, "all_late": 1.0}.get(s.scores, 0.0))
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
        blocks=BLOCKS, form="accepted" if s.scores == "pass_fail" else "line",
        budget={"runs": BLOCKS * len(names)}, more={"seed": s.seed})
    return Frame(s, truth, plan, experiment_input(truth, plan), first if has_base else None, "new",
                 _expects(s, has_base), trap)


def _expects(s: Scenario, has_base: bool) -> dict[str, Any]:
    """What must hold at the end, over seeds. `verdict` is the word for the planted candidate. A goal with cost
    in it and no dollars at all cannot be decided: then no verdict of that kind may come, and cost must be named
    as not checked. A price table that doubles under a cost cap moves the truth itself, so no rate is asked."""
    decided = "adopt" if has_base else "best"
    if s.goal in COST_GOALS and s.dollars == "missing_all":
        return {"decidable": False, "verdict": decided, "never": True, "not_checked": "cost"}
    if s.goal == "cost_cap" and s.dollars == "tokens" and s.fault == "new_price_table":
        return {"decidable": False, "verdict": decided}
    # How far the truth is on the right side of the goal. The margin goal allows a loss up to the margin.
    side = SHIFT[s.truth] + (MARGIN if s.goal == "margin" else 0.0)
    out: dict[str, Any] = {"decidable": True, "verdict": decided, "side": round(side, 4)}
    if side >= CLEAR:
        out["at_least"] = ADOPT_AT_LEAST
    elif side <= -0.10:
        out["at_most"] = ADOPT_AT_MOST
    return out
