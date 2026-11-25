"""The tasks of a candidate that joined: `tasks pick`, read from the log."""

from __future__ import annotations

from .strategy import Seen

SIGMA_U, SLOPE_SD, ARMS_2PL = 0.5, 0.3, 8  # as `tasks pick` has them


def tasks(seen: Seen, name: str, count: int) -> list[str]:
    """The next tasks of a candidate: those that cut the spread of its score over the search tasks the most, by what the
    other candidates did on them. With fewer than two others, or with no such task left, those it ran the least."""
    from ..tasks import data
    from ..tasks.fit import fit_bank
    from ..tasks.posterior import CandidatePosterior
    from ..tasks.select import next_tasks

    search, had = list(seen.experiment.tasks), seen.on_task([name])
    runs = [r for r in data.read_log(seen.state.documents.values(), _accepted(seen)) if r.task in had]
    split = data.split(runs, [r.arm == name for r in runs])
    picked: list[str] = []
    if len(split.bank.arms) > 1:
        fit = fit_bank(split.bank, model="2pl" if len(split.bank.arms) >= ARMS_2PL else "rasch",
                       slope_sd=SLOPE_SD, sigma_u=SIGMA_U).for_suite(search)
        post = CandidatePosterior(fit, split.results)
        picked = [t["task"] for t in next_tasks(post, "loss", len(search), seen.experiment.seed, name)
                  if not had[t["task"]]]
    return [*picked, *(t for t in seen.least([name]) if t not in picked)][:min(count, len(search))]


def _accepted(seen: Seen) -> dict[str, float]:
    """The quality of each run that has a reading, on 0 to 1: the mean of its readings, or under the goal
    `cost_per_accepted` whether it is accepted."""
    goal, of = seen.experiment.goal, {}
    for item in seen.state.used:
        of.setdefault(item["run"], []).append(item["value"])
    mean = {run: sum(values) / len(values) for run, values in of.items()}
    if goal.kind != "cost_per_accepted":
        return mean
    return {run: float(value >= goal.accept_at - 1e-12) for run, value in mean.items()}
