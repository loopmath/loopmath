"""The tasks of a candidate that joined: `tasks pick`, read from the log."""

from __future__ import annotations

from .strategy import Seen

SIGMA_U, SLOPE_SD, ARMS_2PL = 0.5, 0.3, 8  # as `tasks pick` has them


def tasks(seen: Seen, name: str, count: int) -> list[str]:
    """The next tasks of a candidate: those that cut the spread of its score over the search tasks the most, by what the
    other candidates did on them. With fewer than two others, or with no such task left, those it ran the least.

    What the others did are the scored runs as the engine took them, which a look leaves in the state. With none there
    (a state that nothing scored), there is nothing to pick by."""
    from ..tasks import data
    from ..tasks.fit import fit_bank
    from ..tasks.posterior import CandidatePosterior
    from ..tasks.select import next_tasks

    search, had = list(seen.experiment.tasks), seen.on_task([name])
    values = {row.run: row.quality for row in getattr(seen.state, "rows", None) or () if row.task in had}
    runs = data.read_log((seen.state.documents[run] for run in values), values)
    split = data.split(runs, [r.arm == name for r in runs])
    picked: list[str] = []
    if len(split.bank.arms) > 1:
        fit = fit_bank(split.bank, model="2pl" if len(split.bank.arms) >= ARMS_2PL else "rasch",
                       slope_sd=SLOPE_SD, sigma_u=SIGMA_U).for_suite(search)
        post = CandidatePosterior(fit, split.results)
        picked = [t["task"] for t in next_tasks(post, "loss", len(search), seen.experiment.seed, name)
                  if not had[t["task"]]]
    return [*picked, *(t for t in seen.least([name]) if t not in picked)][:min(count, len(search))]
