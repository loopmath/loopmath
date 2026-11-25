"""The scorer: the judge fit of `loopmath.flows.judges` behind the `Scorer` interface.

It chooses no reading and gives no verdict. A run's quality is the fit's unpooled estimate, because the engine pools
the runs itself and would otherwise count the same evidence twice.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from ..contracts import warnings
from ..contracts.interfaces import ScoreInput, ScoreResult

ROUNDING = 1e-9  # a quality no further than this outside 0 to 1 is a rounding error of the fit and is not listed as cut

warnings.register(
    "judge_fit_refused", "{count} judges gave readings and the judge fit takes at most {most}, so the quality of a run "
    "is the mean of its readings, with no correction for the judges", "Score with fewer judges.")


class JudgeScorer:
    """A run's quality is its readings less each judge's bias, weighed by each judge's noise."""

    def score(self, given: ScoreInput) -> ScoreResult:
        """Score runs."""
        from ..flows import judges

        fit = judges.fit_readings(given.runs, given.readings, given.experiment.goal.score)
        said = []
        if fit["refused"]:
            found = _means(given.readings, math.sqrt(math.prod(judges.NOISE_RANGE)))
            said.append(warnings.make("judge_fit_refused", count=len(fit["judges"]), most=judges.MAX_SCORED_JUDGES))
        else:
            found = {run: (row["unpooled"], row["unpooled_sd"]) for run, row in fit["runs"].items()}
        cut = tuple(run for run, (value, _) in sorted(found.items()) if not -ROUNDING <= value <= 1.0 + ROUNDING)
        if cut:
            said.append(warnings.make("quality_cut", count=len(cut)))
        return ScoreResult(
            quality={run: (min(1.0, max(0.0, value)), sd) for run, (value, sd) in sorted(found.items())},
            cut=cut, skipped=tuple(given.skipped), warnings=tuple(said),
            judges={row["id"]: {"bias": row["bias"], "noise": row["noise"], "readings": row["n"]}
                    for row in fit["judges"]})


def _means(readings: Sequence[Mapping[str, Any]], typical: float) -> dict[str, tuple[float, float]]:
    """Each run's mean reading and its sd. The sd comes from the spread of the readings, which counts as no less than
    `typical`, the middle of what the fit expects of a judge's noise: judges that agree by chance do not make a run
    certain. With one reading it is the sd that the reading states, else `typical`."""
    by_run: dict[str, list[Mapping[str, Any]]] = {}
    for reading in readings:
        by_run.setdefault(reading["run"], []).append(reading)
    out = {}
    for run, several in by_run.items():
        values = [r["value"] for r in several]
        mean = math.fsum(values) / len(values)
        if len(values) > 1:
            spread = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (len(values) - 1))
            out[run] = (mean, max(spread, typical) / math.sqrt(len(values)))
        else:
            stated = several[0].get("sd")
            out[run] = (mean, typical if stated is None else stated)
    return out
