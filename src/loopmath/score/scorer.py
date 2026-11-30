"""The scorer: the judge fit of `loopmath.flows.judges` behind the `Scorer` interface.

A direct outcome has zero scoring error. For judge readings the engine gets the unpooled estimate, because it pools
the runs itself.

The fit takes one value per run and judge, so this module first makes them. Several readings of one judge on one run
are averaged. A judge that read under two versions of a rubric is two judges to the fit. Where no run was read by two
judges the fit cannot tell a judge's noise from the spread between runs (`told_apart`): there, and where it refuses, a
reading's own sd is used when it states one.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

from ..contracts import warnings
from ..contracts.interfaces import ScoreInput, ScoreResult
from ..contracts.readings import DIRECT_OUTCOME
from ..contracts.state import ON_THE_END

warnings.register(
    "judge_fit_refused", "{count} judges gave readings and the judge fit takes at most {most}, so the quality of a run "
    "is the mean of its readings, with no correction for the judges", "Score with fewer judges.")
warnings.register(
    "repeats_averaged", "judge {judge} read {count} runs more than once, and its readings of one run are averaged",
    "Nothing to fix. The noise of this judge is that of the average.")
warnings.register(
    "rubric_versions", "judge {judge} read under {count} versions of a rubric ({versions}), so it is treated as "
    "{count} judges, each with its own bias and noise",
    "Read every run under one version, or let one judge read some runs under both.")

NOISE_UNKNOWN = ("it cannot be told from the spread between runs, since no run was read by two judges; a second judge "
                 "on some of the runs would tell them apart")
ROUNDING = ON_THE_END  # a quality this close past 0 or 1 is put on the range, not called cut: a fit's last digits move

Reading = Mapping[str, Any]


class OutcomeScorer:
    """A direct pass or fail is observed exactly. Judge readings use the fitted bias and noise."""

    def score(self, given: ScoreInput) -> ScoreResult:
        """Score runs."""
        from ..flows import judges

        direct = {}
        judged = []
        for reading in given.readings:
            if reading.get("origin") == DIRECT_OUTCOME:
                direct[reading["run"]] = (reading["value"], 0.0)
            else:
                judged.append(reading)

        versions = _versions(judged)
        readings, said = _one_each(judged, versions)
        said += [warnings.make("rubric_versions", judge=judge, count=len(held), versions=", ".join(map(_version, held)))
                 for judge, held in sorted(versions.items())]
        fit = judges.fit_readings(given.runs, readings, given.experiment.goal.score)
        if fit["refused"]:
            found = _means(readings, math.sqrt(math.prod(judges.NOISE_RANGE)))
            said.append(warnings.make("judge_fit_refused", count=len(fit["judges"]), most=judges.MAX_SCORED_JUDGES))
        else:
            found = {run: (row["unpooled"], row["unpooled_sd"]) for run, row in fit["runs"].items()}
            if not told_apart(judged):
                stated = {r["run"]: r["sd"] for r in readings if r["sd"] is not None}
                found = {run: (value, stated.get(run, sd)) for run, (value, sd) in found.items()}
        # A judge can also read a run with a known result. Keep that reading in the judge fit,
        # and pass the observed result to the engine exactly once.
        found.update(direct)
        kept = {run: value if ROUNDING < value < 1.0 - ROUNDING else float(value > 0.5)
                for run, (value, _) in found.items()}
        cut = tuple(run for run, (value, _) in sorted(found.items()) if not -ROUNDING <= value <= 1.0 + ROUNDING)
        if cut:
            said.append(warnings.make("quality_cut", count=len(cut)))
        return ScoreResult(
            quality={run: (kept[run], sd) for run, (_, sd) in sorted(found.items())},
            cut=cut, skipped=tuple(given.skipped), warnings=tuple(said),
            judges=_judges({row["id"]: row for row in fit["judges"]}, judged, versions))


# The application keys saved answers and fits by the scorer's qualified class name.
# Existing imports construct the new scorer and cannot reuse results made with the old weighting.
JudgeScorer = OutcomeScorer


def told_apart(readings: Iterable[Reading]) -> bool:
    """Whether a judge's noise can be told from the spread between runs: some run was read by two judges. With one
    judge per run only the sum of the two is in the readings, and how a fit splits it is the fit's prior."""
    readings = tuple(r for r in readings if r.get("origin") != DIRECT_OUTCOME)
    versions, seen = _versions(readings), {}
    return any(seen.setdefault(r["run"], _key(r, versions)) != _key(r, versions) for r in readings)


def _versions(readings: Sequence[Reading]) -> dict[str, list[str | None]]:
    """The versions of a rubric that each judge read under, of the judges that named more than one. Their readings that
    name none are last, as None."""
    held: dict[str, set[str | None]] = {}
    for reading in readings:
        held.setdefault(reading["judge"], set()).add(reading.get("rubric"))
    return {judge: sorted(several, key=lambda v: (v is None, v or "")) for judge, several in held.items()
            if len(several - {None}) > 1}


def _version(rubric: str | None) -> str:
    return "none named" if rubric is None else rubric


def _key(reading: Reading, versions: Mapping[str, Any]) -> str:
    """What the fit calls the judge of a reading: its id, with the version of the rubric when it read under several."""
    judge = reading["judge"]
    return f"{judge}\x1f{reading.get('rubric') or ''}" if judge in versions else judge


def _one_each(readings: Sequence[Reading], versions: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[Any]]:
    """One reading per run and judge, and a note for each judge with several on a run. An average states an sd when
    each of its readings does, and it keeps the sds of them all."""
    groups: dict[tuple[str, str], list[Reading]] = {}
    for reading in readings:
        groups.setdefault((reading["run"], _key(reading, versions)), []).append(reading)
    out, repeated = [], {}
    for (run, key), several in sorted(groups.items()):
        n, sds = len(several), [r.get("sd") for r in several]
        out.append({"run": run, "judge": key, "by": several[0].get("by"),
                    "value": math.fsum(r["value"] for r in several) / n if n > 1 else several[0]["value"],
                    "sd": None if None in sds else math.sqrt(math.fsum(sd * sd for sd in sds)) / n, "sds": sds})
        if n > 1:
            repeated.setdefault(several[0]["judge"], set()).add(run)
    return out, [warnings.make("repeats_averaged", judge=judge, count=len(runs))
                 for judge, runs in sorted(repeated.items())]


def _judges(fitted: Mapping[str, Mapping[str, Any]], readings: Sequence[Reading],
            versions: Mapping[str, Sequence[str | None]]) -> dict[str, dict[str, Any]]:
    """What is known of each judge. A judge with several versions of a rubric has no bias and no noise of its own: it
    has `rubrics`, with those of each version."""
    counts: dict[str, int] = {}
    for reading in readings:
        key = _key(reading, versions)
        counts[key] = counts.get(key, 0) + 1

    def one(key: str) -> dict[str, Any]:
        return {"bias": fitted[key]["bias"], "noise": fitted[key]["noise"], "readings": counts[key]}

    out: dict[str, dict[str, Any]] = {}
    for judge in sorted({r["judge"] for r in readings}):
        if judge not in versions:
            out[judge] = one(judge)
            continue
        parts = [{"rubric": v, **one(_key({"judge": judge, "rubric": v}, versions))} for v in versions[judge]]
        out[judge] = {"bias": None, "noise": None, "readings": sum(p["readings"] for p in parts), "rubrics": parts}
    return out


def _means(readings: Sequence[Reading], typical: float) -> dict[str, tuple[float, float]]:
    """Each run's mean reading and its sd. The sd comes from the spread of the readings, which counts as no less than
    `typical`, the middle of what the fit expects of a judge's noise: judges that agree by chance do not make a run
    certain. It is no less than the sds that the readings state give their mean, and one that states none has `typical`.
    With one reading it is the sd that the reading states, else `typical`. Of an average, it is what the sds of its own
    readings give it, where again one that states none has `typical`, unless none of them states one."""
    by_run: dict[str, list[Reading]] = {}
    for reading in readings:
        by_run.setdefault(reading["run"], []).append(reading)
    out = {}
    for run, several in by_run.items():
        values, n = [r["value"] for r in several], len(several)
        mean = math.fsum(values) / n
        stated = [typical if set(r["sds"]) == {None} else math.sqrt(math.fsum(
            (typical if sd is None else sd) ** 2 for sd in r["sds"])) / len(r["sds"]) for r in several]
        sd = math.sqrt(math.fsum(s * s for s in stated)) / n if n > 1 else stated[0]
        if n > 1:
            spread = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (n - 1))
            sd = max(sd, max(spread, typical) / math.sqrt(n))
        out[run] = (mean, sd)
    return out
