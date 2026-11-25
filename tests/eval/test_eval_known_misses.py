"""Two things the default engine is known to miss (CHANGELOG, "Known limits" of 0.4.5), each written as what should
hold and expected to fail: capability cases 17 and 18. A test here that passes is a reason to take its mark away.

Slow, as the rest of the recovery checks: they run with LOOPMATH_EVAL_SLOW=1.
"""

from pathlib import Path

import numpy as np
import pytest

from loopmath.eval import contracts as C
from loopmath.eval import fit, model, simulate, specs

pytestmark = pytest.mark.slow


def fits(name, studies):
    """Simulated studies of the catalog, each as the draws of its fit and what is true of it, both in the order of
    the fit's index."""
    for seed in range(studies):
        sim = simulate.generate(specs.get(name), seed=seed)
        design = model.build(C.Study(Path("."), sim.runs, sim.scores, sim.pairs, sim.items), sim.rubric, sim.judges,
                             allow_simulated=True)
        meta, draws = fit.fit_design(design, seed=0)
        dims = [dim["id"] for dim in meta["dimensions"]]
        there = sim.truth["index"]
        order = [[dim["id"] for dim in there["dimensions"]].index(dim) for dim in dims]
        judges = [there["judges"].index(judge) for judge in meta["index"]["judges"]]
        arms = [there["arms"].index(arm) for arm in meta["index"]["arms"]]
        yield (meta, draws, np.asarray(sim.truth["mu"], float)[np.ix_(arms, order)],
               np.asarray(sim.truth["sigma"], float)[np.ix_(judges, order)])


@pytest.mark.xfail(strict=True, reason="the arm means of a yes or no component sit low")
def test_case_17_with_a_biased_cheap_judge_and_a_rare_person_the_arm_means_are_within_0_05():
    errors = [draws["mu"].mean(axis=0) - mu for _, draws, mu, _ in fits("cheap-vs-strong-judge", 10)]
    worst = np.abs(np.mean(errors, axis=0)).max()
    assert worst <= 0.05, worst


@pytest.mark.xfail(strict=True, reason="the call noise of one judge on items is put too low, with too narrow a range")
def test_case_18_the_90_percent_range_of_a_call_noise_of_0_40_holds_it_in_85_to_95_percent_of_studies():
    hits = {}
    for meta, draws, _, sigma in fits("case-items-uneven", 20):
        low, high = np.percentile(draws["sigma"], [5, 95], axis=0)
        for j, judge in enumerate(meta["index"]["judges"]):
            for d, dim in enumerate(meta["dimensions"]):
                if np.isclose(sigma[j, d], 0.40) and np.isfinite(low[j, d]):
                    hits.setdefault((judge, dim["id"]), []).append(low[j, d] <= 0.40 <= high[j, d])
    shares = {at: float(np.mean(held)) for at, held in hits.items()}
    assert shares and all(0.85 <= share <= 0.95 for share in shares.values()), shares
