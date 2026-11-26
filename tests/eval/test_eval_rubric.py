"""`eval rubric check`: the files against each other, and the rubric health report on built fits.

The fits are built from known parameters (`testing.build_fit`, no sampling). With `posterior_sd=0` every
draw equals the truth, so the report is checked against figures worked out by hand. All data is synthetic.
"""

from __future__ import annotations


import numpy as np
import pytest
from scipy.special import ndtr

from loopmath.eval import contracts as C
from loopmath.eval import fitfile as F
from loopmath.eval import rubric as R
from loopmath.eval import testing


def write(tmp_path, name, obj):
    return str(C.write_document(tmp_path / name, obj))


def study(tmp_path):
    files = testing.write_study_files(tmp_path)
    return {role: str(path) for role, path in files.items()}


def raw_value(**members):
    return {"schema": C.SCHEMA_VALUE, **members}


def exact(tmp_path, name="fit.json", **kwargs):
    kwargs.setdefault("posterior_sd", 0.0)
    kwargs.setdefault("n_draws", 3)
    return testing.build_fit(tmp_path / name, **kwargs)


def terms_with(terms, changes):
    out = []
    for row in terms:
        row = dict(row)
        key = (row["term"], row["judge"], row["dimension"])
        if key in changes:
            row["state"] = changes[key]
            row.pop("reason", None)
        out.append(row)
    return out


# ---------------------------------------------------------------------------------------------------
# Health: criteria that measure one thing

def _corr(pairs, size=5):
    corr = np.eye(size)
    for (a, b), value in pairs.items():
        corr[a, b] = corr[b, a] = value
    return corr


def test_two_criteria_that_measure_one_thing_are_flagged(tmp_path):
    built = exact(tmp_path, truth={"corr_run": _corr({(1, 2): 0.95, (0, 3): 0.5, (2, 4): 0.93})})
    report = R.health(built.fit)["correlated"]
    assert report["level"] == "run" and report["threshold"] == 0.9 and report["measured"] is True
    assert [(row["a"], row["b"]) for row in report["pairs"]] == [
        ("final/numbers_right", "final/clarity"), ("final/numbers_right", "final/depth"),
        ("final/numbers_right", "final/coverage"), ("final/clarity", "final/depth"),
        ("final/clarity", "final/coverage"), ("final/depth", "final/coverage")]     # criteria only: no overall
    assert [(row["a"], row["b"]) for row in report["flagged"]] == [("final/clarity", "final/depth")]
    flagged = report["flagged"][0]
    assert flagged["correlation"]["mean"] == pytest.approx(0.95) and flagged["p_above"] == 1.0
    other = next(row for row in report["pairs"] if (row["a"], row["b"]) == ("final/numbers_right", "final/coverage"))
    assert other["correlation"]["mean"] == pytest.approx(0.5) and other["flag"] is False and other["p_above"] == 0.0
    text = R.render({"rubric": {"file": "rubric.json", "id": "example", "version": "1", "components": 5,
                                "dimensions": [None] * 5}, "checked": {}, "warnings": [],
                     "health": R.health(built.fit)})
    assert "these two measure one thing: final/clarity and final/depth, run-level correlation 0.95 (0.95 to 0.95)" \
        in text.splitlines()


def test_criteria_of_different_steps_are_not_compared(tmp_path):
    rubric = C.validate_rubric({"schema": C.SCHEMA_RUBRIC, "id": "r", "version": "1", "steps": ["draft", "final"],
                                "components": [{"id": "a", "scale": {"kind": "fraction"}, "applies_to": ["draft", "final"]},
                                               {"id": "b", "scale": {"kind": "fraction"}}]})
    built = exact(tmp_path, rubric=rubric, truth={"corr_run": _corr({(0, 1): 0.97, (1, 2): 0.96}, 3)})
    assert [dim["id"] for dim in built.fit.dimensions] == ["draft/a", "final/a", "final/b"]
    report = R.health(built.fit)["correlated"]
    assert [(row["a"], row["b"]) for row in report["pairs"]] == [("final/a", "final/b")]
    assert report["flagged"][0]["correlation"]["mean"] == pytest.approx(0.96)


def test_run_level_figures_need_the_levels_split(tmp_path):
    base = exact(tmp_path, "base.json")
    terms = terms_with(base.fit["terms"], {("levels_split", None, None): "prior_only"})
    built = exact(tmp_path, truth={"corr_run": _corr({(1, 2): 0.95})}, terms=terms)
    report = R.health(built.fit)
    missing = {"term": "levels_split", "state": "prior_only", "needs": F.TERM_NEEDS["levels_split"]}
    assert report["correlated"] == {"level": "run", "threshold": 0.9, "measured": False, "pairs": [], "flagged": [],
                                    "not_measured": missing}
    run = report["overall"][0]["run"]
    assert run == {"measured": False, "share": None, "best_share": None, "weights": [], "not_measured": missing}
    assert report["overall"][0]["arms"]["measured"] is True       # the arm level does not need the split


# ---------------------------------------------------------------------------------------------------
# Health: everything scores the same

def test_a_dimension_with_no_spread_is_flagged(tmp_path):
    base = exact(tmp_path, "base.json")
    report = R.health(base.fit)["spread"]
    assert report["flagged"] == [] and [row["dimension"] for row in report["dims"]] == [
        dim["id"] for dim in base.fit.dimensions]
    q = base.truth["q_run"]
    depth = report["dims"][2]
    assert depth["kind"] == "linear" and depth["scale"] == "reported" and depth["pass_rate"] is None
    assert depth["spread"]["mean"] == pytest.approx(np.clip(q[:, 2], 0, 1).std())
    binary = report["dims"][0]
    assert binary["pass_rate"]["mean"] == pytest.approx((q[:, 0] >= 0).mean())
    assert report["dims"][3]["spread"]["mean"] == pytest.approx(ndtr(q[:, 3]).std())
    flat = q.copy()
    flat[:, 2] = 0.6 + 0.01 * np.linspace(-1, 1, len(q))          # depth: every output near 6 of 10
    flat[:, 0] = np.abs(flat[:, 0]) + 0.1                         # numbers_right: every output passes
    built = exact(tmp_path, truth={"q_run": flat})
    report = R.health(built.fit)["spread"]
    assert report["flagged"] == ["final/numbers_right", "final/depth"]
    assert report["dims"][0]["pass_rate"]["mean"] == 1.0 and report["dims"][2]["spread"]["mean"] < 0.01
    text = R.render({"rubric": {"file": "rubric.json", "id": "example", "version": "1", "components": 5,
                                "dimensions": [None] * 5}, "checked": {}, "warnings": [],
                     "health": R.health(built.fit)})
    assert "everything scores the same: final/numbers_right, pass rate 1.00 (1.00 to 1.00)" in text.splitlines()
    assert any(line.startswith("everything scores the same: final/depth, sd of reported quality 0.00")
               for line in text.splitlines())


def test_a_rare_verdict_is_flagged_only_below_the_share(tmp_path):
    base = testing.build_fit(tmp_path / "base.json").truth["q_run"]
    q = base.copy()
    q[:, 0] = 0.5
    q[:4, 0] = -0.5                                               # 4 of 36 fail: 11%
    assert R.health(exact(tmp_path, "a.json", truth={"q_run": q}).fit)["spread"]["flagged"] == []
    q[1:4, 0] = 0.5                                               # 1 of 36 fails: under 5%
    assert R.health(exact(tmp_path, "b.json", truth={"q_run": q}).fit)["spread"]["flagged"] == ["final/numbers_right"]


# ---------------------------------------------------------------------------------------------------
# Health: anchors against judges

def _two_anchor_judges():
    return C.validate_judges({"schema": C.SCHEMA_JUDGES, "anchor": ["first", "second"], "judges": [
        {"id": "first", "kind": "person"}, {"id": "second", "kind": "person"},
        {"id": "model", "kind": "model", "model": {"id": "model-large", "family": "alpha"}}]})


def test_anchors_that_disagree_more_than_the_judges_are_flagged(tmp_path):
    bias = np.zeros((3, 5))
    bias[0], bias[1] = 0.1, -0.1
    noise = np.full((3, 5), 0.02)
    built = exact(tmp_path, judges=_two_anchor_judges(), truth={"bias": bias, "tau": noise, "sigma": noise})
    report = R.health(built.fit)["anchors"]
    assert report["anchors"] == ["first", "second"] and report["measured"] is True
    assert report["flagged"] == [dim["id"] for dim in built.fit.dimensions]
    row = report["dims"][2]
    assert row["anchors_apart"]["mean"] == pytest.approx(np.sqrt(0.2 ** 2 + 4 * 0.02 ** 2))
    assert row["judges_apart"]["mean"] == pytest.approx(np.sqrt(0.1 ** 2 + 4 * 0.02 ** 2))
    assert row["difference"]["mean"] == pytest.approx(row["anchors_apart"]["mean"] - row["judges_apart"]["mean"])
    assert row["p_anchors_more"] == 1.0 and row["flag"] is True
    # Anchors that agree, and a judge that is off: nothing to flag.
    bias = np.zeros((3, 5))
    bias[2] = 0.2
    built = exact(tmp_path, "agree.json", judges=_two_anchor_judges(),
                  truth={"bias": bias, "tau": noise, "sigma": noise})
    report = R.health(built.fit)["anchors"]
    assert report["measured"] is True and report["flagged"] == []
    assert report["dims"][2]["difference"]["hi"] < 0 and report["dims"][2]["p_anchors_more"] == 0.0


def test_the_anchor_flag_needs_an_interval_that_excludes_zero(tmp_path):
    bias = np.zeros((3, 5))
    bias[0], bias[1] = 0.012, -0.012                              # a little further apart than the judge is
    noise = np.full((3, 5), 0.05)
    built = testing.build_fit(tmp_path / "fit.json", judges=_two_anchor_judges(), posterior_sd=0.3,
                              truth={"bias": bias, "tau": noise, "sigma": noise})
    row = R.health(built.fit)["anchors"]["dims"][2]
    assert 0 < row["p_anchors_more"] < 1 and row["difference"]["lo"] < 0 < row["difference"]["hi"]
    assert row["flag"] is False


def test_anchor_agreement_is_not_measured_without_two_anchors_or_their_noise(tmp_path):
    report = R.health(exact(tmp_path, "one.json").fit)["anchors"]
    assert report == {"anchors": ["reviewer"], "measured": False, "dims": [], "flagged": [],
                      "reason": "needs 2 or more anchor judges and one other judge on the same targets; the fit has "
                                "1 anchor judge and 2 other judges"}
    judges = testing.example_judges()
    judges["anchor"] = []
    report = R.health(exact(tmp_path, "none.json", judges=C.validate_judges(judges)).fit)["anchors"]
    assert report["anchors"] == [] and report["measured"] is False and "0 anchor judges and 3 other" in report["reason"]
    base = exact(tmp_path, "base.json", judges=_two_anchor_judges())
    terms = terms_with(base.fit["terms"], {("sigma", "second", dim["id"]): "prior_only" for dim in base.fit.dimensions})
    report = R.health(exact(tmp_path, "prior.json", judges=_two_anchor_judges(), terms=terms).fit)["anchors"]
    assert report["measured"] is False and report["dims"] == []
    assert report["reason"] == "tau and sigma of the anchor judges are not measured by this design"


# ---------------------------------------------------------------------------------------------------
# Health: criteria against overall

def _simple_rubric():
    return C.validate_rubric({"schema": C.SCHEMA_RUBRIC, "id": "simple", "version": "1", "components": [
        {"id": "a", "scale": {"kind": "fraction"}}, {"id": "b", "scale": {"kind": "fraction"}},
        {"id": "overall", "role": "overall", "scale": {"kind": "fraction"}}]})


def _simple_truth():
    """Per run, overall = (a + b) / 2 plus a part of sd 0.01 that no criterion sees. Across arms it is the mean.

    Every arm sits 6 or more sds inside [0, 1], so reported quality is the hidden quality and 8 / 9 is exact."""
    a, b = np.array([0.5, 0.6, 0.7]), np.array([0.74, 0.4, 0.5])
    sd = np.array([0.04, 0.04, 0.03])                             # 0.03^2 = 0.5 x 0.04^2 + 0.01^2
    corr = _corr({(0, 2): 2 / 3, (1, 2): 2 / 3}, 3)               # 0.5 x 0.04^2 / (0.04 x 0.03)
    return {"mu": np.stack([a, b, (a + b) / 2], axis=1), "sd_run": sd, "corr_run": corr,
            "sd_input": np.full(3, 0.01)}


def test_equal_weights_recover_an_overall_built_from_the_criteria(tmp_path):
    built = exact(tmp_path, rubric=_simple_rubric(), truth=_simple_truth())
    blocks = R.health(built.fit)["overall"]
    assert len(blocks) == 1
    block = blocks[0]
    assert block["dimension"] == "final/overall" and block["weights_source"] == "equal"
    assert block["criteria"] == ["final/a", "final/b"]
    run = block["run"]
    assert run["measured"] is True
    assert run["share"]["mean"] == pytest.approx(8 / 9) and run["best_share"]["mean"] == pytest.approx(8 / 9)
    assert [(row["component"], row["given"]) for row in run["weights"]] == [("a", 0.5), ("b", 0.5)]
    assert [row["best"]["mean"] for row in run["weights"]] == pytest.approx([0.5, 0.5])
    arms = block["arms"]
    assert arms["measured"] is True and arms["share"]["mean"] == pytest.approx(1.0, abs=1e-6)
    assert arms["rank_differs"] == [] and [row["p_differs"] for row in arms["ranks"]] == [0.0, 0.0, 0.0]
    assert [(row["arm"], row["rank_overall"]) for row in arms["ranks"]] == [
        ("baseline", 1), ("strong-draft", 3), ("strong-all", 2)]
    assert block["threshold"] == 0.5 and block["low"] is False


def test_the_users_weights_are_set_beside_the_best_weights(tmp_path):
    built = exact(tmp_path, rubric=_simple_rubric(), truth=_simple_truth())
    value = C.validate_value(raw_value(weights={"a": 3}))
    block = R.health(built.fit, value)["overall"][0]
    assert block["weights_source"] == "value"
    run = block["run"]
    assert run["share"]["mean"] == pytest.approx(4 / 9)           # the squared correlation of a and overall
    assert run["best_share"]["mean"] == pytest.approx(8 / 9)
    assert [(row["component"], row["given"]) for row in run["weights"]] == [("a", 1.0), ("b", 0.0)]
    assert [row["best"]["mean"] for row in run["weights"]] == pytest.approx([0.5, 0.5])
    truth = _simple_truth()["mu"]
    want = np.corrcoef(truth[:, 0], truth[:, 2])[0, 1] ** 2
    arms = block["arms"]
    assert arms["share"]["mean"] == pytest.approx(want, abs=1e-4)
    assert [(row["arm"], row["rank_criteria"], row["rank_overall"], row["p_differs"]) for row in arms["ranks"]] == [
        ("baseline", 3, 1, 1.0), ("strong-draft", 2, 3, 1.0), ("strong-all", 1, 2, 1.0)]
    assert arms["rank_differs"] == ["baseline", "strong-draft", "strong-all"]
    assert block["low"] is True


def _simulate_run_covariance(truth, kinds, n=400000, seed=9):
    """Covariance of reported quality between the runs of one input and arm, by simulation: draw two runs
    that share the input part and take half the mean outer product of their difference, over the arms."""
    rng = np.random.default_rng(seed)
    size = len(kinds)
    cov_input = np.outer(truth["sd_input"], truth["sd_input"]) * truth["corr_input"]
    cov_run = np.outer(truth["sd_run"], truth["sd_run"]) * truth["corr_run"]
    total = np.zeros((size, size))
    for mu in truth["mu"]:                                        # every arm has the same number of runs
        shared = rng.multivariate_normal(np.zeros(size), cov_input, n)
        pair = []
        for _ in range(2):
            q = mu + shared + rng.multivariate_normal(np.zeros(size), cov_run, n)
            pair.append(np.stack([(q[:, d] >= 0).astype(float) if kind == "binary" else
                                  ndtr(q[:, d]) if kind == "items" else np.clip(q[:, d], 0, 1)
                                  for d, kind in enumerate(kinds)], axis=1))
        diff = pair[0] - pair[1]
        total += diff.T @ diff / (2 * n)
    return total / len(truth["mu"])


FIT_KINDS = ["binary", "levels", "linear", "items", "linear"]


@pytest.mark.parametrize("weights", [None, np.array([0.0, 1.0, 2.0, 1.0])])
def test_the_run_level_share_is_of_reported_quality_against_a_simulation(tmp_path, weights):
    # Overall goes with the binary criterion, the items criterion and depth. Equal weights put the binary
    # criterion in the score; the example value file gives clarity 1, depth 2, coverage 1.
    corr = _corr({(0, 4): 0.5, (3, 4): 0.4, (2, 4): 0.4})
    built = exact(tmp_path, truth={"corr_run": corr})
    block = R.health(built.fit, None if weights is None else testing.example_value(gated=False))["overall"][0]
    cov = _simulate_run_covariance(built.truth, FIT_KINDS)
    cc, co, oo = cov[:4, :4], cov[:4, 4], cov[4, 4]
    w = np.ones(4) if weights is None else weights
    assert block["run"]["share"]["mean"] == pytest.approx((w @ co) ** 2 / (w @ cc @ w * oo), abs=0.006)
    beta = np.linalg.solve(cc, co)
    assert block["run"]["best_share"]["mean"] == pytest.approx(co @ beta / oo, abs=0.006)
    assert [row["given"] for row in block["run"]["weights"]] == pytest.approx(list(w / w.sum()))
    best = [row["best"]["mean"] for row in block["run"]["weights"]]
    assert best == pytest.approx(list(beta / np.abs(beta).sum()), abs=0.02)
    assert sum(abs(x) for x in best) == pytest.approx(1.0)
    # On the fitting scale the best weights would explain 0.5^2 + 0.4^2 + 0.4^2 = 0.57. Reported quality
    # cuts the binary criterion to a verdict, so less is explained.
    assert block["run"]["best_share"]["mean"] < 0.57 - 0.03
    assert block["run"]["method"]["scale"] == "reported quality of each run, between the runs of one input and arm"
    assert block["run"]["method"]["draws_used"] == 3


def test_a_binary_criterion_explains_two_over_pi_of_its_latent_share(tmp_path):
    # A binary criterion with latent correlation 0.8 to a linear overall component centred at 0.5 with sd
    # 0.05 (no clipping). For a standard normal x and y with correlation r, corr(1[x >= 0], y) is
    # r x sqrt(2 / pi), so the criterion explains 0.8^2 x 2 / pi = 0.407437 of the overall quality, not 0.64.
    rubric = C.validate_rubric({"schema": C.SCHEMA_RUBRIC, "id": "r2", "version": "1", "components": [
        {"id": "criterion", "scale": {"kind": "binary"}},
        {"id": "overall", "role": "overall", "scale": {"kind": "linear", "range": [0, 1]}}]})
    built = exact(tmp_path, rubric=rubric, n_draws=8, truth={
        "mu": [[0, 0.5]] * 3, "sd_input": [0, 0], "sd_run": [1, 0.05], "corr_run": [[1, 0.8], [0.8, 1]]})
    block = R.health(built.fit)["overall"][0]
    assert block["run"]["share"]["mean"] == pytest.approx(0.8 ** 2 * 2 / np.pi, abs=1e-5)
    assert block["run"]["best_share"]["mean"] == pytest.approx(0.8 ** 2 * 2 / np.pi, abs=1e-5)
    assert block["low"] is True


def test_runs_that_share_an_input_do_not_count_as_run_level_agreement(tmp_path):
    # All of the link between the criterion and overall sits at the input level: between the runs of one
    # input the criterion explains nothing, whatever the input-level correlation.
    rubric = C.validate_rubric({"schema": C.SCHEMA_RUBRIC, "id": "r3", "version": "1", "components": [
        {"id": "criterion", "scale": {"kind": "items"}},
        {"id": "overall", "role": "overall", "scale": {"kind": "fraction"}}]})
    built = exact(tmp_path, rubric=rubric, truth={
        "mu": [[0.2, 0.5]] * 3, "sd_input": [0.8, 0.05], "sd_run": [0.6, 0.05],
        "corr_input": [[1, 0.9], [0.9, 1]], "corr_run": [[1, 0], [0, 1]]})
    assert R.health(built.fit)["overall"][0]["run"]["share"]["mean"] == pytest.approx(0.0, abs=1e-6)
    kinds = ["items", "fraction"]
    linked = exact(tmp_path, "linked.json", rubric=rubric, truth={
        "mu": [[0.2, 0.5]] * 3, "sd_input": [0.8, 0.05], "sd_run": [0.6, 0.05],
        "corr_input": [[1, 0.9], [0.9, 1]], "corr_run": [[1, 0.7], [0.7, 1]]})
    cov = _simulate_run_covariance(linked.truth, kinds)
    share = R.health(linked.fit)["overall"][0]["run"]["share"]["mean"]
    assert share == pytest.approx(cov[0, 1] ** 2 / (cov[0, 0] * cov[1, 1]), abs=0.006)


def test_no_overall_component_means_no_overall_block(tmp_path):
    rubric = C.validate_rubric({"schema": C.SCHEMA_RUBRIC, "id": "r", "version": "1", "components": [
        {"id": "a", "scale": {"kind": "fraction"}}, {"id": "b", "scale": {"kind": "fraction"}}]})
    report = R.health(exact(tmp_path, rubric=rubric).fit)
    assert report["overall"] == [] and set(report) == {"fit", "converged", "draws", "correlated", "spread", "anchors",
                                                        "overall"}


def test_two_arms_give_ranks_and_no_share_across_arms(tmp_path):
    small = {"model": {"id": "model-small", "family": "beta"}}
    large = {"model": {"id": "model-large", "family": "alpha"}}
    runs = testing.example_runs(arms={"one": [{"step": "final", **small}], "two": [{"step": "final", **large}]})
    truth = _simple_truth()
    truth["mu"] = truth["mu"][:2]
    arms = R.health(exact(tmp_path, rubric=_simple_rubric(), runs=runs, truth=truth).fit)["overall"][0]["arms"]
    assert arms["measured"] is False and arms["share"] is None and arms["reason"] == "needs 3 or more arms; the fit has 2"
    assert [(row["arm"], row["rank_criteria"], row["rank_overall"]) for row in arms["ranks"]] == [
        ("one", 1, 1), ("two", 2, 2)]
