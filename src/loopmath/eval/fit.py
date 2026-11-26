"""`score fit` (`eval fit` in loopmath 0.4): runs `model.py`, then the engine, then writes the fit file. A study
folder is imported into the log first, under a name the fit then reads:

    loopmath score study import FOLDER --study NAME
    loopmath score fit NAME --seed 0 --out FOLDER/fit.json

1. `model.build` reads the study and prints the identification report. With `--check-only` it stops there.
2. The engine fits (`engine_laplace.sample` by default, `engine_pymc.sample` with `--engine pymc`). Without
   the [bayes] extra, `--engine pymc` prints the install line, returns 1 and writes nothing.
3. The draws are thinned to `--keep-draws` (every chain keeps the same evenly spaced draws), `binary` and
   pairs-only dimensions are put in the reported unit, the anchors' total noise of one reading (`units.py`;
   one step for every engine), a parameter that does not exist is set to NaN (each NaN has a term in
   state `absent` with its reason), and `fitfile.assemble` and `fitfile.write_fit` write `fit.json` and
   its draws.

Saved draws. Every later command reads its intervals from the saved draws, so `--keep-draws` below
`MIN_KEEP_DRAWS` is refused. A 90% interval ends at the 5% and 95% points of the draws: with 400
independent draws each tail holds 20 draws and the share beyond a reported bound is 5% give or take
1.1 points (sqrt(0.05 * 0.95 / 400)). Below that the bounds are too rough to report.

Convergence. `diagnostics` describes the saved draws, not the chains before thinning. `diagnostics.checks`
lists four checks over the parameters that exist: split R-hat at most `RHAT_MAX`, effective sample size at
least `ESS_MIN` (both over `CHECKED`, which holds every draws array a later command reads: the
correlations and the target qualities too), divergent transitions at most `DIVERGENT_SHARE` of the draws
sampled, and at least `MIN_KEEP_DRAWS` saved draws. `converged` is false when any fails; the fit is
written either way.

Defaults: 4 chains of 1000 draws after 1000 warm-up draws. `fit_design` is the same path as a function,
for tests and other callers.

Engines. `--engine laplace` (the default) fits with
`engine_laplace` (Laplace or, with cut readings, EP marginal likelihood, empirical Bayes hyperparameters;
no [bayes] extra) and makes `--keep-draws` approximate draws unless `--draws` says otherwise. Its fit
file names the engine and says the draws are approximate (`engine.version`, `options.approximate_draws`),
and its `diagnostics.checks` add the engine's own checks (`optimizer`, `inner_newton`, `theta_hessian`,
and `cell_rule` when cut readings are integrated by the cell rule; each counted in `converged`) and
`boundary`, the sds the data cannot tell from 0 (not counted). Its draws repeat each of a few hundred
random theta points, so its effective sample size counts theta points, not saved draws (`cluster_ess`):
for the hyperparameters it is at most the number of theta points, and more saved draws per point do not
raise it. `--engine pymc` samples the full posterior with `engine_pymc` and needs the [bayes] extra.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ..output import EXIT_OK, EXIT_USER, emit_json
from . import contracts as C
from . import fitfile as F
from . import model as M
from . import units as U

OUTPUT_SCHEMA = "loopmath.eval-fit-report/1"   # what `eval fit --json` prints; the fit file is loopmath.eval-fit/2
RHAT_MAX = 1.05
ESS_MIN = 100.0
DIVERGENT_SHARE = 0.01
DEFAULT_DRAWS, DEFAULT_CHAINS = 1000, 4
MIN_KEEP_DRAWS = 400       # the fewest saved draws a reported 90% interval can stand on (see the module text)
BLOCK = 256                # columns per pass of the R-hat and effective sample size: bounds the memory
CHECKED = ("mu", "sd_input", "sd_run", "bias", "tau", "sigma", "halo_target", "halo_call", "family",
           "sd_judge_input", "sigma_pair", "position", "tie_width", "corr_input", "corr_run", "q_run")
LATER = ("corr_input", "corr_run", "q_run")   # checked when the engine returns them
ENGINES = ("pymc", "laplace")


def split_rhat_ess(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split R-hat and effective sample size of `x[chains, draws, P]`, per column.

    R-hat compares the two halves of every chain. The effective sample size sums the autocorrelation in
    pairs until a pair turns negative (Geyer's rule), with the pair sums kept from rising."""
    chains, draws, _ = x.shape
    half = draws // 2
    parts = np.concatenate([x[:, :half], x[:, half:2 * half]], axis=0)
    within = parts.var(axis=1, ddof=1).mean(axis=0)
    between = parts.mean(axis=1).var(axis=0, ddof=1)
    safe = np.where(within > 0, within, 1.0)
    rhat = np.sqrt(((half - 1) / half * within + between) / safe)
    centred = x - x.mean(axis=1, keepdims=True)
    size = 1 << (2 * draws - 1).bit_length()
    spectrum = np.fft.rfft(centred, n=size, axis=1)
    acov = np.fft.irfft(spectrum * np.conj(spectrum), n=size, axis=1)[:, :draws] / draws
    mean_var = acov[:, 0].mean(axis=0) * draws / (draws - 1)
    var_plus = mean_var * (draws - 1) / draws
    if chains > 1:
        var_plus = var_plus + x.mean(axis=1).var(axis=0, ddof=1)
    rho = 1.0 - (mean_var - acov.mean(axis=0)) / np.where(var_plus > 0, var_plus, 1.0)
    rho[0] = 1.0
    even = rho[0:2 * (draws // 2):2] + rho[1:2 * (draws // 2):2]
    even = np.minimum.accumulate(even, axis=0) * np.cumprod(even > 0, axis=0)
    spent = np.maximum(-1.0 + 2.0 * even.sum(axis=0), 1.0 / np.log10(chains * draws))
    return rhat, chains * draws / spent


def cluster_ess(x: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Effective sample size of the mean of each column of `x[chains, draws, P]` when draws with one label
    share one random draw of the hyperparameters and are independent given it (`engine_laplace` draws
    many conditional draws per theta point). With N draws in K groups of n_k, between-group variance
    s_b^2 and within-group s_w^2 (the unbalanced one-way analysis of variance estimates), the variance of
    the mean is s_b^2 sum(n_k^2) / N^2 + s_w^2 / N, and the effective size is (s_b^2 + s_w^2) over that.
    A function of theta alone has s_w^2 = 0 and gets N^2 / sum(n_k^2), at most K however many draws
    repeat each point; one group gives 1."""
    flat = x.reshape(-1, x.shape[2])
    _, group = np.unique(np.asarray(labels).reshape(-1), return_inverse=True)
    group = group.ravel()
    N, K = len(group), int(group.max()) + 1 if len(group) else 0
    if K <= 1:
        return np.ones(flat.shape[1])
    n_k = np.bincount(group, minlength=K).astype(float)
    sums = np.zeros((K, flat.shape[1]))
    np.add.at(sums, group, flat)
    means = sums / n_k[:, None]
    grand = flat.mean(axis=0)
    ssw = ((flat - means[group]) ** 2).sum(axis=0)
    ssb = (n_k[:, None] * (means - grand) ** 2).sum(axis=0)
    msw = ssw / (N - K) if N > K else np.zeros(flat.shape[1])
    n0 = (N - (n_k ** 2).sum() / N) / (K - 1)
    s_b = np.maximum(0.0, (ssb / (K - 1) - msw) / n0)
    var_mean = s_b * (n_k ** 2).sum() / N ** 2 + msw / N
    total = s_b + msw
    return np.where(var_mean > 0, total / np.where(var_mean > 0, var_mean, 1.0), float(N))


def diagnose(raw: Mapping[str, np.ndarray], exists: Mapping[str, np.ndarray], divergences: int,
             run_seconds: float, *, sampled: int | None = None, least: int | None = None,
             clusters: np.ndarray | None = None) -> dict:
    """The `diagnostics` member, from draws with their chain axis. `exists[name]` masks the parameters
    that exist; a column that is constant (a fixed unit, a term that is off, the diagonal of a
    correlation) is not checked. The R-hat and effective sample size checks name the parameter they come
    from as `worst`: the array and the position in it, as in `fitfile.DRAW_SHAPES` without the draw axis.

    `raw` holds the draws the checks describe: `fit_design` passes the saved draws. `sampled` is the number
    of draws the sampler made, which the share of divergent transitions is of (default: the draws in
    `raw`). With `least`, a fourth check `saved_draws` fails when `raw` holds fewer draws than that.

    `clusters[chains, draws]` labels draws that share a draw of the hyperparameters (the theta points of
    `engine_laplace`). Then each column's effective sample size is the smaller of the autocorrelation
    figure and `cluster_ess`, so repeating a theta point cannot raise it, and the `ess` check names the
    number of distinct labels as `theta_points`.

    The last check, `finite_draws`, counts the draws of parameters that exist that are not finite, and
    names the first such parameter as `worst`. R-hat cannot be computed on such a column, so it is left
    out of the R-hat and effective sample size checks and fails here instead."""
    rhats, esses, labels = [], [], []
    nonfinite, first_nonfinite = 0, None
    for name in CHECKED:
        if name in LATER and name not in raw:
            continue
        x = np.asarray(raw[name], dtype=float)
        flat = x.reshape(x.shape[0], x.shape[1], -1)
        active = np.broadcast_to(exists[name], x.shape[2:]).reshape(-1) if name in exists else np.ones(
            flat.shape[2], dtype=bool)
        finite = np.isfinite(flat).all(axis=(0, 1))
        broken = np.flatnonzero(active & ~finite)
        if len(broken):
            nonfinite += int((~np.isfinite(flat[:, :, broken])).sum())
            if first_nonfinite is None:
                first_nonfinite = f"{name}{[int(k) for k in np.unravel_index(broken[0], x.shape[2:])]}"
        keep = active & finite & (flat.std(axis=(0, 1)) > 1e-12)
        columns = np.flatnonzero(keep)
        for start in range(0, len(columns), BLOCK):
            block = flat[:, :, columns[start:start + BLOCK]]
            rhat, ess = split_rhat_ess(block)
            if clusters is not None:
                ess = np.minimum(ess, cluster_ess(block, clusters))
            rhats.append(rhat)
            esses.append(ess)
        if keep.any():
            labels += [f"{name}{[int(k) for k in np.unravel_index(n, x.shape[2:])]}" for n in np.flatnonzero(keep)]
    rhat_all = np.concatenate(rhats) if rhats else np.ones(0)
    ess_all = np.concatenate(esses) if esses else np.zeros(0)
    rhat_max = float(rhat_all.max()) if rhats else 1.0
    ess_min = float(ess_all.min()) if esses else 0.0
    worst_rhat = labels[int(rhat_all.argmax())] if labels else None
    worst_ess = labels[int(ess_all.argmin())] if labels else None
    saved = int(np.asarray(raw["mu"]).shape[0] * np.asarray(raw["mu"]).shape[1])
    limit = DIVERGENT_SHARE * (saved if sampled is None else int(sampled))
    checks = [{"name": "rhat", "value": rhat_max, "limit": RHAT_MAX, "ok": bool(rhat_max <= RHAT_MAX),
               "worst": worst_rhat},
              {"name": "ess", "value": ess_min, "limit": ESS_MIN, "ok": bool(ess_min >= ESS_MIN),
               "worst": worst_ess},
              {"name": "divergences", "value": int(divergences), "limit": limit, "ok": bool(divergences <= limit)}]
    if clusters is not None:
        checks[1]["theta_points"] = int(len(np.unique(np.asarray(clusters))))
    if least is not None:
        checks.append({"name": "saved_draws", "value": saved, "limit": int(least), "ok": bool(saved >= least)})
    checks.append({"name": "finite_draws", "value": nonfinite, "limit": 0, "ok": nonfinite == 0,
                   "worst": first_nonfinite})
    return {"converged": all(check["ok"] for check in checks), "rhat_max": rhat_max, "ess_min": ess_min,
            "divergences": int(divergences), "run_seconds": float(run_seconds), "checks": checks}


def existing(design: M.Design) -> dict[str, np.ndarray]:
    """Per draws array, where the parameter exists. Elsewhere the fit file holds NaN."""
    m = design.masks
    has_score, has_pair = m["has_score"], m["has_pair"]
    judge_pairs = has_pair.any(axis=1)
    J, D, N = design.data["J"], design.data["D"], design.data["F"]
    return {"bias": has_score, "sigma": has_score, "tau": has_score | has_pair, "halo_target": m["halo_on"],
            "halo_call": m["halo_on"], "family": np.broadcast_to(m["model_judge"][:, None, None], (J, N, D)),
            "sd_judge_input": has_score, "sigma_pair": has_pair, "position": judge_pairs, "tie_width": judge_pairs}


def check_keep_draws(keep_draws: int) -> None:
    """Refuse a `--keep-draws` that cannot carry the reported intervals (see the module text)."""
    if keep_draws < MIN_KEEP_DRAWS:
        raise C.ContractError("eval fit", "--keep-draws", f"{keep_draws} is below {MIN_KEEP_DRAWS}: the reported "
                              "90% intervals are read from the saved draws and need that many",
                              f"give {MIN_KEEP_DRAWS} or more (the default is 1000)", "bad_option")


def thin(raw: Mapping[str, np.ndarray], keep_draws: int = 1000) -> dict[str, np.ndarray]:
    """The draws that are saved, with their chain axis: at most `keep_draws` in all. Every chain keeps the
    same evenly spaced draws, so the saved draws are still chains and `diagnose` can describe them."""
    check_keep_draws(keep_draws)
    chains, draws = np.asarray(raw["mu"]).shape[:2]
    if chains * draws <= keep_draws:
        return {name: np.asarray(x) for name, x in raw.items()}
    picks = np.round(np.linspace(0, draws - 1, max(1, keep_draws // chains))).astype(int)
    return {name: np.asarray(x)[:, picks] for name, x in raw.items()}


def finish(design: M.Design, raw: Mapping[str, np.ndarray], keep_draws: int = 1000) -> dict[str, np.ndarray]:
    """Draws with a chain axis to the arrays of the fit file: thinned (`thin`), chains joined, NaN where absent."""
    exists = existing(design)
    raw = thin(raw, keep_draws)
    first = np.asarray(raw["mu"])
    total = first.shape[0] * first.shape[1]
    out = {}
    for name in F.DRAW_SHAPES:
        if name not in raw:
            continue
        x = np.asarray(raw[name], dtype=np.float64)
        x = x.reshape((total,) + x.shape[2:]).copy()
        if name == "halo_call":   # calls of a per_component judge are independent: the shared share is 0
            x[:, ~design.masks["panel"]] = 0.0
        if name == "sd_judge_input":
            x[:, ~design.masks["ji_on"]] = 0.0
        if name in exists:
            x[:, ~np.broadcast_to(exists[name], x.shape[1:])] = np.nan
        out[name] = x
    return out


def unpooled(design: M.Design, draws: Mapping[str, np.ndarray]) -> dict:
    """Per (run, dimension): calls per judge, and for a [0, 1] dimension the unpooled estimate, as the flow
    fit defines it: the readings less each judge's bias, weighted by 1 / noise^2, with no prior on quality.
    A cell whose judges' posterior means are not all known (draws a lost theta point left NaN) has none."""
    def mean(name: str) -> np.ndarray:
        """The posterior mean, NaN where any draw is NaN: a parameter that does not exist (NaN in every draw,
        and not read below), or draws an engine could not make."""
        return np.asarray(draws[name], dtype=float).mean(axis=0)

    bias, tau, sigma = mean("bias"), mean("tau"), mean("sigma")
    dim_ids = [dim["id"] for dim in design.dims]
    out: dict[tuple, dict] = {key: {"judges": dict(calls)} for key, calls in design.cell_calls.items()}
    for (r, d), rows in design.unit_values.items():
        weights, values, calls = [], [], 0
        for j, mean, n in rows:
            noise = float(tau[j, d] ** 2 + sigma[j, d] ** 2 / n)
            weights.append(1.0 / max(noise, 1e-12) if np.isfinite(noise) else np.nan)
            values.append(mean - bias[j, d])
            calls += n
        total = float(np.sum(weights))
        estimate = float(np.dot(weights, values) / total)
        out[(design.runs[r]["run"], dim_ids[d])]["unpooled"] = {
            "mean": estimate, "sd": float(np.sqrt(1.0 / total)), "n": int(calls)} if np.isfinite(estimate) else None
    return out


def _engine(name: str):
    if name not in ENGINES:
        raise C.ContractError("eval fit", f"--engine {name}", "not an engine", f"use one of {', '.join(ENGINES)}",
                              "bad_option")
    if name == "laplace":
        from . import engine_laplace as engine
    else:
        from . import engine_pymc as engine
    return engine


def fit_design(design: M.Design, *, seed: int = 0, draws: int | None = None, chains: int | None = None,
               tune: int | None = None, cores: int | None = None, keep_draws: int = 1000,
               inputs: dict | None = None, options: dict | None = None,
               engine: str = "laplace") -> tuple[dict, dict[str, np.ndarray]]:
    """Fit a design with `engine` and assemble the fit: `(every member of fit.json but draws, the draws)`."""
    name = engine
    engine = _engine(name)
    check_keep_draws(keep_draws)   # before the engine runs: nothing is sampled for a file that is refused
    chains = DEFAULT_CHAINS if chains is None else int(chains)
    if draws is None:   # the laplace engine makes as many draws as the file keeps
        draws = -(-int(keep_draws) // chains) if name == "laplace" else DEFAULT_DRAWS
    draws = int(draws)
    result = engine.sample(design.data, seed=seed, draws=draws, tune=tune, chains=chains, cores=cores)
    raw = result["draws"]
    first = np.asarray(raw["mu"])
    kept = thin(raw, keep_draws)   # the diagnostics describe these draws, the ones the file holds
    kept = U.for_design(design, kept)   # in the reported unit, as the file holds them, with the `unit` draws
    checked = {**existing(design), "halo_call": design.masks["panel"]}   # elsewhere it is 0 by definition
    clusters = None
    if result.get("theta_point") is not None:   # draws that share a theta point: thinned with the draws
        clusters = thin({"mu": first, "theta_point": np.asarray(result["theta_point"])}, keep_draws)["theta_point"]
    diagnostics = diagnose(kept, checked, result["divergences"], result["run_seconds"],
                           sampled=first.shape[0] * first.shape[1], least=MIN_KEEP_DRAWS, clusters=clusters)
    extra: dict = {}
    if name == "laplace":
        own = [dict(check) for check in result["checks"]]
        diagnostics["checks"] = diagnostics["checks"] + own + [
            {"name": "boundary", "value": len(result["boundary"]), "limit": None, "ok": True,
             "at": list(result["boundary"]), "unchecked": list(result.get("boundary_unchecked", [])),
             "note": "sds the data cannot tell from 0; not counted in converged"}]
        diagnostics["converged"] = bool(diagnostics["converged"] and all(check["ok"] for check in own))
        extra = {"engine": name, "approximate_draws": True, "theta_points": int(result["theta_points"])}
    full_options = {**design.options, "draws": draws, "tune": draws if tune is None else int(tune),
                    "chains": chains, "keep_draws": int(keep_draws), **extra, **(options or {})}
    final = finish(design, kept, keep_draws)
    meta = F.assemble(rubric=design.rubric, judges=design.judges, runs=design.runs, draws=final,
                      terms=design.terms, anchor=design.anchor, diagnostics=diagnostics, inputs=inputs,
                      options=full_options, engine={"name": engine.NAME, "version": result["version"]}, seed=seed,
                      components=design.components, counts=design.counts, judge_counts=design.judge_counts,
                      readings=unpooled(design, final), notes=design.notes, relative=design.relative,
                      units=U.records(design.dims, design.relative, unit_judges(design), final["unit"]))
    return meta, final


def unit_judges(design: M.Design) -> list[list[str]]:
    """Per dimension, the judges whose noise is its unit: the engine's `sigma_w` on a `binary` dimension
    with readings, `pair_w` on a pairs-only one, none elsewhere."""
    data, ids = design.data, design.index["judges"]
    by_sigma, by_pair = U.unit_judges(data["sigma_w"], ids), U.unit_judges(data["pair_w"], ids)
    return [by_pair[d] if data["pairs_only"][d] else by_sigma[d] if data["sigma_fixed"][d] else []
            for d in range(data["D"])]


def _positive(value: Any, option: str, least: int = 1) -> None:
    if value is not None and value < least:
        raise C.ContractError("eval fit", option, f"{value} is below {least}", f"give {least} or more", "bad_option")


def run(args: argparse.Namespace) -> int:
    """`eval fit`."""
    name = getattr(args, "engine", "laplace") or "laplace"
    engine = _engine(name)
    _positive(args.draws, "--draws", 20)
    _positive(args.chains, "--chains")
    if args.keep_draws is not None:
        check_keep_draws(args.keep_draws)
    rubric = C.read_document(args.rubric, C.SCHEMA_RUBRIC)
    judges = C.read_document(args.judges, C.SCHEMA_JUDGES)
    study = C.read_study(args.study)
    design = M.build(study, rubric, judges, components=args.components, structure=args.structure, halo=args.halo,
                     cuts=args.cuts, terms=args.terms, allow_simulated=args.allow_simulated)
    lines = M.report_lines(design)
    if args.check_only:
        if args.json:
            emit_json(OUTPUT_SCHEMA, {"checked_only": True, "fit": None, **M.report(design)})
        else:
            print("\n".join(lines))
        return EXIT_OK
    if not engine.available():
        print(engine.INSTALL, file=sys.stderr)
        return EXIT_USER
    print("\n".join(lines), file=sys.stderr if args.json else sys.stdout, flush=True)
    out = Path(args.out) if args.out else Path(args.study) / "fit.json"
    inputs = C.input_digests({**study.files(), "rubric": args.rubric, "judges": args.judges})
    meta, draws = fit_design(design, seed=args.seed, draws=args.draws, chains=args.chains,
                             keep_draws=args.keep_draws, inputs=inputs,
                             options={"allow_simulated": bool(args.allow_simulated)}, engine=name)
    path = F.write_fit(out, meta, draws)
    diagnostics = meta["diagnostics"]
    if args.json:
        emit_json(OUTPUT_SCHEMA, {"checked_only": False, "fit": str(path), "draws": str(F.draws_path(path)),
                                  "diagnostics": diagnostics, **M.report(design)})
    else:
        print(f"fit: {path} ({next(iter(draws.values())).shape[0]} draws in {F.draws_path(path).name})")
        print(f"converged: {'yes' if diagnostics['converged'] else 'no'} (R-hat {diagnostics['rhat_max']:.3f}, "
              f"effective sample size {diagnostics['ess_min']:.0f}, {diagnostics['divergences']} divergences, "
              f"{diagnostics['run_seconds']:.0f} s)")
        if not diagnostics["converged"]:
            failed = ", ".join(check["name"] for check in diagnostics["checks"] if not check["ok"])
            print(f"the fit did not converge (failed: {failed}): later commands refuse it without "
                  "--allow-unconverged; try more --draws")
    return EXIT_OK
