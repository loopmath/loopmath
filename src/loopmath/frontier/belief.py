"""What `adaptive-blocks` believes: the package's own success and cost models, held apart and read for planning.

Success model (`task-laplace`): `TaskPosterior` (2PL per task, learned effort steps, Laplace over abilities and
task difficulties) with an inert cost head, so that it stands alone. Read as:

  p()        the posterior mean pass chance of every pair: expit integrated over the Laplace Gaussian of the pair's
             logit (Gauss-Hermite, 32 nodes). Deterministic.
  q()        p() averaged with the task weights.
  normal()   mu = q(); Sigma = J Cz J', Cz the Laplace covariance of (ability, difficulty), J the expected slope of
             q: J[s, s] = sum_t w_t a_t E[p_st (1 - p_st)], J[s, S + t] = -w_t a_t E[p_st (1 - p_st)].
  lookahead  the Gaussian update of (ability, difficulty) for planned runs, read through the same J. A run of
             (s, t) is the linear observation y = E[p] + a_t E[p(1-p)] (d - E d) + e, d = ability - difficulty,
             Var(e) = E[p](1 - E[p]) - (a_t E[p(1-p)])^2 Var(d), so one run has the predictive variance p(1-p).

Scores. A run's outcome is a pass or fail, or a score from 0 to 1. Around its mean p a score has the variance p(1-p) of
a pass or fail run times a dispersion of 4 (spread + sd^2), where sd is its own and `run_spreads` learns the spread of a
run of each setting from the residuals. So it counts as `run_weight` = 1 / dispersion pass or fail runs. A pass or fail
run counts as one, and everything above then holds to the bit. The lookaheads take the next run of setting s for one
that counts as `worth[s]`, and as one where no `worth` is set: Var(e) is larger by E[p(1-p)] (1 / worth - 1).

Stated priors on quality (`stated`) are in the success posterior: see `TaskPosterior`.

Cost model (`frontier-separate`): `FrontierCost` from `commands.frontier_cost`, fed and refitted apart from the
success model. c() is the posterior expected mean cost per run; c_interval is exact for the lognormal mean.

Schedule. Each run is added and the success posterior fitted at once. At the end of a block: if `refit_every` or
more runs came in since the last full refit, a full refit (effort-step spreads, 2PL slopes and tau, cost widths);
the cost head is fitted; the misfit monitor closes its epoch. `refit()` is the same full refit on demand; `report`
calls it on a copy, so a report never changes what `next` does.

Ported from the design study behind `adaptive-blocks` (its success and cost heads and its refit schedule),
arithmetic unchanged.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from .misfit import Monitor
from .model import TaskPosterior

GH_NODES = 32
_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(GH_NODES)
_GH_W = _GH_W / _GH_W.sum()
REFIT_EVERY = 20
RUN_VARIANCE = 0.25  # the variance of a pass or fail run at a half, the largest a score can have
SPREAD_START = 1 / 12  # the spread of a run before its residuals are seen: that of a score anywhere from 0 to 1 ...
SPREAD_RUNS = 1.0  # ... and how many runs say so
SD_SQUARED = 1e154  # about the largest sd whose square is not too large for a float


def run_weight(sd, spread=RUN_VARIANCE):
    """How many pass or fail runs a score is worth: its sd is `sd`, and `spread` is the variance of a run around its
    mean where the mean is a half. With the spread of a pass or fail run and no sd that is exactly 1. A sd whose square
    is too large for a float is worth next to nothing."""
    if np.ndim(sd) == 0 and sd > SD_SQUARED:
        return RUN_VARIANCE / sd / sd
    return RUN_VARIANCE / (spread + sd ** 2)


class InertCost:
    """A cost head that learns nothing, so that TaskPosterior stands alone as a success model."""

    def __init__(self, S: int):
        self.S = S
        self.mc, self.Sc, self.sig2 = np.zeros(S), np.eye(S), np.ones(S)

    def add(self, s, usd):
        pass

    def fit(self):
        pass

    def refit(self):
        return None

    def per_run(self):
        return np.ones(self.S)

    def sample_mean(self, K, rng):
        raise NotImplementedError("the success model has no cost")


class AdaptiveBelief:
    """The success posterior `post`, the cost head `cost` and the misfit `monitor`, fed run by run."""

    worth = None  # (S,): as how many pass or fail runs the lookaheads count the next run of each setting

    def __init__(self, prior, weights, cost, models, *, tau: float = 1.5, refit_every: int = REFIT_EVERY, stated=()):
        W = np.asarray(weights, float)
        S, T = W.shape
        self.post = TaskPosterior(prior, W, tau=tau, cost=InertCost(S), stated=stated)
        self.cost = cost
        self.monitor = Monitor(list(models), T)
        self.refit_every = int(refit_every)
        self.n = np.zeros((S, T), dtype=int)
        self.n_runs = 0
        self.last_full = 0
        self.refits = []
        self._cache = {}

    @property
    def S(self):
        return self.post.S_

    @property
    def T(self):
        return self.post.T

    # ---- feeding

    def add(self, s, t, y, usd, probe=None, weight=1.0):
        """One recorded run, with its score y from 0 to 1. usd=None: the run says nothing about cost. weight: how many
        pass or fail runs the score is worth; `n` counts it as one run all the same. probe=p_pred for a run whose task
        was drawn at equal chance: the monitor scores it."""
        s, t, y = int(s), int(t), float(y)
        if not 0.0 <= y <= 1.0:
            raise ValueError("the score of a run is from 0 to 1")
        if probe is not None:
            self.monitor.probe(s, t, y, probe)
        self.post.add(s, y, 1.0, t, weight)
        self.post.fit()
        if usd is not None:
            self.cost.add(s, float(usd))
        self.n[s, t] += 1
        self.n_runs += 1
        self._cache = {}

    def block_end(self):
        """A block has run to its end: refit everything if due, fit the cost head, close the misfit epoch."""
        if self.n_runs - self.last_full >= self.refit_every:
            self.refit()
        self.cost.fit()
        self.monitor.tick()

    def refit(self):
        """Full refit of both models from every run taken in; nothing to do without new runs."""
        if self.n_runs == self.last_full:                      # no run since the last refit (or none at all)
            return
        post, before = self.post, self.post.n_full
        out = dict(draws=self.n_runs, steps=post.refit_steps(), tasks=post.refit(min_runs=0))
        if post.n_full == before:
            post._ready = False
            post.fit()
        self.cost.fit()
        out["c"] = self.cost.refit()
        self.cost.fit()
        self.refits.append(out)
        self.last_full = self.n_runs
        self._cache = {}

    def run_spreads(self, s, t, y, sd, spread):
        """The spread of a run of each setting, from the residuals of the runs taken in (arrays): their settings, tasks,
        scores and the sds of these, and by setting the spread they were weighed with.

        A spread that is too small makes a wrong verdict, and one that is too large only costs runs. So a setting has
        the spread its own runs show (with the one that all runs show together, as one run more), and never less than
        that of all. Each is the mean of a variance that is not known: the sum of squares by two degrees of freedom
        fewer. With too few runs for that it is the largest there is.

        Each residual counts for the share of it that the fit has not taken up, and a score with a large sd for little:
        it says little of the spread, and a wrong sd would say much."""
        post, j, weight = self.post, self.S + t, run_weight(sd, spread[s])
        p = post._p(post.z)[s, t]
        var = np.maximum(p * (1 - p), 1e-9)
        taken = weight * var * post.a[t] ** 2 * (post.Cz[s, s] + post.Cz[j, j] - 2 * post.Cz[s, j])
        left = 1 - np.minimum(taken, 1.0)
        over = (y - p) ** 2 / (4 * var) - left * sd ** 2
        part = weight * spread[s]  # of the variance of a score, the part that is the spread of a run (times 4)

        def shown(runs, start):
            says = (part[runs] / part[runs].max(initial=1e-300)) ** 2
            seen = start * SPREAD_RUNS + max(np.sum(says * over[runs]), 0.0)
            freedom = SPREAD_RUNS + np.sum(says * left[runs]) - 2
            return seen / max(freedom, seen / RUN_VARIANCE)

        shared = shown(s >= 0, SPREAD_START)
        return np.maximum([shown(s == i, shared) for i in range(self.S)], shared)

    # ---- reading the success model

    def _mom(self):
        """Per pair: E[p], E[p(1-p)] and the variance of d = ability - difficulty, under the Laplace Gaussian."""
        if "mom" not in self._cache:
            post = self.post
            S = post.S_
            z, a, Cz = post.z, post.a, post.Cz
            dg = np.diag(Cz)
            vd = np.maximum(dg[:S, None] + dg[None, S:] - 2 * Cz[:S, S:], 0.0)
            m = a[None, :] * (z[:S, None] - z[None, S:])
            e = m[:, :, None] + (np.abs(a)[None, :] * np.sqrt(vd))[:, :, None] * _GH_X
            p = 1 / (1 + np.exp(-e))
            self._cache["mom"] = (p @ _GH_W, (p * (1 - p)) @ _GH_W, vd)
        return self._cache["mom"]

    def _lin_at(self, W):
        """J Cz (S, S + T) and Sigma = J Cz J' (S, S), with the task weights W (S, T)."""
        post = self.post
        S = post.S_
        _, beta, _ = self._mom()
        d = W * beta * post.a[None, :]
        J = np.zeros((S, S + post.T))
        J[np.arange(S), np.arange(S)] = d.sum(1)
        J[:, S:] = -d
        G = J @ post.Cz
        Sig = G @ J.T
        return G, (Sig + Sig.T) / 2

    def _lin(self):
        if "lin" not in self._cache:
            self._cache["lin"] = self._lin_at(self.post.W)
        return self._cache["lin"]

    def p(self):
        return self._mom()[0]

    def p_sd(self):
        """The sd of every pair's p, through the same slope as `normal`."""
        _, beta, vd = self._mom()
        return np.abs(beta * self.post.a[None, :]) * np.sqrt(vd)

    def q(self, W=None):
        """Read with the belief's own task weights, or with others (S, T)."""
        return ((self.post.W if W is None else W) * self._mom()[0]).sum(1)

    def normal(self, W=None):
        return self.q(W), (self._lin() if W is None else self._lin_at(W))[1].copy()

    def q_sd(self):
        return np.sqrt(np.maximum(np.diag(self._lin()[1]), 0.0))

    def _information(self, s, t, count=1):
        """What the planned runs of the pairs (s, t) say about their d, as a precision. `s` may be one setting."""
        pbar, beta, vd = self._mom()
        slope = beta[s, t] * self.post.a[t]                    # d E[y] / d d, the expected slope
        resid = pbar[s, t] * (1 - pbar[s, t]) - slope ** 2 * vd[s, t]
        if self.worth is not None:
            resid = resid + beta[s, t] * (1 / self.worth[s] - 1)
        return count * slope ** 2 / np.maximum(resid, 1e-300)

    def lookahead(self, s, tasks):
        """(shift (S,), var_after (S,)) for one run of setting s on each of `tasks` (repeats allowed)."""
        post = self.post
        S = post.S_
        s = int(s)
        G, Sig = self._lin()
        var = np.diag(Sig).copy()
        tt, cnt = np.unique(np.asarray(tasks, dtype=int), return_counts=True)
        w = self._information(s, tt, cnt)                      # information of the planned runs on d_t
        keep = w > 1e-14
        if not keep.any():
            return np.zeros(S), var
        tt, w = tt[keep], w[keep]
        Cz = post.Cz
        X = G[:, [s]] - G[:, S + tt]                           # J Cz U, U the columns e_s - e_(S+t)
        UCU = Cz[s, s] - Cz[s, S + tt][None, :] - Cz[S + tt, s][:, None] + Cz[np.ix_(S + tt, S + tt)]
        Y = np.linalg.solve(UCU + np.diag(1.0 / w), X.T)       # (m, S)
        col = X @ Y[:, s]                                      # D[:, s], D = Sigma - Sigma_after
        dss = float(col[s])
        shift = col / np.sqrt(dss) if dss > 0 else np.zeros(S)
        return shift, np.maximum(var - np.einsum("sm,ms->s", X, Y), 0.0)

    def lookahead_pairs(self, s, tasks):
        """(shift (n, S), var_after (n, S)): row i is lookahead(s, [tasks[i]]), all rows in one pass."""
        post = self.post
        S = post.S_
        s = int(s)
        tasks = np.asarray(tasks, dtype=int)
        G, Sig = self._lin()
        var = np.diag(Sig)
        if not len(tasks):
            return np.zeros((0, S)), np.zeros((0, S))
        w = self._information(s, tasks)
        keep = w > 1e-14
        Cz = post.Cz
        X = G[:, [s]] - G[:, S + tasks]                        # (S, n)
        ucu = Cz[s, s] - Cz[s, S + tasks] - Cz[S + tasks, s] + Cz[S + tasks, S + tasks]
        with np.errstate(divide="ignore"):
            Y = np.where(keep, X / (ucu + 1.0 / w), 0.0)       # (S, n)
        dss = X[s] * Y[s]
        ok = keep & (dss > 0)
        shift = np.where(ok, X * Y[s] / np.sqrt(np.where(ok, dss, 1.0)), 0.0)
        return shift.T.copy(), np.maximum(var[:, None] - X * Y, 0.0).T.copy()

    def lookahead_block(self, pairs):
        """Sigma (S, S) after one run on every pair (s, t), all together (repeats allowed)."""
        post = self.post
        S = post.S_
        G, Sig = self._lin()
        at, count = np.unique(np.asarray(pairs, dtype=int).reshape(-1, 2), axis=0, return_counts=True)
        w = self._information(at[:, 0], at[:, 1], count)
        keep = w > 1e-14
        if not keep.any():
            return Sig.copy()
        s, t, w = at[keep, 0], S + at[keep, 1], w[keep]
        Cz = post.Cz
        X = G[:, s] - G[:, t]                                  # J Cz U, U the columns e_s - e_(S+t)
        UCU = Cz[np.ix_(s, s)] - Cz[np.ix_(s, t)] - Cz[np.ix_(t, s)] + Cz[np.ix_(t, t)]
        out = Sig - X @ np.linalg.solve(UCU + np.diag(1.0 / w), X.T)
        return (out + out.T) / 2

    def misfit(self):
        return self.monitor.misfit()

    # ---- reading the cost model

    def c(self):
        return np.asarray(self.cost.per_run(), float)

    def c_pair(self):
        return np.repeat(self.c()[:, None], self.T, axis=1)

    def c_interval(self, level):
        """Equal-tailed interval of each setting's mean cost per run (exact for the lognormal mean)."""
        h = self.cost
        z = norm.ppf(0.5 + level / 2)
        sd = np.sqrt(np.maximum(np.diag(h.Sc), 0.0))
        return np.exp(h.mc - z * sd + h.sig2 / 2), np.exp(h.mc + z * sd + h.sig2 / 2)

    def p_fit(self, B):
        """(J, S): the chance that each setting's mean cost per run is at most each budget in B."""
        h = self.cost
        sd = np.sqrt(np.maximum(np.diag(h.Sc), 0.0))
        x = (np.log(np.asarray(B, float))[:, None] - h.sig2[None, :] / 2 - h.mc[None, :])
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(sd > 0, norm.cdf(x / np.where(sd > 0, sd, 1.0)), (x >= 0).astype(float))

    def worlds(self, W=None):
        """A TaskPosterior view whose cost is the cost head, for the shipped sampling and check code. With other task
        weights W (S, T), `sample_latent` reads quality under those."""
        view = object.__new__(TaskPosterior)
        view.__dict__.update(self.post.__dict__)
        if W is not None:
            view.W = W
        view.cost = self.cost
        view.mc, view.Sc, view.sig2 = self.cost.mc, self.cost.Sc, self.cost.sig2
        view._Lq = view._Lc = view._Lz = None
        return view
