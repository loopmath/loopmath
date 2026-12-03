"""The math of strategy adaptive-blocks: its blocks, its value, its prices, its task rules, its refits and the misfit
monitor. Moved from `tests/frontier/test_frontier_blocks.py` with the assertions as they were; the input is a belief
made here, where it was a frontier in a store."""

from importlib.resources import files
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from loopmath.frontier import blocks, value
from loopmath.frontier.belief import AdaptiveBelief
from loopmath.frontier.cost import FrontierCost
from loopmath.frontier.misfit import Monitor
from loopmath.frontier.model import ModelConfig, build_prior, family
from loopmath.frontier.strategy import STRATEGIES, StrategyConfig

MODELS, EFFORTS = ("claude-opus-4-7", "claude-haiku-5-5", "fake-1"), np.array([2, 0, 2])
PRICES = np.array([3.0, 0.4, 1.0])  # dollars of a run, before any is seen


def cost_head():
    """A cost for each setting from a price of its own, with one level that all of them share."""
    E = (EFFORTS[:, None] >= np.arange(1, 5)).astype(float)
    return FrontierCost(PRICES, components={"level": np.full((3, 3), 0.25), "transfer": np.eye(3) * 0.36,
                                                    "setting": np.eye(3) * 0.09, "steps": E @ E.T * 0.04})


class Frontier:
    """Three settings on some tasks, with a belief and a policy."""

    def __init__(self, n_tasks=12, budget=300.0, policy=None):
        source = pd.read_csv(str(files("loopmath.frontier") / "tb_prior.csv"), dtype={"bench": str},
                             float_precision="round_trip")
        pool = SimpleNamespace(S=3, model=list(MODELS), fam=[family(m) for m in MODELS], effort=EFFORTS)
        self.settings = dict(blocks.POLICY_DEFAULTS, **(policy or {}))
        self.belief = AdaptiveBelief(build_prior(pool, source, ModelConfig(effort_prior="learned")),
                                     np.ones((3, n_tasks)), cost_head(), list(MODELS), tau=1.5,
                                     refit_every=self.settings["refit_every"])
        grid = blocks.budget_grid(*blocks.RUN_BUDGETS)
        self.policy = STRATEGIES["adaptive-blocks"](StrategyConfig(0, np.zeros(0), {}, 0,
                                                                   policy=dict(self.settings, run_budgets=grid)))
        self.counts, self.budget, self.spend = np.zeros((3, n_tasks), int), budget, 0.0
        self.explore, self.drawn = np.random.default_rng([5, 29]), {}

    def tasks(self, s):
        return self.drawn.setdefault(s, np.random.default_rng([5, 19, s]))

    def ask(self):
        """The next block, cut before the first run that the budget does not hold."""
        remaining, costs = np.full(self.counts.shape, blocks.UNLIMITED), self.belief.c()
        p, spend, out = self.belief.p(), self.spend, []
        for a in self.policy.decide(self.belief, remaining, dict(explore=self.explore, tasks=self.tasks)):
            spend += costs[a["s"]]
            if spend > self.budget:
                break
            out.append(dict(a, setting=a["s"], task=a["t"], p_pred=float(p[a["s"], a["t"]])))
        return out

    def run(self, n):
        out = []
        for _ in range(n):
            trials = self.ask()
            out.append(trials)
            for t in trials:
                s, u = t["setting"], t["task"]
                passed, usd = int((3 * s + u + self.counts[s, u]) % 4 != 0), 0.5 + s + 0.05 * u
                self.belief.add(s, u, passed, usd, t["p_pred"] if t["explore"] else None)
                self.counts[s, u] += 1
                self.spend += usd
            self.belief.block_end()
        return out


# ---- blocks of 1, 8 and 64 runs

def test_candidates_are_single_runs_and_blocks_of_8_and_64():
    frontier = Frontier(n_tasks=70, budget=5000.0)
    belief, policy = frontier.belief, frontier.policy
    remaining = policy.open_runs(belief, np.full((3, 70), blocks.UNLIMITED))
    c_elig, cost = policy.prices(belief)
    cand = [np.flatnonzero(remaining[s] > 0) for s in range(3)]
    gains, own, mu, var = policy._pair_table(belief, cand, c_elig)
    assert np.isfinite(gains).all()                      # every open pair is a single-run candidate
    table = policy._block_table(belief, remaining, np.zeros(3, bool), own, cost, c_elig, mu, var)
    assert sorted((s, len(tasks)) for s, tasks, _, _ in table) == [(s, L) for s in range(3) for L in (8, 64)]
    lengths = {len(trials) for trials in frontier.run(14)}
    assert 1 in lengths and lengths & {8, 64}            # both kinds are bought on this frontier


# ---- the fixed tie order


@pytest.mark.parametrize("ranked", [False, True], ids=["chosen", "balanced"])
def test_near_best_scores_use_cost_setting_length_and_task_or_kind(ranked):
    cost = np.array([2., 1., 1., 1., 1.])
    keys = (np.array([0, 1, 0, 0, 0]), np.array([1, 1, 8, 1, 1]), np.array([0, 0, 0, 2, 1]))

    def choice(gains):
        return blocks.choose_ranked(gains, cost, *keys) if ranked else blocks.choose_flat(gains, cost, keys)

    for scale in (1e-18, 1.0, 1e12):
        score = scale * np.array([1.0 + 1e-14, 1, 1, 1, 1])
        assert choice(cost * score) == (4, "positive")
        score[0] = scale * (1.0 + 2e-9)
        assert choice(cost * score) == (0, "positive")
        assert choice(-scale * np.array([1.0 - 1e-14, 1, 1, 1, 1])) == (4, "nonpositive")
    assert choice(np.full(5, -np.inf)) == (4, "nonpositive")
    assert choice(np.array([np.nan, -2., -2., -2., -2.])) == (4, "nonpositive")


def test_last_bit_noise_at_the_eight_task_boundary():
    policy = blocks.AdaptiveBlocks([2.0], [1.0])
    belief = SimpleNamespace(lookahead=lambda s, tasks: ([0.1], [0.03]))
    remaining, cost = np.ones((1, 9), int), np.ones((1, 9))

    def first_eight(jitter):
        own = cost.copy()  # equal variance reduction per dollar on all nine tasks
        own[:, 8] *= 1 + jitter
        rows = policy._block_table(belief, remaining, [False], own, cost, [1.0], np.array([0.5]), np.array([0.04]))
        return rows[0][1].tolist()

    assert first_eight(1e-14) == first_eight(-1e-14) == list(range(8))
    assert first_eight(1e-6) == [8, *range(7)]


# ---- no penalty in the value that chooses runs

def test_the_choosing_value_has_no_penalty():
    assert Frontier().policy.kappa == 0.0
    g = np.random.default_rng(3)
    S, N = 5, 7
    mu, var = g.uniform(0.2, 0.8, S), g.uniform(0.001, 0.02, S)
    shifts, var_after = g.normal(0, 0.05, (N, S)), var * g.uniform(0.5, 1.0, (N, S))
    c_hat, B = g.uniform(0.1, 3.0, S), np.geomspace(0.05, 5.0, 12)
    w = np.ones(12) / 12
    fast = value.gain_pairs(mu, var, shifts, var_after, c_hat, B, w)
    slow = [value.gain_exact_slow(mu, var, shifts[n], var_after[n], c_hat, B, w) for n in range(N)]
    np.testing.assert_allclose(fast, slow, rtol=1e-12, atol=1e-15)
    penalized = value.gain_pairs(mu, var, shifts, var_after, c_hat, B, w, kappa=1.0)
    assert not np.allclose(fast, penalized)


# ---- an optimistic price

def test_eligibility_uses_the_20th_percentile_and_cost_the_median():
    frontier = Frontier()
    frontier.run(3)
    belief = frontier.belief
    c_elig, cost = frontier.policy.prices(belief)
    fits = [belief.p_fit([c])[0, s] for s, c in enumerate(c_elig)]
    np.testing.assert_allclose(fits, 0.2, rtol=1e-9)     # P(mean cost per run <= c_elig) = q0
    h = belief.cost
    median = np.exp(h.mc + h.sig2 / 2)                   # the median of the belief about the mean cost per run
    np.testing.assert_allclose(cost[:, 0], median, rtol=1e-12)
    assert (c_elig < median).all() and (median < belief.c()).all()


# ---- the task rule as a parameter

def test_balanced_task_rule_keeps_tasks_level_and_probes_every_run():
    frontier = Frontier(n_tasks=10, budget=200.0, policy={"tasks": "balanced"})
    made = 0
    for _ in range(8):
        trials, = frontier.run(1)
        assert all(t["explore"] and t["why"]["rule"] == "balanced" for t in trials)
        assert all(t["p_task"] == pytest.approx(1.0 / t["support"]) for t in trials)
        counts = frontier.counts
        assert (counts.max(1) - counts.min(1) <= 1).all()
        made += len(trials)
    assert frontier.belief.misfit()["n"] == made          # the monitor scored every run


# ---- the misfit monitor

def test_misfit_monitor_flags_a_setting_the_model_misses_and_only_at_epoch_ends():
    mon = Monitor(["m-a", "m-b"], 6)
    g = np.random.default_rng(0)
    for _ in range(30):
        for _ in range(8):
            t = int(g.integers(6))
            mon.probe(0, t, int(g.random() < 0.9), 0.4)  # setting 0 passes far more often than predicted
            mon.probe(1, t, int(g.random() < 0.4), 0.4)
        before = mon.misfit()
        mon.tick()
    out = mon.misfit()
    assert out["flag"] and out["flag_s"] == [True, False] and out["s"] == 0 and out["p"] < 0.05
    assert before["n_open"] == 16 and out["n_open"] == 0 and out["epochs"] == 30
    with pytest.raises(ValueError):
        mon.probe(0, 0, 1, 1.5)


def test_adaptive_belief_refits_on_the_runner_schedule():
    belief = Frontier().belief
    assert isinstance(belief, AdaptiveBelief)
    for i in range(19):
        belief.add(i % 3, i % 12, i % 2, 1.0)
    belief.block_end()
    assert belief.last_full == 0 and not belief.refits   # fewer than 20 runs since the last refit
    belief.add(0, 0, 1, 1.0)
    belief.block_end()
    assert belief.last_full == 20 and len(belief.refits) == 1
