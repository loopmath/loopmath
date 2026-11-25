"""Candidates with parts: what the prior reads of them, what the engine finds, and what it says of each part."""

import math
from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from engine_worlds import planted, with_columns

from loopmath.contracts import builders
from loopmath.contracts.builders import Arm
from loopmath.contracts.fakes import FakeEngine
from loopmath.contracts.state import RunRow
from loopmath.contracts.testing import EngineThinContract, a_truth
from loopmath.engines import parts
from loopmath.engines.frontier import FrontierEngine
from loopmath.frontier.model import N_EFFORT, step_prior

SEEDS = 50
RMS, BIAS, COVER = 1.25, 0.5, 0.12  # as in `test_engines_recovery.py`, in the engine's own sds
WITHIN = 0.10  # `lookahead_block` against the exact engine: the fall of a variance, by that share


def designed(arms, tasks=12, shifts=None, **plan):
    """An experiment whose candidates all have parts, its design with columns, and its rows. The first is the base."""
    arms = {n: replace(a, base=i == 0) for i, (n, a) in enumerate(arms.items())}
    experiment, design, rows = planted(arms, shifts or {f"t{i:02d}": 0.0 for i in range(tasks)}, **plan)
    base = next(iter(arms))
    return experiment, with_columns(design, base, {n: {**arms[base].parts, **a.parts} for n, a in arms.items()}), rows


def filled(experiment, design, rows, statements=()):
    engine = FrontierEngine(experiment, design, statements, None)
    engine.add(rows)
    return engine


def read(arms, columns=True):
    experiment, design, _ = designed(arms, 2, blocks=1) if columns else \
        planted({n: replace(a, base=i == 0) for i, (n, a) in enumerate(arms.items())}, {"t1": 0.0}, blocks=1)
    return parts.read(design, experiment, list(dict.fromkeys(design.keys.values())))


# What the prior reads.


def test_a_grid_of_models_and_efforts_has_no_column_of_its_own():
    terms = read({f"{m}{e}": Arm(0.5, 1.0, {"model": m, "effort": e})
                  for m in ("claude-opus-5", "gpt-6-sol", "mine") for e in ("low", "default", "max")})
    assert terms.columns.shape == (9, 0) and terms.named == [True] * 9 and terms.unused == []
    assert terms.models[0::3] == ["claude-opus-5", "gpt-6-sol", "mine"] and terms.effort[:3].tolist() == [0, 2, 4]


def test_other_parts_and_interactions_have_columns():
    """With a prompt beside them, two models and two efforts meet in two keys each, and each meeting has a column."""
    arms = {f"{m}-{e}-{p}": Arm(0.5, 1.0, {"model": m, "effort": e, "prompt": p})
            for m, e, p in product(("a", "b"), ("low", "high"), ("v1", "v2"))}
    _, design, _ = designed(arms, 2, blocks=1)
    assert design.columns == ("model=b", "effort=high", "prompt=v2", "model=b & effort=high", "model=b & prompt=v2",
                              "effort=high & prompt=v2")
    assert read(arms).columns.T.tolist() == [list(design.rows[k][j] for k in design.listed) for j in (2, 3, 4, 5)]


def test_an_effort_the_prior_does_not_know_is_a_column():
    terms = read({"a": Arm(0.5, 1.0, {"model": "m", "effort": "low"}),
                  "b": Arm(0.5, 1.0, {"model": "m", "effort": "very"})})
    assert terms.columns.T.tolist() == [[0.0, 1.0]] and terms.effort.tolist() == [0, 2]


@pytest.mark.parametrize("values", [(False, True), (1, 2), ("slow", "fast"), (None, 0.5), (["a"], ["b"])])
def test_an_effort_that_is_no_word_the_prior_knows_keeps_its_column_beside_a_model(values):
    """Both parts change together here, so the column of the effort marks what the one of the model does."""
    terms = read({"a": Arm(0.5, 1.0, {"model": "m1", "effort": values[0]}),
                  "b": Arm(0.5, 1.0, {"model": "m2", "effort": values[1]})}, columns=False)
    assert terms.columns.shape == (2, 0)
    experiment, design, _ = planted({"a": Arm(0.5, 1.0, {"model": "m1", "effort": values[0]}, base=True),
                                     "b": Arm(0.5, 1.0, {"model": "m2", "effort": values[1]})}, {"t1": 0.0}, blocks=1)
    for columns in (("model=m2", "effort=x"), ("model=m2",), ("model=m2 + effort=x",)):
        rows = {"a": (0.0,) * len(columns), "b": (1.0,) * len(columns)}
        terms = parts.read(replace(design, columns=columns, rows=rows), experiment, ["a", "b"])
        assert terms.columns.T.tolist() == [[0.0, 1.0]]  # one term, whatever the designer put it in
    plain = replace(design, columns=("effort=high",), rows={"a": (0.0,), "b": (1.0,)},
                    parts={"a": {"model": "m1", "effort": "low"}, "b": {"model": "m1", "effort": "high"}})
    assert parts.read(plain, experiment, ["a", "b"]).columns.shape == (2, 0)  # and a known word keeps to the tuned term


@pytest.mark.parametrize("columns", [("model=m2", "prompt=v2"), ("model=m2 + prompt=v2",)])
def test_a_part_that_moves_with_the_model_keeps_its_column(columns):
    arms = {"a": Arm(0.5, 1.0, {"model": "m1", "prompt": "v1"}, base=True), "b": Arm(0.5, 1.0, {"model": "m2", "prompt": "v2"})}
    experiment, design, _ = planted(arms, {"t1": 0.0}, blocks=1)
    design = replace(design, columns=columns, rows={"a": (0.0,) * len(columns), "b": (1.0,) * len(columns)})
    terms = parts.read(design, experiment, ["a", "b"])
    assert terms.columns.T.tolist() == [[0.0, 1.0]]
    alone = parts.read(replace(design, parts={"a": {"model": "m1"}, "b": {"model": "m2"}}), experiment, ["a", "b"])
    assert alone.columns.shape == (2, 0)  # with the model alone, the tuned term is the whole of it


def test_keys_whose_parts_name_no_model_have_one_together():
    terms = read({"old": Arm(0.5, 1.0, {"prompt": "v1"}), "new": Arm(0.5, 1.0, {"prompt": "v2"})})
    assert terms.models[0] == terms.models[1] and terms.named == [False, False] and terms.columns.T.tolist() == [[0, 1]]
    assert terms.effort.tolist() == [N_EFFORT - 1] * 2  # as for names only: no step is taken


def test_a_key_with_no_parts_has_a_model_of_its_own():
    arms = {"old": Arm(0.5, 1.0, {"prompt": "v1"}), "new": Arm(0.5, 1.0, {"prompt": "v2"})}
    experiment, design, _ = designed(arms, 2, blocks=1)
    design = replace(design, keys={**design.keys, "box": "box", "stray": "stray"},
                     rows={**design.rows, "box": (0.0,), "stray": (0.0,)})
    terms = parts.read(design, experiment, ["old", "new", "box", "stray"])
    assert len(set(terms.models)) == 3 and terms.models[0] == terms.models[1]


def test_a_base_with_no_parts_is_compared_with_the_others():
    terms = read({"old": Arm(0.5), "new": Arm(0.5, 1.0, {"prompt": "v2"}), "more": Arm(0.5, 1.0, {"prompt": "v3"})},
                 columns=False)  # with no columns each is on its own, and it is said
    assert len(set(terms.models)) == 3 and terms.unused == ["prompt"]
    experiment, design, _ = EngineThinContract().setup_one()
    design = replace(design, columns=("prompt=v2",), rows={"old": (0.0,), "new": (1.0,)})
    terms = parts.read(design, experiment, ["old", "new"])
    assert terms.models[0] == terms.models[1] and terms.unused == []


def test_a_part_that_is_not_mentioned_has_the_value_of_the_base():
    terms = read({"old": Arm(0.5, 1.0, {"model": "gpt-6-sol", "effort": "max"}),
                  "new": Arm(0.5, 1.0, {"effort": "low"})}, columns=False)
    assert terms.models == ["gpt-6-sol", "gpt-6-sol"] and terms.effort.tolist() == [4, 0]


def test_no_model_of_the_user_is_taken_for_one_that_has_no_name():
    terms = read({"old": Arm(0.5, 1.0, {"model": "candidate 001"}), "new": Arm(0.5)}, columns=False)
    assert len(set(terms.models)) == 2
    terms = read({"a": Arm(0.5, 1.0, {"model": 3}), "b": Arm(0.5, 1.0, {"model": {"k": [1]}})}, columns=False)
    assert terms.models == ["3", '{"k":[1]}']


def test_the_step_refit_keeps_the_columns():
    arms = {f"{m}-{e}-{p}": Arm(0.5, 1.0, {"model": m, "effort": e, "prompt": p})
            for m, e, p in product(("gpt-6-sol", "b"), ("low", "high"), ("v1", "v2"))}
    experiment, design, rows = designed(arms, 12, blocks=2, form="accepted")
    engine = filled(experiment, design, rows)
    plain = filled(experiment, replace(design, columns=(), rows={}), rows)
    post, kernel = engine._belief().post, 0.3 ** 2 * engine._terms.columns @ engine._terms.columns.T
    steps = post.prior["steps"]["q"]
    assert np.allclose(steps["base"] - plain._belief().post.prior["steps"]["q"]["base"], kernel)
    assert not np.array_equal(post.step_spread["q"], steps["spread0"])  # it was fitted ...
    assert np.array_equal(post.S0, step_prior(steps, post.step_spread["q"])[1])  # ... and the base stayed
    assert np.linalg.cond(post.S0) < 1e4


# What the engine finds.


def interacting(seed):
    """Three parts of two values each. Two have an effect, and these two together have more than their sum."""
    arms = {}
    for p, t, m in product(("v1", "v2"), ("none", "web"), ("off", "on")):
        quality = 0.42 + 0.06 * (p == "v2") + 0.04 * (t == "web") + 0.08 * (p == "v2" and t == "web")
        arms[f"{p}-{t}-{m}"] = Arm(quality, 1.0, {"prompt": p, "tools": t, "memory": m})
    shifts = builders.task_shifts([f"t{i:02d}" for i in range(24)], 0.1, seed)
    return designed(arms, shifts=shifts, blocks=2, seed=seed), np.array([a.quality for a in arms.values()])


def test_planted_main_effects_and_an_interaction_are_found():
    """Over fifty seeds: the effect of each part, and the interaction of two, in the engine's own sds."""
    on = np.array(list(product((0, 1), repeat=3)), float)
    reads = {p: np.where(on[:, i] > 0, 0.25, -0.25) for i, p in enumerate(("prompt", "tools", "memory"))}
    reads["prompt and tools"] = np.where(on[:, 0] == on[:, 1], 0.5, -0.5)
    z, hit, ranges = [], [], []
    for seed in range(SEEDS):
        (experiment, design, rows), quality = interacting(seed)
        engine = filled(experiment, design, rows)
        mean, cov = engine.normal(list(design.listed))
        row = []
        for w in reads.values():
            row.append((w @ (mean - quality)) / math.sqrt(w @ cov @ w))
        z.append(row)
        hit.append(np.abs(row) < 1.2816)
        said = {e["part"]: e for e in engine.effects()}
        assert list(said) == ["prompt", "tools", "memory"]
        for part, held in said.items():
            assert held["effect"] == pytest.approx(reads[part] @ mean, abs=1e-9)
            ranges.append(held["lo"] <= reads[part] @ quality <= held["hi"])
    z = np.array(z)
    assert np.sqrt((z ** 2).mean()) < RMS and np.abs(z.mean(0)).max() < BIAS, (np.sqrt((z ** 2).mean(0)), z.mean(0))
    assert abs(np.mean(hit) - 0.8) < COVER and np.mean(ranges) > 0.82, (np.mean(hit), np.mean(ranges))


def test_what_is_not_run_is_learned_from_its_parts():
    """Of a grid with one key never run, its quality is near what the parts of the others say, and it is surer of that
    than of a key with no parts."""
    (experiment, design, rows), quality = interacting(3)
    last = design.listed[-1]
    design = replace(design, keys={**design.keys, "box": "box"},
                     rows={**design.rows, "box": (0.0,) * len(design.columns)})
    engine = filled(experiment, design, [r for r in rows if r.key != last])
    mean, cov = engine.normal([last, "box"])
    assert abs(mean[0] - quality[-1]) < 0.1 < abs(mean[1] - quality[-1]) and 3 * cov[0, 0] < cov[1, 1]
    assert engine.support(last)["prior_only"] and engine.support(last)["part_runs"] == 6 * 48


def test_a_candidate_that_joins_late_ends_close_to_one_from_the_start():
    arms = {n: Arm(q, 1.0, {"prompt": n}) for n, q in (("a", 0.5), ("b", 0.55), ("c", 0.45), ("late", 0.6))}
    near = 0
    for seed in range(10):
        shifts = builders.task_shifts([f"t{i:02d}" for i in range(20)], 0.1, seed)
        experiment, design, rows = designed(arms, shifts=shifts, blocks=4, seed=seed)
        others = [r for r in rows if r.key != "late"]
        assert len(others) == 240
        late = [r for r in rows if r.key == "late" and int(r.block.rpartition("#")[2]) > 2]  # from run 100 and more on
        mean, cov = filled(experiment, design, rows).normal(list(arms))
        mean_late, cov_late = filled(experiment, design, [*others, *late]).normal(list(arms))
        near += int((np.abs(mean - mean_late) < 2 * np.sqrt(np.diag(cov) + np.diag(cov_late))).sum())
        assert np.all(np.abs(mean - mean_late)[:3] < 0.01)  # and it changes nothing for the others
    assert near == 40


@pytest.mark.parametrize("moved", ["box", "sibling"])
def test_a_candidate_with_no_parts_moves_by_its_own_runs_alone(moved):
    arms = {"old": Arm(0.5, 1.0, {"prompt": "v1"}), "other": Arm(0.5, 1.0, {"prompt": "v2"})}
    q = []
    for shift in (0.0, -0.3):
        names = {**arms, "box": Arm(0.5), "sibling": Arm(0.5)}
        names[moved] = Arm(0.5 + shift)
        experiment, design, rows = planted({n: replace(a, base=n == "old") for n, a in names.items()},
                                           builders.task_shifts([f"t{i:02d}" for i in range(12)], 0.05, 1), blocks=2)
        design = replace(design, columns=("prompt=v2",), rows={k: (float(k == "other"),) for k in names})
        q.append(filled(experiment, design, rows).q(list(names)))
    change = dict(zip(names, q[1] - q[0]))
    assert change.pop(moved) < -0.2 and all(abs(d) < 0.03 for d in change.values())


def test_the_fit_does_not_depend_on_the_order_of_the_runs():
    (experiment, design, rows), _ = interacting(1)
    one = filled(experiment, design, rows)
    two = FrontierEngine(experiment, design)
    for r in rows[::-1]:
        two.add([r])
    assert np.array_equal(one.normal(one.keys)[1], two.normal(one.keys)[1])
    assert np.array_equal(one.c(one.keys), two.c(one.keys))


# Effects.


def test_effects_are_set_against_the_base():
    arms = {"base": Arm(0.5, 1.0, {"prompt": "v1", "n": 1}), "two": Arm(0.6, 1.0, {"prompt": "v2"}),
            "three": Arm(0.4, 1.0, {"prompt": "v3"}), "more": Arm(0.5, 1.0, {"n": 2})}
    experiment, design, rows = designed(arms, 20, blocks=2)
    engine = filled(experiment, design, rows)
    mean, cov = engine.normal(list(arms))
    said = engine.effects()
    assert [(e["part"], e["value"]) for e in said] == [("prompt", "v2"), ("prompt", "v3"), ("n", "2")]
    for e, i in zip(said, (1, 2, 3)):
        sd = math.sqrt(cov[0, 0] + cov[i, i] - 2 * cov[0, i])
        assert e["effect"] == pytest.approx(mean[i] - mean[0], abs=1e-9) and e["sd"] == pytest.approx(sd, abs=1e-9)
        assert e["lo"] == pytest.approx(e["effect"] - 1.645 * sd) and e["hi"] == pytest.approx(e["effect"] + 1.645 * sd)
    assert said[0]["lo"] > 0 > said[1]["hi"]


def test_parts_that_always_change_together_have_effects_that_nobody_can_tell_apart():
    arms = {"base": Arm(0.5, 1.0, {"prompt": "v1", "tools": "none", "memory": "off"}),
            "two": Arm(0.62, 1.0, {"prompt": "v2", "tools": "web"}), "three": Arm(0.5, 1.0, {"memory": "on"})}
    experiment, design, rows = designed(arms, 20, blocks=2)
    engine = filled(experiment, design, rows)
    both = engine.q(["two"])[0] - engine.q(["base"])[0]
    prompt, tools, memory = engine.effects()
    assert (prompt["effect"], tools["effect"]) == pytest.approx((both / 2, both / 2), abs=1e-9) and both > 0.07
    assert prompt["lo"] < 0 < both < prompt["hi"] and prompt["sd"] > 1.5 * memory["sd"]  # either may be it
    spread = parts.SPREAD * 0.5 * 0.5 / math.sqrt(2)
    assert prompt["sd"] == pytest.approx(math.hypot(spread, memory["sd"] / 2), rel=0.15)


def test_effects_where_some_do_not_have_the_part():
    engine = EngineThinContract.filled(Make(), a_truth())[0]
    (effect,), (old, new) = engine.effects(), engine.q(["old", "new"])
    assert effect["part"] == "prompt" and effect["value"] == "v2" and effect["effect"] == pytest.approx(new - old)
    experiment, design, _ = planted({"one": Arm(0.5), "two": Arm(0.5)}, {"t1": 0.0}, blocks=1)
    assert FrontierEngine(experiment, design).effects() == []


class Make(EngineThinContract):
    def make(self, experiment, design, statements=(), prices=None):
        return FrontierEngine(experiment, design, statements, prices)


# Looking ahead.


def cells(experiment, design, n, quality):
    """Pass or fail runs, as many of each key on each task, with that share of passes."""
    return [RunRow(f"{k}-{t}-{j:03d}", k, t, float((j * 7 + 3 * i) % n < round(quality * n)), 0.0, 1.0, f"{t}#{j + 1}",
                   True) for i, k in enumerate(design.listed) for t in experiment.tasks for j in range(n)]


def test_a_block_looks_ahead_as_in_the_exact_engine():
    """Where the runs say far more than the priors, a run of pass or fail at a half is a look with a noise of a half.
    The exact engine then says by how much a block makes every contrast surer, and the two agree."""
    experiment, design, _ = designed({n: Arm(0.5, 1.0, {"prompt": n}) for n in "abc"}, 4, blocks=1)
    engine, exact = filled(experiment, design, []), FakeEngine(experiment, design, noise=0.5, task_sd=0.02)
    for e in (engine, exact):
        e.add(cells(experiment, design, 300, 0.5))
    keys, blocks = list(design.listed), {
        "one run": [("a", "t00")], "a task": [(k, "t00") for k in "abc"],
        "two tasks": [(k, t) for k in "abc" for t in ("t00", "t01")], "one key": [("a", t) for t in experiment.tasks],
        "often": [("a", "t00")] * 20 + [("b", "t00")] * 20}
    for name, block in blocks.items():
        fall = [e.normal(keys)[1] - e.lookahead_block(block, keys) for e in (engine, exact)]
        for w in ([1, -1, 0], [1, 0, -1], [0, 1, -1], [1, -0.5, -0.5]):
            mine, theirs = (w @ f @ np.array(w) for f in fall)
            assert abs(mine - theirs) <= WITHIN * fall[1][0, 0], (name, w, mine, theirs)


def test_a_block_is_its_runs_one_after_the_other():
    """The joint covariance is what single runs give, each on the covariance the ones before have left."""
    (experiment, design, rows), _ = interacting(2)
    belief = filled(experiment, design, rows[:100])._belief()
    pairs = [(0, 3), (4, 3), (4, 5), (0, 3)]
    Cz, (_, beta, _) = belief.post.Cz.copy(), belief._mom()
    J = np.zeros((belief.S, belief.S + belief.T))
    d = belief.post.W * beta * belief.post.a[None, :]
    J[np.arange(belief.S), np.arange(belief.S)], J[:, belief.S:] = d.sum(1), -d
    for s, t in pairs:
        u = np.zeros(len(Cz))
        u[s], u[belief.S + t] = 1.0, -1.0
        w = float(belief._information(s, np.array([t]))[0])
        Cz -= np.outer(Cz @ u, u @ Cz) * w / (1 + w * u @ Cz @ u)
    assert np.allclose(belief.lookahead_block(pairs), J @ Cz @ J.T, atol=1e-12)
    assert np.array_equal(belief.lookahead_block([]), belief.normal()[1])


def test_the_next_run_is_worth_what_the_runs_so_far_are():
    """A steady score tells more than a coin toss, and one with a large sd tells less."""
    def after(quality_sd, form="line"):
        experiment, design, rows = designed({n: Arm(0.5, 1.0, {"prompt": n}) for n in "ab"}, 10, blocks=3, form=form)
        engine = filled(experiment, design, [replace(r, quality_sd=quality_sd) for r in rows])
        before = engine.normal(["a"])[1][0, 0]
        return engine._belief().worth, engine.lookahead("a", ["t00"])[1][0] / before

    (steady, one), (noisy, two), (toss, three) = after(0.0), after(1.0), after(0.0, "accepted")
    assert np.all(steady > 5) and np.all(noisy < 0.3) and np.array_equal(toss, [1.0, 1.0]) and one < three < two
    experiment, design, rows = designed({n: Arm(0.5, 1.0, {"prompt": n}) for n in "ab"}, 10, blocks=3)
    engine = filled(experiment, design, [replace(r, quality_sd=0.0) for r in rows if r.key == "a"])
    worth = engine._belief().worth
    assert worth[1] == pytest.approx(worth[0])  # with no run of its own, that of all
    assert np.array_equal(filled(experiment, design, [])._belief().worth, [1.0, 1.0])


# The full fit.


def test_the_full_fit_is_the_same_model_and_says_so():
    (experiment, design, rows), _ = interacting(0)
    quick, full = filled(experiment, design, rows), filled(experiment, design, rows)
    assert quick.fit_kind == full.fit_kind == "quick"
    before = full.normal(quick.keys)
    full.refit()
    assert (quick.fit_kind, full.fit_kind) == ("quick", "full") and quick.name == full.name
    for one, two in zip(quick.normal(quick.keys), full.normal(quick.keys)):
        assert np.allclose(one, two, atol=2e-3)
    assert not np.array_equal(before[0], full.normal(quick.keys)[0])  # the steps went further
    assert np.allclose(quick.c(quick.keys), full.c(quick.keys), rtol=0.02)
    again = FrontierEngine(experiment, design)
    again.refit()
    again.add(rows[::-1])
    assert np.array_equal(full.normal(quick.keys)[1], again.normal(quick.keys)[1])
    once = full.normal(quick.keys)
    full.refit()
    assert np.array_equal(once[1], full.normal(quick.keys)[1])
