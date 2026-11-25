"""The quality that the main belief says: joint draws of the fitted head, through the inverse link, then over tasks."""

from pathlib import Path

import numpy as np
import pytest
from main_world import a_run, add, engine_of, rows_of

from loopmath.app import build
from loopmath.belief import design as rows
from loopmath.belief.forest import scale_group
from loopmath.belief.state import N_DRAWS, FitState, HeadState, expit, normal_mean
from loopmath.contracts.builders import Arm, Truth
from loopmath.contracts.experiment import Experiment, Goal
from loopmath.contracts.interfaces import Design
from loopmath.contracts.state import RunRow
from loopmath.engines.main import Everything, MainEngine
from loopmath.engines.main_reads import Reads, Subject

ACCEPTED = {"kind": "cost_per_accepted", "accept_at": 0.5}
N = 20000


def few(goal=None, tasks=3):
    """A belief with two priced runs of each key."""
    experiment, design, made = rows_of(Truth(arms={"old": Arm(0.8, 1.0, base=True), "new": Arm(0.8, 0.5)},
                                             tasks={f"t{i}": 0.0 for i in range(tasks)}),
                                       blocks=2, **({} if goal is None else {"goal": goal}))
    engine = MainEngine(experiment, design)
    engine.add([r for r in made if r.task == "t0"])
    return engine


def follows(engine, keys, tasks=None):
    """Whether the draws of some keys' quality have the moments that the belief says, all on 0 to 1."""
    mean, cov = engine.normal(keys, tasks)
    q, _ = engine.draws(keys, N, np.random.default_rng(3), tasks)
    sd = np.sqrt(np.diag(cov))
    assert q.min() >= 0 and q.max() <= 1
    assert np.all(np.abs(q.mean(axis=0) - mean) < 5 * sd / np.sqrt(N)) and np.allclose(mean, engine.q(keys, tasks))
    assert np.allclose(np.atleast_2d(np.cov(q.T)), cov, atol=0.05 * sd.max() ** 2)
    assert np.linalg.eigvalsh(cov).min() > -1e-9


@pytest.mark.parametrize("goal", [ACCEPTED, None])
def test_draws_of_quality_stay_on_the_probability_scale(goal):
    engine = few(goal)
    assert engine._reads().state.heads["cost"].nodes
    follows(engine, engine.keys)
    follows(engine, engine.keys, ["t2"])


def test_a_belief_of_no_run_draws_from_its_prior():
    experiment, design, _ = rows_of(Truth(arms={"old": Arm(0.8, 1.0, {"prompt": "v1"}, base=True),
                                                "new": Arm(0.8, 0.5, {"prompt": "v2"})},
                                          tasks={f"t{i}": 0.0 for i in range(4)}), goal=ACCEPTED, blocks=1)
    engine = MainEngine(experiment, design)
    follows(engine, engine.keys)
    follows(engine, engine.keys, ["t1"])


def test_the_sd_of_a_task_is_the_one_of_the_normal():
    engine = engine_of(blocks=4)
    mean, sd = engine.by_task(engine.keys, ["t1", "t2"])
    for j, task in enumerate(("t1", "t2")):
        at, cov = engine.normal(engine.keys, [task])
        assert np.allclose(mean[:, j], at, atol=1e-12) and np.allclose(sd[:, j] ** 2, np.diag(cov), atol=1e-12)


# A head that was sampled.


def sampled(target="cpart", keys=("old", "new"), tasks=("x1", "x2")):
    """A state whose success head was sampled: it knows the intercept alone, and the scale of one group is small on half
    of its draws and large on the others, where the intercept is another one."""
    app = build()
    add(app, *(a_run(i, task=t) for i, t in enumerate(tasks)))
    runs = {d["run"]["task"]["id"]: rows.parse_run(d, origin="user") for d in app.store.runs(None)}
    state = FitState(Path("sampled"), meta={"fit": "sampled", "seed_key": "sampled"}, heads={}, design={})
    config = runs[tasks[0]].config
    nodes = {k: (f'cpart:prompt="{k}"',) for k in keys}
    plans = [state._plan(config, candidate=nodes[k])["run"] for k in keys]
    groups = sorted({g for row in (*plans, *(state.task_terms(r.task) for r in runs.values()))
                     for n, _, _ in row if (g := scale_group(n)) is not None})
    low = np.arange(N_DRAWS) < N_DRAWS // 2
    scales = np.full((len(groups), N_DRAWS), 0.01)
    if target is not None:
        scales[next(i for i, g in enumerate(groups) if g.startswith(target))] = np.where(low, 0.1, 2.0)
    at = np.where(low, 2.0, 0.5) + 0.3 * np.random.default_rng(1).standard_normal(N_DRAWS)
    head = HeadState("success", {"kind": "logit", "phi": {g: float(np.sqrt(np.mean(scales[i] ** 2)))
                                                          for i, g in enumerate(groups)}},
                     ["fixed:intercept"], None, "sampled", mean=np.array([at.mean()]), draws=at[None, :])
    head._extra["scale_draws"] = scales
    state.heads["success"] = head
    subjects = {k: Subject(config, nodes[k]) for k in keys}
    found = Experiment(id="", digest="", tasks=tuple(tasks), held_back=(), candidates=(),
                       goal=Goal("best_under_cost", "quality"), scoring=(), judges=(), budget={}, acceptance_rule={})
    design = Design({k: k for k in keys}, tuple(keys), {k: {"prompt": k} for k in keys})
    made = [RunRow(f"r{i}", k, t, 0.5, 0.0, None, f"b{i}", False) for i, (k, t) in enumerate(
        (k, t) for k in keys for t in tasks)]
    engine = Everything(Reads(state, subjects, lambda key, task: runs[task].task), found, design, made,
                        {k: list(tasks) for k in keys}, {}, fit_kind="full")
    return engine, state, config, runs, nodes


def drawn(engine, keys, tasks=None, n=N):
    held, weights = engine._quality(keys, tasks)
    return held.draws(weights, n, np.random.default_rng(3))


@pytest.mark.parametrize("target", ["task", "cpart", None])
def test_a_sampled_head_is_read_as_its_draws(target):
    """Its mean is the one the state predicts, and not that of one normal."""
    engine, state, config, runs, nodes = sampled(target)
    mean, sd = engine.by_task(["old"], ["x1"])
    plan = [*state.task_terms(runs["x1"].task), *state._plan(config, candidate=nodes["old"])["run"]]
    _, _, known, s2 = state.heads["success"].eval_parts([plan])
    assert mean[0, 0] == pytest.approx(float(normal_mean(expit, known[0], s2[0]).mean()), abs=1e-12)
    mean, cov = engine.normal(engine.keys)
    q = drawn(engine, engine.keys)
    assert q.min() >= 0 and q.max() <= 1
    assert np.allclose(q.mean(axis=0), mean, atol=0.03 * np.sqrt(np.diag(cov)).max())
    assert np.allclose(np.cov(q.T), cov, atol=0.05 * np.diag(cov).max())
    assert np.allclose(q, drawn(engine, engine.keys)) and np.linalg.eigvalsh(cov).min() > -1e-9


def test_a_sampled_head_with_nothing_unseen_predicts_what_the_state_does():
    engine, state, config, runs, _ = sampled(None)
    said = state.predict(runs["x1"].task, config, None).p_success.mean
    assert engine.by_task(["old"], ["x1"])[0][0, 0] == pytest.approx(said, abs=1e-4)


def test_one_more_run_tells_a_sampled_head_something():
    engine, *_ = sampled("cpart")
    _, cov = engine.normal(engine.keys)
    shift, after = engine.lookahead("old", ["x1", "x2"])
    assert np.all(after <= np.diag(cov) + 1e-12) and after[0] < cov[0, 0] * 0.95
    assert shift[0] ** 2 == pytest.approx(cov[0, 0] - after[0], abs=1e-12)
    left = engine.lookahead_block([("old", "x1"), ("new", "x1")], engine.keys)
    assert np.linalg.eigvalsh(left).min() > -1e-12 and np.linalg.eigvalsh(cov - left).min() > -1e-12
