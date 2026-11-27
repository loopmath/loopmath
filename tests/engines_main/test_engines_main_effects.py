"""The effects of parts over several experiments: each listed key on its own score and its own tasks, whatever the
experiments are called and in whatever order their lines are."""

from itertools import permutations

import numpy as np
import pytest
from main_world import add, is_run

from loopmath.app import build
from loopmath.contracts import builders
from loopmath.contracts import prices as price_tables
from loopmath.contracts.builders import Arm, Plan, Truth
from loopmath.contracts.canon import canonical
from loopmath.contracts.project import project_run
from loopmath.engines.main_fit import everything

NAMES = ("exp-1", "exp-2", "exp-3")


def made(score, low, high, blocks=16, tasks=None, weights=None, seed=0, **truth):
    """An experiment of two candidates that only differ in their prompt."""
    arms = {"old": Arm(low, 1.0, {"prompt": "v1"}, base=True), "new": Arm(high, 1.0, {"prompt": "v2"})}
    world = Truth(arms=arms, tasks=tasks or {"t1": 0.0}, judges={"j1": builders.Reader()},
                  **{"run_sd": 0.0, "cost_sd": 0.0, **truth})
    more = {} if weights is None else {"task_weights": weights}
    return builders.build_log(world, Plan(id=f"plan-{score}-{seed}", score=score, blocks=blocks, more=more), seed)


def with_document(app, line, kind=None):
    """A run line whose document is attached. Documents of all runs have the same configuration, and no flow."""
    row = {**{k: line[k] for k in ("schema", "id", "task_id", "started_at", "ended_at", "cost")}, "agent": "a-tool",
           "model": "made-up-1"}
    doc = project_run(row, None, (), price_tables.load())
    doc["run"].update(id=line["id"], ext={})
    doc["run"]["task"].update({} if kind is None else {"type": kind})
    return {**{k: line[k] for k in ("schema", "id", "experiment", "task_id", "arm", "pair", "started_at", "ended_at",
                                    "cost")}, "document": {"sha256": app.log.attach(canonical(doc).encode())}}


def together(some, names, attach=True, order=None, kinds=(None, None, None), mix=None):
    """The belief of a log with some experiments, each under a name, with their lines in an order, or mixed."""
    app, held = build(), []
    for built, name, kind in zip(some, names, kinds):
        define, data = builders.define_line({**built.input, "id": name})
        app.log.attach(data)
        lines = [{**line, "experiment": name} if is_run(line) else line for line in built.lines[1:]]
        held.append([define, *(with_document(app, x, kind) if attach and is_run(x) else x for x in lines)])
    lines = [line for i in (order or range(len(held))) for line in held[i]]
    if mix is not None:
        rest = [line for line in lines if line.get("event") != "define"]
        lines = [line for line in lines if line.get("event") == "define"]
        lines += [rest[i] for i in np.random.default_rng(mix).permutation(len(rest))]
    add(app, *lines)
    return everything(app)


def effect(engine, value="v2"):
    (one,) = [e for e in engine.effects() if e["value"] == value]
    return one


def contrast(engine, name):
    q = engine.q([f"{name}/old", f"{name}/new"])
    return q[1] - q[0]


def mirrored():
    return [made("quality", 0.1, 0.9), made("other", 0.9, 0.1)]


def three(**truth):
    """Experiments with different numbers of runs, scores and tasks."""
    return [made("quality", 0.2, 0.9, blocks=3, seed=1, **truth),
            made("other", 0.6, 0.4, blocks=9, tasks={"t1": 0.1, "t2": -0.1}, weights={"t1": 1.0, "t2": 4.0}, seed=2,
                 **truth),
            made("quality", 0.3, 0.5, blocks=16, tasks={"t2": -0.2}, seed=3, **truth)]


def test_two_experiments_with_opposite_effects_have_none_together():
    engine = together(mirrored(), NAMES)
    assert contrast(engine, "exp-1") == pytest.approx(0.8, abs=1e-4)
    assert contrast(engine, "exp-2") == pytest.approx(-0.8, abs=1e-4)
    assert effect(engine)["effect"] == pytest.approx(0.0, abs=1e-9)
    assert effect(engine)["lo"] <= 0.0 <= effect(engine)["hi"] and effect(engine)["hi"] < 0.01


@pytest.mark.parametrize("worlds", [mirrored, three])
def test_an_effect_is_the_mean_of_those_of_the_listed_keys(worlds):
    """Where only the prompt varies, a key's own is the difference of the fitted qualities on its score and tasks."""
    some = worlds()
    engine = together(some, NAMES)
    each = [contrast(engine, n) for n in NAMES[:len(some)]]
    assert effect(engine)["effect"] == pytest.approx(np.mean(each), abs=1e-9)
    assert effect(engine, "v1")["effect"] == pytest.approx(-effect(engine)["effect"], abs=1e-12)


@pytest.mark.parametrize("attach", [True, False])
@pytest.mark.parametrize("worlds", [mirrored, three])
def test_effects_do_not_depend_on_the_names_of_experiments(worlds, attach):
    some = worlds(run_sd=0.1) if worlds is three else worlds()
    found = [together(some, names, attach).effects() for names in permutations(NAMES[:len(some)])]
    for one in found[1:]:
        assert [(e["part"], e["value"]) for e in one] == [(e["part"], e["value"]) for e in found[0]]
        for a, b in zip(one, found[0]):
            assert all(a[k] == pytest.approx(b[k], abs=1e-7) for k in ("effect", "sd", "lo", "hi"))
    if attach:
        assert all(one == found[0] for one in found)


@pytest.mark.parametrize("worlds", [mirrored, three])
def test_effects_do_not_depend_on_the_order_of_lines(worlds):
    """Neither on which experiment comes first, nor on how the lines of all of them are mixed."""
    some = worlds()
    found = [together(some, NAMES, order=order).effects() for order in permutations(range(len(some)))]
    found += [together(some, NAMES, mix=seed).effects() for seed in (0, 1)]
    assert all(one == found[0] for one in found)


def test_a_task_is_the_same_whatever_its_experiment_is_called():
    """Where the runs of two experiments say different things of one task."""
    some, kinds = three(), ("bugfix", "feature", "research")
    found = [together(some, names, kinds=kinds).effects() for names in permutations(NAMES)]
    assert all(one == found[0] for one in found)


def test_keys_with_weights_of_their_own_are_read_with_them():
    tasks = {"t1": 0.0, "t2": 0.0}
    some = [made("quality", 0.2, 0.4, tasks=tasks, weights=w, seed=i) for i, w in
            enumerate(({"t1": 1.0, "t2": 9.0}, {"t1": 9.0, "t2": 1.0}))]
    for built in some:  # the prompt is good on the one task and bad on the other
        for line in built.lines:
            if line.get("kind") == "score":
                run = next(x for x in built.lines if x["id"] == line["run"])
                line["value"] = 0.5 if run["arm"] == "old" else 0.9 if run["task_id"] == "t1" else 0.2
    engine = together(some, NAMES)
    each = [contrast(engine, n) for n in NAMES[:2]]
    assert effect(engine)["effect"] == pytest.approx(np.mean(each), abs=1e-9)


def test_groups_alike_but_for_their_experiment_take_the_draws_by_their_runs_not_by_its_name():
    """Review 1, finding 5. The keys of two experiments are alike in all but their flow, which is the experiment's
    name, and their runs. Swapping the names gives the same effects, as above."""
    some = [made("quality", .05, .95, blocks=5, seed=22), made("quality", .45, .48, blocks=11, seed=23)]
    found = [together(some, names, attach=False).effects() for names in (("exp-a", "exp-z"), ("exp-z", "exp-a"))]
    assert [(e["part"], e["value"]) for e in found[0]] == [(e["part"], e["value"]) for e in found[1]]
    for a, b in zip(*found):
        assert all(a[k] == pytest.approx(b[k], abs=1e-7) for k in ("effect", "sd", "lo", "hi"))


def crossed(two, seed):
    """Prompts v1 and v2 crossed with regions one and two, on one task and with no noise: region one scores 0.1 and
    0.8, region two `two` for both prompts."""
    parts = [("v1", "one", 0.1), ("v2", "one", 0.8), ("v1", "two", two), ("v2", "two", two)]
    arms = {name: Arm(q, 1.0, {"prompt": p, "region": r}, base=name == "a") for name, (p, r, q) in zip("abcd", parts)}
    world = Truth(arms=arms, tasks={"t1": 0.0}, judges={"j1": builders.Reader()}, run_sd=0.0, cost_sd=0.0)
    return builders.build_log(world, Plan(id=f"plan-quality-{seed}", score="quality", blocks=5), seed)


def test_groups_alike_in_their_runs_take_the_draws_by_the_runs_of_their_experiment_not_by_its_name():
    """Review 2, finding 4. The region one keys of two experiments are alike and so are their runs, but the fits of
    their experiments read region two too, which differs. Those groups are in the order of their experiments' runs by
    part values, not of the experiments' names: swapping the names gives the same effects."""
    some = [crossed(0.05, 52), crossed(0.95, 53)]
    found = [together(some, names, attach=False).effects() for names in (("exp-a", "exp-z"), ("exp-z", "exp-a"))]
    assert [(e["part"], e["value"]) for e in found[0]] == [(e["part"], e["value"]) for e in found[1]]
    for a, b in zip(*found):
        assert all(a[k] == pytest.approx(b[k], abs=1e-7) for k in ("effect", "sd", "lo", "hi"))
