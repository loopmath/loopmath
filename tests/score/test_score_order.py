"""The same evidence gives the same scores to the last bit, whatever ids its runs have (plan 02, section 6.3, check 9).

The judge fit sums its runs in the order of what they hold, with the run id only as the last tie break. These tests give
the scorer and the judge fit the same runs and readings under other ids, also ids that block names hold, and in another
order, and compare every number as bits.
"""

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from loopmath.app import build
from loopmath.contracts import builders, pipeline, testing
from loopmath.contracts.interfaces import ScoreInput
from loopmath.contracts.state import loop_state
from loopmath.flows import judges
from loopmath.score import JudgeScorer
from tests.flows.test_flow_judges import corpus, flow_folder

EXPERIMENT = testing.an_experiment()


def evidence(seed):
    """The runs and used readings of a played experiment, as `contracts.pipeline.scored` gives them to the scorer: two
    judges, the first reading every run twice. Each run's block name holds its id, as `task@id`."""
    truth = replace(testing.a_truth(), judges={"j1": builders.Reader(noise=0.08, bias=0.05, calls=2),
                                               "j2": builders.Reader(noise=0.12)})
    app = build()
    assert builders.build_log(truth, builders.Plan(blocks=4), seed).put(app.log).ok
    pipeline.refresh(app)
    found = app.store.experiment("exp-1")
    state = loop_state(app.store, found)
    used = [(i, state.runs[i], c) for i, c in sorted(state.counted.items()) if c.used]
    keep = {i for i, _, _ in used}
    runs = tuple({"id": i, "arm": r.arm, "task": r.task, "block": f"{r.task}@{i}"} for i, r, c in used)
    return found, runs, tuple(u for u in state.used if u["run"] in keep)


def other_ids(runs, kind, rng):
    """Other ids for the same runs: `permuted` gives each run the id of another, `fresh` new ids."""
    ids = [r["id"] for r in runs]
    if kind == "permuted":
        return dict(zip(ids, (ids[k] for k in rng.permutation(len(ids)))))
    return {i: f"zz{k:03d}" for i, k in zip(ids, rng.permutation(len(ids)))}


def renamed(runs, readings, names, rng, blocks=True):
    """The runs and readings under `names`, each in a shuffled order. With `blocks` a block name holds the run's new id,
    else it keeps the text it had."""
    moved = [{**r, "id": names[r["id"]], "block": f"{r['task']}@{names[r['id']]}" if blocks else r["block"]}
             for r in runs]
    said = [{**u, "run": names[u["run"]]} for u in readings]
    return (tuple(moved[k] for k in rng.permutation(len(moved))),
            tuple(said[k] for k in rng.permutation(len(said))))


def one_each(readings):
    """One reading per run and judge, the mean of its calls, as the scorer gives them to the judge fit."""
    held = {}
    for u in readings:
        held.setdefault((u["run"], u["judge"], u["by"]), []).append(u["value"])
    return [{"run": run, "judge": judge, "by": by, "value": math.fsum(values) / len(values)}
            for (run, judge, by), values in held.items()]


def bits(values):
    return [None if v is None else float(v).hex() for v in values]


def score_bits(result, order):
    """Every number of a scorer's result, run by run in `order` and judge by judge, as bits."""
    numbers = [x for ident in order for x in result.quality[ident]]
    numbers += [result.judges[j][m] for j in sorted(result.judges) for m in ("bias", "noise")]
    return bits(numbers)


def fit_bits(fit, order):
    """Every number of a judge fit, run by run in `order`, as bits."""
    numbers = [fit["s_run"], *fit["s_run_90"]]
    for row in sorted(fit["judges"], key=lambda r: r["id"]):
        numbers += [row["bias"], row["bias_sd"], *row["bias_90"], row["noise"], *row["noise_90"], row["n"]]
    for ident in order:
        numbers += [fit["runs"][ident][k] for k in ("q", "sd", "unpooled", "unpooled_sd")]
    for level in fit["levels"]:
        numbers += [level["mean"], level["sd"]]
    return bits(numbers)


@pytest.mark.parametrize("kind", ["permuted", "fresh"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_same_runs_and_readings_under_other_ids_give_the_same_bits(seed, kind):
    """Under `permuted` ids each block name still holds the id the run had, which is now another run's; under `fresh`
    ids it holds the new one. On 7b6b457 every case gave other numbers, up to 1e-14 apart."""
    found, runs, readings = evidence(seed)
    first = JudgeScorer().score(ScoreInput(found, runs, readings))
    rng = np.random.default_rng(100 * seed + len(kind))
    names = other_ids(runs, kind, rng)
    assert sorted(names, key=names.get) != sorted(names)  # the runs in the order of their new ids are in another order
    moved, said = renamed(runs, readings, names, rng, blocks=kind == "fresh")
    if kind == "permuted":  # most block names now hold the id of another run
        assert sum(r["block"] != f"{r['task']}@{r['id']}" for r in moved) > len(moved) // 2
    again = JudgeScorer().score(ScoreInput(found, moved, said))
    order = sorted(first.quality)
    assert set(again.quality) == {names[i] for i in order}
    assert score_bits(again, [names[i] for i in order]) == score_bits(first, order)
    assert set(again.cut) == {names[i] for i in first.cut} and again.warnings == first.warnings
    assert again.judges == first.judges
    fit = judges.fit_readings(runs, one_each(readings), "quality")
    other = judges.fit_readings(moved, one_each(said), "quality")
    assert list(other["runs"]) == sorted(other["runs"])  # outputs keyed by run stay in the order of their ids
    assert fit_bits(other, [names[i] for i in order]) == fit_bits(fit, order)


def run(ident, arm="a", task="t"):
    return {"id": ident, "arm": arm, "task": task, "block": f"{task}#1"}


def reading(ident, judge, value, sd=None):
    return {"run": ident, "judge": judge, "by": "model", "name": "quality", "value": value, "sd": sd, "at": testing.AT,
            "ids": [f"s-{ident}-{judge}"], "criteria": {}, "partial": False}


def two_judges():
    runs = [run(f"r{k}", "a" if k % 2 else "b", f"t{k % 3}") for k in range(9)]
    return runs, [reading(f"r{k}", j, round(0.1 + 0.083 * k + 0.05 * n, 4)) for k in range(9)
                  for n, j in enumerate(("j1", "j2"))]


def one_judge_with_sds():
    runs = [run(f"r{k}", "a" if k % 2 else "b", f"t{k % 3}") for k in range(9)]
    return runs, [reading(f"r{k}", f"j{k % 2}", round(0.15 + 0.077 * k, 4), sd=0.02 + 0.01 * k) for k in range(9)]


def fourteen_judges():
    runs = [run(f"r{k}", task=f"t{k}") for k in range(4)]
    return runs, [reading(f"r{k}", f"j{j:02d}", round(0.3 + 0.01 * j + 0.07 * k, 4)) for k in range(4)
                  for j in range(14)]


@pytest.mark.parametrize("made", [two_judges, one_judge_with_sds, fourteen_judges])
def test_each_way_of_scoring_gives_the_same_bits_under_ids_in_the_other_order(made):
    """The fit with two judges, one judge per run with the sds the readings state, and the mean of 14 judges' readings
    when the fit refuses: ids in reverse order of the first, given in another order."""
    runs, readings = made()
    names = {r["id"]: f"x{len(runs) - k:02d}" for k, r in enumerate(runs)}
    first = JudgeScorer().score(ScoreInput(EXPERIMENT, tuple(runs), tuple(readings)))
    moved, said = renamed(runs, readings, names, np.random.default_rng(7))
    again = JudgeScorer().score(ScoreInput(EXPERIMENT, moved, said))
    order = sorted(first.quality)
    assert score_bits(again, [names[i] for i in order]) == score_bits(first, order)
    assert again.warnings == first.warnings and set(again.cut) == {names[i] for i in first.cut}


def test_the_flow_fit_gives_the_same_bits_under_other_run_ids(tmp_path):
    """`judges.fit` from a flow's documents, and `quality_map`, which the stored runs' readers take: the same documents
    with other run ids, in another order."""
    folder = flow_folder(tmp_path / "lit-brief")
    docs = corpus(folder, 1)[:60]
    rng = np.random.default_rng(3)
    names = {d["run"]["id"]: f"run_{k:03d}" for d, k in zip(docs, rng.permutation(len(docs)))}
    moved = [{**d, "run": {**d["run"], "id": names[d["run"]["id"]]}} for d in docs]
    moved = [moved[k] for k in rng.permutation(len(moved))]
    order = sorted(names)
    first, again = judges.fit(folder.flow, docs), judges.fit(folder.flow, moved)
    assert len(first["runs"]) == 60 and list(again["runs"]) == sorted(again["runs"])
    assert fit_bits(again, [names[i] for i in order]) == fit_bits(first, order)
    rule = SimpleNamespace(score=SimpleNamespace(name=folder.flow.objective.score))
    stored, restored = judges.quality_map((d, rule) for d in docs), judges.quality_map((d, rule) for d in moved)
    assert bits(x for i in order for x in restored[names[i]]) == bits(x for i in order for x in stored[i])


def test_runs_alike_get_the_same_numbers_whatever_their_place(monkeypatch):
    """Readings of pass or fail make many runs alike in all that the fit reads, and the run id puts them in order. A math
    library may give a column other last bits by its place; here every place gets its own, and runs alike still get
    the same numbers, so ids that swap their places change nothing."""
    real = judges._u_moments

    def by_place(data, points, theta, cov):
        mean, var = real(data, points, theta, cov)
        return mean + 1e-12 * np.arange(mean.shape[1]), var

    monkeypatch.setattr(judges, "_u_moments", by_place)
    runs = [{"id": f"r{k}", "arm": "ab"[k % 2], "task": f"t{k % 2}", "block": None} for k in range(8)]
    readings = [{"run": f"r{k}", "judge": "j1", "by": "model", "value": float(k % 4 < 2)} for k in range(8)]
    fit = judges.fit_readings(runs, readings, "quality")
    for one, other in (("r0", "r4"), ("r1", "r5"), ("r2", "r6"), ("r3", "r7")):
        assert fit["runs"][one] == fit["runs"][other]
    assert len({row["unpooled"] for row in fit["runs"].values()}) == 4
    names = {f"r{k}": f"r{7 - k}" for k in range(8)}
    moved, said = renamed(runs, readings, names, np.random.default_rng(5), blocks=False)
    again = judges.fit_readings(moved, said, "quality")
    assert fit_bits(again, [names[i] for i in sorted(names)]) == fit_bits(fit, sorted(names))
