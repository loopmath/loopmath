"""A candidate in the main belief: by its parts, or by its name when it has none (D3)."""

import ast
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from main_world import a_run, engine_of, rows_of

import loopmath
from loopmath.app import build
from loopmath.belief import cost_recipe
from loopmath.belief import design as rows
from loopmath.belief.fit import RunQuality, assemble, fit
from loopmath.belief.state import FitState
from loopmath.contracts import builders, pipeline
from loopmath.contracts.builders import Arm, Truth
from loopmath.contracts.interfaces import Design
from loopmath.engines.main import MainEngine

TASKS = {"t1": -0.05, "t2": 0.0, "t3": 0.05}


def named(**more):
    """Two candidates that are only names, 0.2 apart."""
    return Truth(arms={"old": Arm(0.5, 1.0, base=True), "new": Arm(0.7, 0.4)}, tasks=dict(TASKS), **more)


def documents(truth, seed=0, blocks=6):
    """The documents of a truth, and each run's arm and quality, by the id in the document."""
    app = build()
    assert builders.build_log(truth, builders.Plan(blocks=blocks), seed).put(app.log).ok
    seen = pipeline.look(app, "exp-1")
    docs = app.store.runs("exp-1")
    quality = seen.scores.quality
    said = {d["run"]["id"]: (d["run"]["labels"]["arm"], quality[d["run"]["ext"]["dev.loopmath.log"]["run"]][0])
            for d in docs}
    return docs, said


def test_two_names_with_no_parts_get_their_own_estimates():
    engine = engine_of(named(), blocks=10, seed=2)
    q = engine.q(["old", "new"])
    assert abs((q[1] - q[0]) - 0.2) < 0.07
    mean, cov = engine.normal(["old", "new"])
    assert (mean[1] - mean[0]) / np.sqrt(np.array([-1, 1]) @ cov @ np.array([-1, 1])) > 3


def test_without_its_node_a_name_is_not_seen():
    """What the belief did before: both names are one configuration."""
    docs, said = documents(named())
    quality = {i: RunQuality("quality", v) for i, (_, v) in said.items()}
    plain = assemble([("user", d) for d in docs], fit_id="f", quality=quality)
    nodes = {i: rows.candidate_nodes(arm) for i, (arm, _) in said.items()}
    seen = assemble([("user", d) for d in docs], fit_id="f", quality=quality, candidates=nodes)
    before, after = (set(f.state().heads["score:quality"].nodes) for f in (plain, seen))
    assert after - before == {"candidate:old", "candidate:new"} and not before - after
    assert len({pr.config.id for d in docs for pr in [rows.parse_run(d, origin="user", quality=(None, None))]}) == 1
    assert plain.meta["design_version"] == 5 and seen.meta["design_version"] == rows.CANDIDATE_DESIGN_VERSION == 6


def test_names_with_the_same_parts_get_one_estimate():
    parts = {"prompt": "v2", "tools": ["a", "b"]}
    truth = Truth(arms={"old": Arm(0.5, 1.0, base=True), "one": Arm(0.7, 0.6, parts),
                        "two": Arm(0.6, 0.6, dict(parts))}, tasks=dict(TASKS))
    engine = engine_of(truth, blocks=6)
    q, (mean, cov) = engine.q(["one", "two"]), engine.normal(["one", "two"])
    assert q[0] == q[1] and cov[0][0] == pytest.approx(cov[1][1]) and cov[0][1] == pytest.approx(cov[0][0])
    assert engine.c(["one"])[0] == pytest.approx(engine.c(["two"])[0])


def test_a_designers_key_for_several_names_is_one_candidate():
    """The design says which names are one candidate, and the engine asks nothing else."""
    truth = Truth(arms={"old": Arm(0.5, 1.0, base=True), "one": Arm(0.7, 0.6), "two": Arm(0.7, 0.6)}, tasks=dict(TASKS))
    experiment, design, made = rows_of(truth)
    pooled = Design({"old": "old", "one": "one", "two": "one"}, ("old", "one"))
    engine = MainEngine(experiment, pooled)
    engine.add([replace(r, key=pooled.key_of(r.key)) for r in made])
    assert engine.keys == ["old", "one"] and engine.support("one")["own_runs"] == 24


def test_a_candidate_has_a_node_per_part_and_none_for_its_name():
    assert rows.candidate_nodes("old") == ("candidate:old",)
    nodes = rows.candidate_nodes("new", {"prompt": "v2", "n=": 1})
    assert nodes == ('cpart:n%3D=1', 'cpart:prompt="v2"') and not any(n.startswith("candidate:") for n in nodes)
    assert rows.candidate_nodes("a", {"x": 1}) == rows.candidate_nodes("b", {"x": 1.0})
    assert rows.candidate_nodes("a", {"x": True}) != rows.candidate_nodes("a", {"x": 1})


def test_parts_are_shared_between_candidates():
    """A candidate with no run of its own is read through the parts it shares."""
    truth = Truth(arms={"old": Arm(0.4, 1.0, {"prompt": "v1", "size": "s"}, base=True),
                        "new": Arm(0.8, 1.0, {"prompt": "v2", "size": "s"}),
                        "next": Arm(0.8, 1.0, {"prompt": "v2", "size": "l"})}, tasks=dict(TASKS))
    experiment, design, made = rows_of(truth, blocks=8)
    engine = MainEngine(experiment, design)
    engine.add([r for r in made if r.key != "next"])
    q = engine.q(["old", "new", "next"])
    assert q[2] - q[0] > 0.15 and engine.support("next")["prior_only"] and engine.support("next")["part_runs"] == 24
    assert np.isnan(engine.c(["next"])[0])


def test_each_key_has_a_cost_cell_of_its_own():
    engine = engine_of(named(), blocks=8)
    cost = engine.c(["old", "new"])
    assert cost[0] == pytest.approx(1.0, rel=0.25) and cost[1] == pytest.approx(0.4, rel=0.25)
    held = engine._reads()
    plans = [held.plan(k, held.task_of(k, "t1"))["cost"] for k in ("old", "new")]
    assert len({cost_recipe.describe(next(iter(p.values())))[0] for p in plans}) == 2


def test_the_effects_of_parts():
    truth = Truth(arms={"old": Arm(0.4, 1.0, {"prompt": "v1"}, base=True), "new": Arm(0.7, 1.0, {"prompt": "v2"})},
                  tasks=dict(TASKS))
    engine = engine_of(truth, blocks=8)
    effects = {(e["part"], e["value"]): e for e in engine.effects()}
    assert set(effects) == {("prompt", "v1"), ("prompt", "v2")}
    up, down = effects["prompt", "v2"], effects["prompt", "v1"]
    assert up["effect"] == pytest.approx(-down["effect"]) and up["lo"] > 0.1 and abs(up["effect"] - 0.3) < 0.1
    assert engine_of(named()).effects() == []


# The options of a setting.


def a_document(options=None, usd=0.5):
    app = build()
    app.log.append([a_run(1, usd=usd)])
    pipeline.refresh(app)
    doc = app.store.runs(None)[0]
    if options is not None:
        for setting in doc["run"]["configuration"]["settings"].values():
            setting["options"] = options
    return doc


def test_the_options_of_a_setting_are_parts():
    plain, asked = (rows.parse_run(a_document(o), origin="user") for o in (None, {"temperature": "0.2"}))
    terms = [{t[0] for t in rows.run_rest(rows.structure(p.config))} for p in (plain, asked)]
    more = terms[1] - terms[0]
    assert more and all(n.startswith("cpart:") for n in more) and not terms[0] - terms[1]
    cost = [{t[0] for t in rows.cost_rest(rows.structure(p.config), next(iter(p.config.settings)), 1)}
            for p in (plain, asked)]
    assert cost[1] - cost[0] == more


def test_the_version_says_that_options_are_in_the_design():
    with_options = assemble([("user", a_document({"temperature": "0.2"}))], fit_id="f")
    without = assemble([("user", a_document())], fit_id="f")
    assert (with_options.meta["design_version"], without.meta["design_version"]) == (6, 5)
    assert rows.other_design(with_options.meta) is None and rows.other_design(without.meta) is None
    assert rows.other_design({**with_options.meta, "design_version": 7}) is not None


def test_a_fit_with_candidates_is_written_and_read_again(tmp_path):
    docs, said = documents(named())
    made = fit(tmp_path, docs=[("user", d) for d in docs],
               quality={i: RunQuality("quality", v) for i, (_, v) in said.items()},
               candidates={i: rows.candidate_nodes(arm) for i, (arm, _) in said.items()})
    meta = json.loads((made / "meta.json").read_text("utf-8"))
    assert meta["design_version"] == 6 and "candidate:new" in FitState(made).heads["score:quality"].nodes


# The belief stands on its own.


def test_the_belief_imports_no_harness_package():
    folder = Path(loopmath.__file__).with_name("belief")
    for file in sorted(folder.glob("*.py")):
        for node in ast.walk(ast.parse(file.read_text("utf-8"))):
            if isinstance(node, ast.ImportFrom):
                names = [node.module or "", *(f"{node.module or ''}.{a.name}".lstrip(".") for a in node.names)]
            elif isinstance(node, ast.Import):
                names = [a.name.removeprefix("loopmath.") for a in node.names]
            else:
                continue
            assert not any(n.removeprefix("loopmath.").split(".")[0] == "harness" for n in names), (file.name, names)
