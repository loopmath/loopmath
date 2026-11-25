"""A candidate in the main belief: by its parts, or by its name when it has none (D3)."""

import ast
import json
from dataclasses import replace
from datetime import datetime, timezone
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
from loopmath.contracts.state import RunRow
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


def two_prompts(quality, n=16):
    """Runs of two candidates that only differ in their prompt, each with one quality."""
    truth = Truth(arms={"old": Arm(0.5, 1.0, {"prompt": "v1"}, base=True), "new": Arm(0.5, 1.0, {"prompt": "v2"})},
                  tasks={"t1": 0.0})
    experiment, design, made = rows_of(truth, blocks=n)
    engine = MainEngine(experiment, design)
    engine.add([replace(r, quality=quality[r.key]) for r in made])
    return engine


def test_an_effect_is_the_change_that_is_fitted():
    """Where only the prompt varies, its effect is the difference of the two qualities."""
    engine = two_prompts({"old": 0.1, "new": 0.9})
    q = engine.q(["old", "new"])
    up, down = (next(e for e in engine.effects() if e["value"] == v) for v in ("v2", "v1"))
    assert q[1] - q[0] > 0.7 and up["effect"] == pytest.approx(q[1] - q[0], abs=1e-9)
    assert down["effect"] == pytest.approx(q[0] - q[1], abs=1e-9)
    mean, cov = engine.normal(["old", "new"])
    assert up["sd"] == pytest.approx(np.sqrt(np.array([-1, 1]) @ cov @ np.array([-1, 1])), rel=0.1)
    assert -1 <= up["lo"] < up["effect"] < up["hi"] <= 1


def test_an_effect_is_read_with_the_other_parts_of_each_candidate():
    engine = engine_of(Truth(arms={"old": Arm(0.3, 1.0, {"prompt": "v1", "size": "s"}, base=True),
                                   "one": Arm(0.5, 1.0, {"prompt": "v2", "size": "s"}),
                                   "two": Arm(0.6, 1.0, {"prompt": "v1", "size": "l"}),
                                   "all": Arm(0.8, 1.0, {"prompt": "v2", "size": "l"})}, tasks=dict(TASKS)), blocks=6)
    q = dict(zip(engine.keys, engine.q(engine.keys)))
    effects = {(e["part"], e["value"]): e["effect"] for e in engine.effects()}
    assert effects["prompt", "v2"] == pytest.approx((q["one"] - q["old"] + q["all"] - q["two"]) / 2, abs=1e-9)
    assert effects["size", "l"] == pytest.approx((q["two"] - q["old"] + q["all"] - q["one"]) / 2, abs=1e-9)


# What a design has and this belief has not.


def eight(design_of, quality, repeats=8):
    """A belief of every combination of three parts with two values each, under a design."""
    parts = {f"k{a}{b}{c}": {"a": a, "b": b, "c": c} for a in (0, 1) for b in (0, 1) for c in (0, 1)}
    experiment, _, _ = rows_of(named())
    engine = MainEngine(experiment, design_of(parts))
    engine.add([RunRow(f"run_{k}_{i}", k, "t1", quality(p), 0.0, 1.0, f"b{i}", True)
                for k, p in parts.items() for i in range(repeats)])
    return engine


def crossed(parts):
    """A design with a column for each part, and one for where the first two differ."""
    return Design({k: k for k in parts}, tuple(parts), parts, ("a=1", "b=1", "c=1", "a & b"),
                  {k: (p["a"], p["b"], p["c"], float(p["a"] != p["b"])) for k, p in parts.items()})


def test_a_belief_says_which_interaction_it_does_not_fit():
    """It has a node for each part (the plan's item 4), so the two parts do nothing here, and the notes say why."""
    engine = eight(crossed, lambda p: 0.8 if p["a"] != p["b"] else 0.2)
    assert np.allclose(engine.q(engine.keys), 0.5, atol=0.05)
    (note,) = engine.notes()
    assert "no interactions" in note and note.endswith(": a & b")
    plain = eight(lambda parts: replace(crossed(parts), columns=("a=1", "b=1", "c=1"),
                                        rows={k: v[:3] for k, v in crossed(parts).rows.items()}), lambda p: 0.5)
    assert plain.notes() == []


def two_at_once(**more):
    """A belief under a design that has two parts in one column, since they always change together."""
    parts = {"old": {"prompt": "v1", "tools": "none", "size": "s"},
             "new": {"prompt": "v2", "tools": "web", "size": "s"},
             "big": {"prompt": "v2", "tools": "web", "size": "l"}}
    design = Design({k: k for k in parts}, tuple(parts), parts, ("prompt=v2 + tools=web", "size=l"),
                    {"old": (0.0, 0.0), "new": (1.0, 0.0), "big": (1.0, 1.0)}, **more)
    experiment, _, _ = rows_of(named())
    engine = MainEngine(experiment, design)
    engine.add([RunRow(f"run_{k}_{i}", k, "t1", q, 0.0, 1.0, f"b{i}", True)
                for k, q in (("old", 0.3), ("new", 0.6), ("big", 0.7)) for i in range(8)])
    return engine


def test_parts_that_the_design_merged_have_no_effect_of_their_own():
    merged = ({"parts": ["prompt=v2", "tools=web"], "why": "they always change together"},)
    engine = two_at_once(merged=merged)
    assert {e["part"] for e in engine.effects()} == {"size"}
    assert any("prompt=v2 and tools=web" in n and "they always change together" in n for n in engine.notes())
    assert any("no effect" in n and "prompt and tools" in n for n in engine.notes())
    assert {e["part"] for e in two_at_once().effects()} == {"prompt", "tools", "size"}


def test_a_column_that_stands_for_an_interaction_too_is_said_and_merges_no_parts():
    merged = ({"parts": ["size=l", "prompt=v2 & tools=web"], "why": "they mark the same candidates"},)
    engine = two_at_once(merged=merged)
    assert {e["part"] for e in engine.effects()} == {"prompt", "tools", "size"}
    assert any("prompt=v2 & tools=web" in n for n in engine.notes())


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
    shapes = [rows.structure(p.config, options=True) for p in (plain, asked)]
    terms = [{t[0] for t in rows.run_rest(st)} for st in shapes]
    more = terms[1] - terms[0]
    assert more and all(n.startswith("cpart:") for n in more) and not terms[0] - terms[1]
    cost = [{t[0] for t in rows.cost_rest(st, next(iter(st.settings)), 1)} for st in shapes]
    assert cost[1] - cost[0] == more


def option_nodes(options):
    """The option nodes of a document as a fit has them."""
    made = assemble([("user", a_document(options))], fit_id="f").state()
    return {n for n in made.heads["success"].nodes if n.startswith("cpart:")}


def test_an_option_has_the_type_it_was_stated_with():
    one, text = option_nodes({"n": 1}), option_nodes({"n": "1"})
    assert one == {"cpart:n=1"} and text == {'cpart:n="1"'}
    assert option_nodes({"n": True}) == {"cpart:n=true"} and option_nodes({"n": 1.0}) == one


def test_the_members_of_an_option_are_in_no_order():
    one, two = (option_nodes({"tool": t}) for t in ({"a": 1, "b": [2, "x"]}, {"b": [2, "x"], "a": 1}))
    assert one == two == {'cpart:tool={"a":1,"b":[2,"x"]}'}


def test_an_id_that_is_worked_out_is_the_one_it_was():
    """The id of a configuration that states none is made of the options as text."""
    ids = []
    for value in (1, "1"):
        configuration = a_document({"n": value})["run"]["configuration"]
        del configuration["id"]
        ids.append(rows.config_from_doc(configuration).id)
    assert ids[0] == ids[1]


def test_a_fit_without_options_reads_none():
    """A fit of an earlier design has no node of an option, and what it predicts stays what it was."""
    docs = [("user", a_document())]
    state = assemble(docs, fit_id="f", now=datetime(2026, 11, 1, tzinfo=timezone.utc)).state()
    config = rows.parse_run(docs[0][1], origin="user").config
    asked = replace(config, settings={p: replace(s, options={"mode": "fast"}) for p, s in config.settings.items()})
    task = rows.parse_run(docs[0][1], origin="user").task
    assert state.meta["design_version"] == 5
    plain, more = (state.predict(task, c, None) for c in (config, asked))
    assert plain.p_success.mean == more.p_success.mean and plain.cost.usd.mean == more.cost.usd.mean
    with_options = assemble([("user", a_document({"mode": "fast"}))], fit_id="f").state()
    plain, more = (with_options.predict(task, c, None) for c in (config, asked))
    assert plain.p_success.mean != more.p_success.mean and plain.cost.usd.mean != more.cost.usd.mean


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
