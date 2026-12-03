"""Strategy adaptive-blocks (the default for new frontiers) and the resume of kg+random frontiers. The tests of its
math are in `tests/decide/test_decide_math.py`."""

import copy
import hashlib
import json
import math
import pathlib
import shutil

import numpy as np
import pytest

from loopmath import price
from loopmath.frontier import blocks, commands as C, record as R, state
from loopmath.store.commands import UserError
from loopmath.store.home import Store

DATA = pathlib.Path(__file__).parent / "data" / "kg-random-0-4-5"
# The price table shipped with loopmath when the fixture was written: the bytes of src/loopmath/prices.toml at
# commit 7e75f22 (0.4.3), unchanged through v0.4.5. The fixture's frontier names it "shipped" with this digest.
PRICES = DATA / "prices.toml"
PRICES_SHA256 = "d2dd2f26b642ec94df55416a3b5155830d0ffd0054427ddeb95966edac7743f0"
# The fixture's report was written on another runtime. Measured 2026-11-26 on Python 3.14.7, NumPy 2.5.2, arm64,
# with the table above: v0.4.5 replayed and this code give the same values; every trial and every other report value
# equals the fixture, and the seven floats in NEAR (setting, field, index) differ from it by 1 to 25 ulps of the
# fixture's value, the most at settings[2].pass_interval[0]. Only those seven get a tolerance, REPORT_ULPS, four
# times the largest gap; every other value stays exact.
REPORT_ULPS = 100
NEAR = ((0, "pass_interval", 0), (0, "pass_rate", None), (2, "cost_interval", 0), (2, "cost_interval", 1),
        (2, "pass_interval", 0), (2, "pass_interval", 1), (2, "pass_rate", None))
SETTINGS = [dict(name="opus-high", model="claude-opus-4-7", effort="high"),
            dict(name="haiku-low", model="claude-haiku-5-5", effort="low"),
            dict(name="fake-high", model="fake-1", effort="high")]


def make(tmp_path, n_tasks=12, budget=300.0, **kw):
    store = Store(tmp_path / "store")
    tasks = [{"id": f"task-{i}"} for i in range(n_tasks)]
    kw.setdefault("seed", 5)
    return store, C.initialize(store, tasks, [dict(s) for s in SETTINGS], budget, **kw)


def outcome(rec, t):
    """A fixed outcome per (setting, task, earlier runs of the pair), so that the order of recording is free."""
    s, u = t["setting"], t["task"]
    k = sum(x["state"] == "recorded" and x["setting"] == s and x["task"] == u for x in rec["trials"])
    return int((3 * s + u + k) % 4 != 0), 0.5 + s + 0.05 * u


def tell(store, frontier, trial, rec=None):
    rec = rec or R.load(store, frontier)
    passed, usd = outcome(rec, trial)
    C.tell(store, frontier, trial["trial"], passed=passed, usd=usd)


def run_blocks(store, frontier, n):
    out = []
    for _ in range(n):
        _, trials = C.ask(store, frontier)
        out.append(trials)
        for t in trials:
            tell(store, frontier, t)
    return out


def decision(trials):
    return [(t["setting"], t["task"], t["p_task"], t["explore"], t["support"], t["pos"], t["why"]) for t in trials]


# ---- the default and its settings

def test_new_frontiers_default_to_adaptive_blocks(tmp_path):
    store, rec = make(tmp_path)
    assert rec["strategy"] == C.DEFAULT_STRATEGY == "adaptive-blocks"
    assert rec["cost_model"] == "frontier-separate"
    assert rec["config"]["policy"] == dict(tasks="chosen", pair_cap=4, q0=0.2, explore=0.1, refit_every=20)
    assert rec["config"]["run_budgets"] == np.round(np.geomspace(0.0145, 26.5, 36), 6).tolist()


@pytest.mark.parametrize("kw, message", [
    (dict(policy={"pair_cap": 0}), "pair_cap"),
    (dict(policy={"tasks": "random"}), "tasks"),
    (dict(policy={"kappa": 1.0}), "unknown"),
    (dict(policy={"q0": 0.6}), "q0"),
    (dict(run_budgets=[1.0, 0.5]), "increasing"),
    (dict(cost_model="frontier"), "takes cost model"),
    (dict(strategy="kg+random", policy={"pair_cap": 2}), "apply to"),
    (dict(strategy="kg+random", cost_model="frontier-separate"), "takes cost model"),
])
def test_init_refuses_bad_settings(tmp_path, kw, message):
    with pytest.raises(UserError, match=message):
        make(tmp_path, **kw)


# ---- the pair cap

def test_pair_cap_holds_and_ends_the_frontier(tmp_path):
    store, rec = make(tmp_path, n_tasks=3, budget=1000.0, policy={"pair_cap": 2})
    frontier = rec["frontier"]
    with pytest.raises(UserError, match="no next trial"):
        for _ in range(40):
            _, trials = C.ask(store, frontier)
            for t in trials:
                tell(store, frontier, t)
    rec = R.load(store, frontier)
    counts = np.zeros((3, 3), int)
    for t in rec["trials"]:
        counts[t["setting"], t["task"]] += 1
    assert (counts == 2).all()                           # every pair to the cap and no further


def test_study_mode_respects_the_pool_and_the_cell_cap(tmp_path):
    cells = [[1, 0, 5], [2, 2, 2], [0, 0, 1]]
    store, rec = make(tmp_path, n_tasks=3, budget=1000.0, mode="study", config=dict(cell_n=cells, cell_cap=4))
    frontier = rec["frontier"]
    with pytest.raises(UserError, match="no next trial"):
        for _ in range(40):
            _, trials = C.ask(store, frontier)
            for t in trials:
                tell(store, frontier, t)
    counts = np.zeros((3, 3), int)
    for t in R.load(store, frontier)["trials"]:
        counts[t["setting"], t["task"]] += 1
    np.testing.assert_array_equal(counts, np.minimum(cells, 4))


# ---- next, record, report

def test_next_hands_out_one_block_and_record_takes_part_of_it(tmp_path):
    store, rec = make(tmp_path, n_tasks=40, budget=2000.0)
    frontier = rec["frontier"]
    with pytest.raises(UserError, match="one block"):
        C.ask(store, frontier, k=2)
    blocks_ = run_blocks(store, frontier, 12)
    _, trials = C.ask(store, frontier)
    while len(trials) < 3:
        tell(store, frontier, trials[0])
        _, trials = C.ask(store, frontier)
    first = [t["trial"] for t in trials]
    tell(store, frontier, trials[1])
    view = C.report(store, frontier)                     # a report in the middle of a block
    assert view["pending"] == len(first) - 1
    _, again = C.ask(store, frontier)
    assert [t["trial"] for t in again] == first[:1] + first[2:]
    assert len({t["block"] for t in again}) == 1 and blocks_


def test_order_of_recording_and_reports_does_not_change_the_next_block(tmp_path):
    a_store, a = make(tmp_path / "a", n_tasks=30, budget=2000.0)
    b_store, b = make(tmp_path / "b", n_tasks=30, budget=2000.0)
    for _ in range(10):
        _, ta = C.ask(a_store, a["frontier"])
        _, tb = C.ask(b_store, b["frontier"])
        assert decision(ta) == decision(tb)
        rec = R.load(a_store, a["frontier"])
        for t in ta:
            tell(a_store, a["frontier"], t, rec)
            C.report(a_store, a["frontier"], draws=200)
        rec = R.load(b_store, b["frontier"])
        for t in reversed(tb):
            tell(b_store, b["frontier"], t, rec)


def test_report_keeps_every_key_and_adds_the_budget_view(tmp_path):
    store, rec = make(tmp_path)
    run_blocks(store, rec["frontier"], 4)
    view = C.report(store, rec["frontier"])
    old = {"frontier", "probability_label", "p_match", "settings", "budget_usd", "spend_usd", "pending", "refits"}
    assert old <= set(view) and {"strategy", "budgets", "misfit"} <= set(view)
    assert {"name", "on_frontier", "p_frontier", "pass_rate", "pass_interval", "cost_usd", "cost_interval",
            "runs"} <= set(view["settings"][0])
    assert len(view["budgets"]) == 36
    rows = [r for r in view["budgets"] if r["pick"] is not None]
    assert rows and all(0.0 <= r["p_fit"] <= 1.0 and r["cost_usd"] <= r["budget_usd"] for r in rows)
    lines = C.report_lines(view)
    assert lines[1].endswith(C.PROBABILITY_LABEL) and any(line.startswith("USD/run budget") for line in lines)
    assert lines[-1].startswith("misfit test:")
    json.dumps(view)
    belief = C.rebuild(store, R.load(store, rec["frontier"]))
    assert belief.last_full <= belief.n_runs             # the report refits a copy, never the saved state


# ---- resume


@pytest.mark.parametrize("rule,expected", [
    ("chosen", [[(2, 0)], [(1, 0)], [(0, 0)]]),
    ("balanced", [[(2, 6)], [(1, 2)], [(0, t) for t in (3, 1, 5, 6, 4, 0, 2, 8)]]),
])
def test_resume_from_051_keeps_legacy_prices_and_blocks(tmp_path, rule, expected):
    # Requests from 0163ca6, with an unrecognized GPT spelling and an unpriced model.
    settings = [dict(name=n, model=m, effort="high") for n, m in
                (("base", "claude-opus-4-7"), ("dated", "gpt-5-4"), ("unknown", "no-such-model"))]
    store = Store(tmp_path / "store")
    rec = C.initialize(store, [{"id": f"task-{i}"} for i in range(9)], settings, 500, seed=5, policy={"tasks": rule})
    current = C._new_belief(rec).cost.anchor
    assert rec["config"]["planner_version"] == 2
    np.testing.assert_allclose(current[2], np.sqrt(current[0] * current[1]))
    assert current[1] != 1.0 and C._block_policy(rec).rtol == blocks.SCORE_RTOL
    del rec["config"]["planner_version"]
    rec["fingerprint"] = state.fingerprint(rec)
    R.save(store, rec)
    assert C._block_policy(rec).rtol == 0
    np.testing.assert_array_equal(C._new_belief(rec).cost.anchor[1:], [1., 1.])
    for step in expected:
        _, trials = C.ask(store, rec["frontier"])
        assert [(t["setting"], t["task"]) for t in trials] == step
        for trial in trials:
            C.tell(store, rec["frontier"], trial["trial"], passed=int(trial["task"] % 3 != 0),
                   usd=0.6 + 0.1 * trial["setting"])
        saved = R.load(store, rec["frontier"])
        np.testing.assert_array_equal(C.rebuild(store, saved).c(), C.rebuild(store, saved, cache=False).c())


def test_resume_rejects_an_unknown_planner_version(tmp_path):
    store, rec = make(tmp_path)
    rec["config"]["planner_version"] = C.PLANNER_VERSION + 1
    rec["fingerprint"] = state.fingerprint(rec)
    R.save(store, rec)
    with pytest.raises(UserError, match="unsupported planner version"):
        C.ask(store, rec["frontier"])


def test_kg_random_frontier_reports_the_hint_only_for_the_new_planner(tmp_path):
    store = Store(tmp_path / "store")
    settings = [dict(name="mine", model="unpriced-model", cost_hint=7.5),
                dict(name="other", model="another-unpriced-model")]
    rec = C.initialize(store, [{"id": "task"}], settings, 100, strategy="kg+random", cost_model="frontier")
    frontier = rec["frontier"]
    assert [s["cost_usd"] for s in C.report(store, frontier)["settings"]] == pytest.approx([7.5, 7.5])
    del rec["config"]["planner_version"]
    rec["fingerprint"] = state.fingerprint(rec)
    R.save(store, rec)
    assert [s["cost_usd"] for s in C.report(store, frontier)["settings"]] == pytest.approx([1., 1.])


def _restore_fixture(tmp_path):
    expected = json.loads((DATA / "expected.json").read_text())
    store = Store(tmp_path / "store")
    store.ensure()
    path = R.frontier_path(store, expected["frontier"])
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(DATA / "frontier.json", path)
    return store, expected


def _use_fixture_prices(monkeypatch):
    """Read "shipped" as the fixture's own price table, so a later change to the package table cannot move the
    resume. The frontier's own digest check still runs, on these bytes."""
    assert hashlib.sha256(PRICES.read_bytes()).hexdigest() == PRICES_SHA256
    monkeypatch.setattr(price, "DEFAULT_PRICES", PRICES)
    digest = C._prices_digest
    monkeypatch.setattr(C, "_prices_digest", lambda prices: digest(PRICES if prices == "shipped" else prices))


def _settle_near(view, report):
    """Check each float in NEAR within REPORT_ULPS units in the last place of the fixture's value, then give it the
    fixture's value, so that the exact comparison of the whole report that follows covers everything else."""
    for s, field, j in NEAR:
        got, want, key = view["settings"][s], report["settings"][s], field
        if j is not None:
            got, want, key = got[field], want[field], j
        assert type(got[key]) is float and type(want[key]) is float, (s, field, j)
        assert abs(got[key] - want[key]) <= REPORT_ULPS * math.ulp(want[key]), (s, field, j, got[key], want[key])
        got[key] = want[key]


def test_kg_random_frontier_from_0_4_5_resumes_with_exact_trials_and_report_floats_within_ulps(tmp_path, monkeypatch):
    _use_fixture_prices(monkeypatch)
    store, expected = _restore_fixture(tmp_path)
    frontier = expected["frontier"]
    assert expected["version"] == "0.4.5"
    i = 0
    for step in range(4):
        _, trials = C.ask(store, frontier, k=3 if step == 2 else 1)
        for t in trials:
            want = expected["after"][i]
            got = dict(setting=t["setting"], task=t["task"], p_task=t["p_task"], predicted_usd=t["predicted_usd"],
                       why=t["why"])
            assert got == {k: want[k] for k in got}
            C.tell(store, frontier, t["trial"], passed=want["passed"], usd=want["usd"])
            i += 1
    assert i == len(expected["after"])
    view = json.loads(json.dumps(C.report(store, frontier)))
    _settle_near(view, expected["report"])
    for key, want in expected["report"].items():
        assert view[key] == want, key
    assert view["strategy"] == "kg+random" and view["note"] == C.NEWER_STRATEGY_NOTE
    lines = C.report_lines(view)
    assert lines[-1] == f"note: {C.NEWER_STRATEGY_NOTE}"


def test_snapshots_from_other_package_versions_are_rebuilt(tmp_path, monkeypatch):
    store, expected = _restore_fixture(tmp_path)
    rec = R.load(store, expected["frontier"])
    cached = C.rebuild(store, rec)
    applied = []
    apply = C._apply
    monkeypatch.setattr(C, "_apply", lambda *a: applied.append(1) or apply(*a))
    C.rebuild(store, rec)
    assert not applied                                   # same version: the snapshot covers every trial
    monkeypatch.setattr(C, "__version__", "0.0.0")
    rebuilt = C.rebuild(store, rec)
    assert len(applied) == sum(t["state"] == "recorded" for t in rec["trials"])
    for field in ("m", "Sq", "mc", "Sc", "sig2", "nst"):
        np.testing.assert_array_equal(getattr(cached, field), getattr(rebuilt, field))


def _state(belief):
    return dict(z=belief.post.z, Cz=belief.post.Cz, a=belief.post.a, mc=belief.cost.mc, Sc=belief.cost.Sc,
                sig2=belief.cost.sig2, logm=belief.monitor.logm, mem=belief.monitor.mem, n=belief.n,
                q=belief.q(), c=belief.c())


def test_adaptive_blocks_resume_from_snapshot_scratch_or_corrupt_cache(tmp_path):
    store, rec = make(tmp_path, n_tasks=30, budget=2000.0)
    frontier = rec["frontier"]
    run_blocks(store, frontier, 9)
    rec = R.load(store, frontier)
    cached, scratch = C.rebuild(store, rec), C.rebuild(store, rec, cache=False)
    assert cached.refits == scratch.refits and cached.n_runs == scratch.n_runs
    for k, v in _state(cached).items():
        np.testing.assert_array_equal(v, _state(scratch)[k], err_msg=k)
    saved = copy.deepcopy(rec)
    _, first = C.ask(store, frontier)
    R.save(store, saved)
    C._snapshot_path(store, saved).write_bytes(b"invalid snapshot")
    _, second = C.ask(store, frontier)
    assert decision(first) == decision(second)
    R.save(store, saved)
    done = [t for g in C._blocks(saved)[0] for t in g]
    assert C._load_block_snapshot(store, saved, done)[0] == len(done)
    with pytest.MonkeyPatch.context() as mp:            # a snapshot from another model version is not read
        mp.setitem(C.MODEL_VERSIONS, "adaptive-blocks", "other/0")
        assert C._load_block_snapshot(store, saved, done) == (0, None)
        _, third = C.ask(store, frontier)
    assert decision(first) == decision(third)


def test_a_frontier_never_changes_strategy(tmp_path):
    store, rec = make(tmp_path)
    with pytest.raises(UserError, match="changed strategy"):
        C.ask(store, rec["frontier"], strategy="kg+random")
    old_store, old = make(tmp_path / "old", strategy="kg+random")
    with pytest.raises(UserError, match="changed strategy"):
        C.ask(old_store, old["frontier"], strategy="adaptive-blocks")


def test_initialize_stores_a_given_task_rule_pair_cap_and_run_budget_grid(tmp_path):
    """What the removed `frontier init --task-rule balanced --pair-cap 2 --run-budgets 0.1:10:5` handed to
    initialize reaches the saved frontier. The refusal of a pair cap under kg+random is in
    test_init_refuses_bad_settings."""
    store, rec = make(tmp_path, n_tasks=6, budget=100.0, policy={"tasks": "balanced", "pair_cap": 2},
                      run_budgets=blocks.budget_grid(0.1, 10, 5))
    rec = R.load(store, rec["frontier"])
    assert rec["config"]["policy"]["tasks"] == "balanced" and rec["config"]["policy"]["pair_cap"] == 2
    assert rec["config"]["run_budgets"] == blocks.budget_grid(0.1, 10, 5)
