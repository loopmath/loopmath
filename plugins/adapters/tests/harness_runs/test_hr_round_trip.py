"""End to end: harness2 runs folder -> `adapt harness2` -> each document attached to the log and `record add` of a
run line naming it -> the store -> the fit (`belief.fit.assemble`) and `compare.paired` on the stored base and
adopted rollouts; and a rows file -> `adapt harness-runs --rows` -> `record add` -> `compare.paired` on the stored
runs.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h2fixture as F  # noqa: E402

from adapters_cli import main  # noqa: E402
from loopmath import compare, harness_runs as HR  # noqa: E402
from loopmath.app import build  # noqa: E402
from loopmath.belief.compose import interval  # noqa: E402
from loopmath.belief.fit import assemble  # noqa: E402
from loopmath.contracts import pipeline  # noqa: E402

TASKS = ("finance/task1", "finance/task2", "legal/task3", "legal/task4")


@pytest.fixture
def imported(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HOME", str(tmp_path / "user-home"))
    (tmp_path / "user-home").mkdir()
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "no-claude"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "no-codex"))
    built = F.build(tmp_path / "runs", tasks=TASKS, variants={"judge-failed"})
    out, home, lines = tmp_path / "ocp", tmp_path / "store", tmp_path / "attached.jsonl"
    capsys.readouterr()
    assert main(["adapt", "harness2", str(built.root), "--out", str(out), "--accept-at", "1.0"]) == 0
    capsys.readouterr()
    log = build(home=home).log   # each document attached, and a run line that names it
    lines.write_text("".join(json.dumps({"schema": HR.SCHEMA, "id": d["run"]["id"], "task_id": d["run"]["task"]["id"],
                                         "status": "done", "document": {"sha256": log.attach(p.read_bytes())}}) + "\n"
                             for p in sorted(out.glob("*.ocp.json")) for d in [json.loads(p.read_text("utf-8"))]),
                     encoding="utf-8")
    assert main(["record", "add", str(lines), "--json", "--home", str(home)]) == 0
    assert json.loads(capsys.readouterr().out)["written"] == 56
    app = build(home=home)
    pipeline.refresh(app)
    return built, app.store.runs(None)


def test_fit_and_posterior_read_the_imported_runs(imported):
    """56 rollouts: every one is a user run with a cost row; the 15 judged with a score (8 bases and 7
    adopted, one judge failed) are the only rows of the score and success heads."""
    built, docs = imported
    fit = assemble([("user", d) for d in docs], fit_id="fit_round_trip", no_prior=True)   # the store's runs, as `fit`
    meta = fit.meta
    assert len(docs) == len(built.rollouts) == 56
    assert meta["runs_by_source"]["user"] == 56
    assert meta["user_labels"] == {"benchmark": 56}
    heads = meta["heads"]
    assert heads["cost"]["rows_by_source"]["user"] == 56
    scored = [r for r in built.rollouts if r.score is not None]
    assert len(scored) == 15
    assert heads["score:judge"]["rows_by_source"] == {"user": 15} and heads["score:judge"]["n_runs"] == 15
    assert heads["success"]["rows_by_source"]["user"] == 15
    assert meta["n_runs"]["user"] == 56
    assert {k: meta["scores"]["judge"][k] for k in ("scale", "better")} == {"scale": "fraction", "better": "higher"}
    state = fit.state()   # the judge score is a fraction, so its effect is reported in percentage points
    hs = state.heads["score:judge"]
    effect, display = state._effect(hs, hs.draws[0])
    pp = 100.0 * (expit(hs.center + hs.scale * hs.draws[0]) - expit(hs.center))
    assert (display.mean, display.lo, display.hi) == pytest.approx(interval(pp))
    assert (display.mean, display.lo, display.hi) != pytest.approx((effect.mean, effect.lo, effect.hi))
    shown = state.node_summary(head="score:judge")
    assert shown and all(-100.0 <= n.display.lo <= n.display.hi <= 100.0 for n in shown)


def _interval(value: dict, name: str) -> None:
    assert set(value) >= {"mean", "median", "lo", "hi", "bands"}, name
    lo, hi = value["bands"]["80"]
    lo95, hi95 = value["bands"]["95"]
    assert (lo, hi) == (value["lo"], value["hi"]), name
    assert all(math.isfinite(x) for x in (lo, hi, lo95, hi95, value["median"])), name
    assert lo95 <= lo <= value["median"] <= hi <= hi95, name


def test_compare_paired_on_base_and_adopted(imported):
    """Four tasks, two bases and two adopted rollouts each (agg and seq), all in one experiment with no pair
    key: 8 pairs on the task, 7 with both runs scored (one adopted judge failed)."""
    built, docs = imported
    arms = HR.arms(docs)
    assert len(arms["base"]) == len(arms["adopted"]) == 8
    result = compare.paired(arms["base"], arms["adopted"], rule="score:judge")
    got = result.to_dict()
    assert got["schema"] == "loopmath.compare/1"
    assert got["n_pairs"] == result.n_pairs == 7
    experiments = {d["run"]["ext"]["dev.loopmath.pair"]["experiment"] for d in docs}
    assert len(experiments) == 1   # one sweep, one experiment; keys are task:<experiment>/<task>
    exp = experiments.pop()
    assert len(got["pairs"]) == 8
    assert {p["key"] for p in got["pairs"]} == {f"task:{exp}/{t}" for t in TASKS}
    for name in ("gain", "cost_base", "cost_cand"):
        _interval(got[name], name)
    assert isinstance(got["p_better"], float) and 0.0 <= got["p_better"] <= 1.0
    usd = {r.usd for r in built.rollouts if r.arm in ("base", "adopted")}
    assert len(usd) == 1   # every base and adopted rollout cost the same here
    assert got["cost_base"]["lo"] <= usd.pop() * 1.5 and got["cost_base"]["hi"] > 0
    assert got["verdict"] in ("adopt", "reject", "more")


def test_the_pair_key_survives_the_round_trip(tmp_path, monkeypatch, capsys):
    """A row's `pair` reaches the stored run as dev.loopmath.pair, and compare pairs on it."""
    monkeypatch.setenv("HOME", str(tmp_path / "user-home"))
    (tmp_path / "user-home").mkdir()
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "no-claude"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "no-codex"))
    rows = tmp_path / "rows.jsonl"
    for j in range(3):
        for arm, score in (("base", 0.5 + 0.1 * j), ("candidate", 0.6 + 0.1 * j if j != 1 else None)):
            HR.append(rows, HR.row("ledger-1", arm=arm, pair=f"ledger-1#{j}", agent="codex", model="gpt-5.4",
                                   outcome={"score": score, "judge": "judge-x", "scale": "fraction"},
                                   cost={"usd": 0.1}, ended_at=f"2026-10-18T1{j}:00:00-07:00"))
    out, written, home = tmp_path / "ocp", tmp_path / "written.jsonl", tmp_path / "store"
    capsys.readouterr()
    assert main(["adapt", "harness-runs", str(rows), "--out", str(out), "--rows", str(written)]) == 0
    capsys.readouterr()
    assert main(["record", "add", str(written), "--json", "--home", str(home)]) == 0
    assert json.loads(capsys.readouterr().out)["written"] == 6
    app = build(home=home)
    pipeline.refresh(app)
    docs = app.store.runs(None)
    pairs = sorted((d["run"]["ext"]["dev.loopmath.pair"]["pair"], d["run"]["ext"]["dev.loopmath.pair"]["arm"])
                   for d in docs)
    assert pairs == sorted((f"ledger-1#{j}", arm) for j in range(3) for arm in ("base", "candidate"))
    arms = HR.arms(docs)
    from_docs = compare.paired(arms["base"], arms["candidate"], rule="score:judge")
    from_rows = compare.paired([r for r in HR.read(rows) if r["arm"] == "base"],
                               [r for r in HR.read(rows) if r["arm"] == "candidate"], rule="score:judge")
    assert from_docs.n_pairs == from_rows.n_pairs == 2
    keys = {p["key"] for p in from_docs.to_dict()["pairs"]}   # no experiment: the null namespace
    assert keys == {f"pair:ledger-1#{j}" for j in range(3)}
