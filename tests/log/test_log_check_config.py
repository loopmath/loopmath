"""`record check` notes a run whose stages ran another model or effort than its config names: a note, not a problem."""

import json

import pytest

from loopmath import cmd
from loopmath.app import build
from loopmath.contracts import lines
from loopmath.log import FolderLog

AT = "2026-12-02T10:00:00+00:00"
EXPERIMENT = {"id": "desk", "tasks": {"ids": ["t1", "t2"]},
              "candidates": [{"name": "base", "base": True,
                              "parts": {"worker.model": "o4-mini", "worker.effort": "low", "review.model": "o4-mini",
                                        "prompt": "v1"}},
                             {"name": "big", "parts": {"worker.model": "o3"}}],
              "goal": {"kind": "best_under_cost", "score": "quality"},
              "scoring": [{"name": "quality", "scale": "fraction"}],
              "judges": [{"id": "rubric", "by": "program", "score": "quality"}]}


def a_row(ident, arm, task="t1", pair="t1#1", stages=(), **more):
    return {"schema": "loopmath.harness-runs/0.1", "id": ident, "experiment": "desk", "task_id": task, "arm": arm,
            "pair": pair, "chosen": {"by": "plan", "p": None, "predicted": None}, "status": "done",
            "stages": [{"effort": "low", "cost": {"usd": 0.01}, **s} for s in stages],
            "started_at": AT, "ended_at": AT, **more}


def worker(model, **more):
    return {"role": "worker", "model": model, **more}


@pytest.fixture
def check(tmp_path, capsys):
    app = build({"log": FolderLog}, home=tmp_path / "home")

    def run(*rows, code=0, text=False):
        (tmp_path / "e.json").write_text(json.dumps(EXPERIMENT), encoding="utf-8")
        assert cmd.main(["experiment", "define", "--file", str(tmp_path / "e.json")], app=app) == 0
        (tmp_path / "rows.jsonl").write_bytes(b"".join(lines.to_bytes(r) for r in rows))
        assert cmd.main(["record", "add", str(tmp_path / "rows.jsonl")], app=app) == 0
        capsys.readouterr()
        assert cmd.main(["record", "check", *([] if text else ["--json"])], app=app) == code
        out = capsys.readouterr().out
        return out if text else json.loads(out)
    return run


def test_runs_that_ran_their_config_have_no_note(check):
    found = check(a_row("r1", "base", stages=[worker("o4-mini"), {"role": "review", "model": "o4-mini"}]),
                  a_row("r2", "big", stages=[worker("o3"), {"role": "planner", "model": "anything"}]))
    assert found["ok"] and found["notes"] == []


def test_a_stage_that_ran_another_model_is_noted_once_for_its_candidate_and_setting(check):
    found = check(a_row("r1", "big", stages=[worker("o4-mini"), worker("o4-mini")]),
                  a_row("r2", "big", task="t2", pair="t2#1", stages=[worker("o4-mini")]),
                  a_row("r3", "base", stages=[worker("o4-mini", effort="high")]))
    assert found["ok"] and found["problems"] == []  # a note never makes the log wrong
    got = [(n["code"], n["candidate"], n["part"], n["got"], n["want"], n["runs"], n["run"]) for n in found["notes"]]
    assert got == [("stage_not_config", "base", "worker.effort", "high", "low", "1 run", "r3"),
                   ("stage_not_config", "big", "worker.model", "o4-mini", "o3", "2 runs", "r1")]


def test_the_base_parts_hold_for_a_candidate_that_does_not_change_them(check):
    found = check(a_row("r1", "big", stages=[worker("o3"), {"role": "review", "model": "gpt-x"}]))
    assert [(n["part"], n["want"]) for n in found["notes"]] == [("review.model", "o4-mini")]


def test_a_piece_is_matched_before_its_role(check):
    found = check(a_row("r1", "base", stages=[{"role": "reviewer", "piece": "worker", "model": "o4-mini"},
                                              {"role": "worker", "piece": "second", "model": "o4-mini"}]))
    assert found["notes"] == []


def test_models_are_compared_by_their_canonical_names(check):
    found = check(a_row("r1", "base", stages=[worker(" O4-Mini ")]))
    assert found["notes"] == []


def test_the_text_says_the_notes_and_record_check_exits_0(check):
    said = check(a_row("r1", "big", stages=[worker("o4-mini")]), text=True)
    assert "problems  none" in said and "notes     1" in said
    assert "1 run of big in desk ran worker.model=o4-mini, and the candidate's config says o3 (run r1)" in said


@pytest.mark.parametrize("want, got", [("openai/o3", "o3"), ("anthropic/claude-opus-5-5", "claude-opus-5-5"),
                                       ("gpt-5.4", "gpt-5.4-2026-03-05"), ("claude-opus-5-5", "claude-opus-5-5-20261101"),
                                       ("o3", "azure/o3-2026-01-31")])
def test_a_gateways_prefix_and_a_replys_date_name_the_same_model(check, want, got):
    EXPERIMENT["candidates"][1]["parts"]["worker.model"] = want
    try:
        found = check(a_row("r1", "big", stages=[worker(got)]))
    finally:
        EXPERIMENT["candidates"][1]["parts"]["worker.model"] = "o3"
    assert found["notes"] == []


def test_a_part_that_is_not_a_name_is_not_compared(check):
    parts = EXPERIMENT["candidates"][1]["parts"]
    parts.update({"worker.model": {"id": "o3", "temperature": 0}, "worker.effort": 2})
    try:
        found = check(a_row("r1", "big", stages=[worker("o4-mini", effort="high")]))
    finally:
        parts.clear()
        parts["worker.model"] = "o3"
    assert found["notes"] == []


@pytest.mark.parametrize("want, got, matches", [
    ("claude-opus-5-5", "us.anthropic.claude-opus-5-5-20261101-v1:0", True),
    ("claude-opus-5-5-2026-11-01", "publishers/anthropic/models/claude-opus-5-5@20261101", True),
    ("claude-opus-5-5@20261101", "eu.anthropic.claude-opus-5-5-20261101-v1:0", True),
    ("claude-opus-5-5[1m]", "claude-opus-5-5", True),
    ("gpt-5-4", "openai/gpt-5.4-2026-03-05", True),
    ("gpt-5-2025-08-07", "gpt-5-2026-01-01", False),
    ("claude-opus-5-5@20261101", "claude-opus-5-5-20270115", False),
    ("claude-opus-5-5", "us.anthropic.claude-sonnet-5-5-20261101-v1:0", False),
    ("claude-opus-5-5", "claude-opus-5-5[unknown]", False),
    ("model-v1:0", "model", False),
    ("deepseek-v3", "deepseek", False),
    ("gpt-4-32k", "gpt-4.32k", False),
])
def test_record_check_compares_model_identity_and_explicit_snapshots(check, monkeypatch, want, got, matches):
    monkeypatch.setitem(EXPERIMENT["candidates"][1]["parts"], "worker.model", want)
    report = check(a_row("r1", "big", stages=[worker(got)]))
    assert report["ok"] and report["problems"] == []
    assert [(n["code"], n["want"], n["got"]) for n in report["notes"]] == (
        [] if matches else [("stage_not_config", want, got)])
