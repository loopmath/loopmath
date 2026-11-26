"""0.3.1: three problems found in 0.3.0.

- `adapt atrium` writes its document from its own fixture (its tests left with the adapters plugin:
  plugins/adapters/tests/test_adapter_atrium.py).
- `run attempt` takes the harness and model from the run's configuration for the piece, as it already took the
  effort, so a run opened from a recommendation (or with `--set`) needs only `--piece`.
- `verify-receipts --json` prints one JSON object, for the store's receipts and for a research ledger (the ledger's
  tests left with the research plugin: plugins/research/tests/test_receipts.py).
"""

from __future__ import annotations

import json

import pytest

from loopmath.cli import main
from loopmath.store.home import Store

@pytest.fixture
def store(tmp_path, monkeypatch):
    home = tmp_path / "lm"
    monkeypatch.setenv("LOOPMATH_HOME", str(home))
    return home


def _start(capsys) -> str:
    assert main(["run", "start", "--workflow", "solo", "--set", "implement=claude-code:claude-opus-5-5:high",
                 "--source", "designed", "--type", "bug_fix", "--repo", "acme/app", "--json"]) == 0
    return json.loads(capsys.readouterr().out)["run"]


def test_run_attempt_takes_harness_and_model_from_the_configuration(store, tmp_path, capsys):
    run = _start(capsys)
    assert main(["run", "attempt", "--run", run, "--piece", "implement", "--cwd", str(tmp_path), "--json"]) == 0
    att = json.loads(capsys.readouterr().out)["attempt"]
    doc = Store(str(store)).run_doc(run)
    got = next(a for a in doc["attempts"] if a["id"] == att)
    assert (got.get("harness"), got["model"]["id"], got.get("effort")) == ("claude-code", "claude-opus-5-5", "high")


def test_run_attempt_flags_still_win(store, tmp_path, capsys):
    run = _start(capsys)
    assert main(["run", "attempt", "--run", run, "--piece", "implement", "--harness", "codex", "--model",
                 "gpt-6.1-sol", "--effort", "low", "--cwd", str(tmp_path), "--json"]) == 0
    att = json.loads(capsys.readouterr().out)["attempt"]
    got = next(a for a in Store(str(store)).run_doc(run)["attempts"] if a["id"] == att)
    assert (got.get("harness"), got["model"]["id"], got.get("effort")) == ("codex", "gpt-6.1-sol", "low")


def test_run_attempt_on_a_piece_with_no_setting_names_the_flags(store, tmp_path, capsys):
    run = _start(capsys)
    assert main(["run", "attempt", "--run", run, "--piece", "review", "--cwd", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert "a new attempt needs --harness, --model" in err and "review" in err


def test_verify_receipts_json_on_the_store(store, capsys):
    assert main(["verify-receipts", "--json"]) == 0
    obj = json.loads(capsys.readouterr().out)
    assert obj["schema"] == "loopmath.verify-receipts/1" and obj["ok"] is True
    assert (obj["checked"], obj["scored"], obj["waiting"], obj["failed"]) == (0, 0, 0, [])
    assert obj["message"].startswith("OK: no receipts yet")
