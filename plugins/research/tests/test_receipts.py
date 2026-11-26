"""Contract tests for ``loopmath research verify-receipts`` (a research ledger; until the research plugin,
``loopmath verify-receipts LEDGER``)."""

import hashlib
import json
from pathlib import Path

from research_cli import main


def _fixture(tmp_path, rows):
    prereg = tmp_path / "PREREG.md"
    prereg.write_text("# Frozen experiment\n", encoding="utf-8")
    digest = hashlib.sha256(prereg.read_bytes()).hexdigest()
    (tmp_path / "FROZEN.txt").write_text(f"{digest}  {prereg.name}\n", encoding="utf-8")
    ledger = tmp_path / "e2-receipts.jsonl"
    ledger.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return ledger, prereg


def _row(timestamp, spend, *, task="T10", arm="X", cap=1):
    return {
        "timestamp": timestamp,
        "task": task,
        "arm": arm,
        "spend_usd": spend,
        "cap_usd": cap,
    }


def test_clean_ledger_prints_ok_summary(tmp_path, capsys):
    ledger, _ = _fixture(
        tmp_path,
        [
            _row("2026-08-31T10:00:00Z", 0.25),
            _row("2026-08-31T10:01:00+00:00", 0.50),
            _row("2026-08-31T10:02:00Z", 1.00, task="T11", arm="Y", cap=2),
        ],
    )

    assert main(["research", "verify-receipts", str(ledger)]) == 0
    assert capsys.readouterr().out == (
        "OK: 3 receipts, 2 task-arms, $1.75 spend; "
        "prereg hash verified (PREREG.md)\n"
    )


def test_tampered_prereg_reports_hash_mismatch(tmp_path, capsys):
    ledger, prereg = _fixture(tmp_path, [_row("2026-08-31T10:00:00Z", 0.25)])
    prereg.write_text("tampered\n", encoding="utf-8")

    assert main(["research", "verify-receipts", str(ledger)]) == 1
    assert capsys.readouterr().out == "FAIL: prereg hash mismatch for PREREG.md\n"


def test_cumulative_task_arm_spend_over_cap_is_first_violation(tmp_path, capsys):
    ledger, _ = _fixture(
        tmp_path,
        [
            _row("2026-08-31T10:00:00Z", 0.60),
            _row("2026-08-31T10:01:00Z", 0.41),
        ],
    )

    assert main(["research", "verify-receipts", str(ledger)]) == 1
    assert capsys.readouterr().out == (
        "FAIL: line 2: task-arm T10/X spend $1.01 exceeds cap $1.00\n"
    )


def test_out_of_order_timestamp_is_first_violation(tmp_path, capsys):
    ledger, _ = _fixture(
        tmp_path,
        [
            _row("2026-08-31T10:01:00Z", 0.25),
            _row("2026-08-31T10:00:00Z", 0.25),
        ],
    )

    assert main(["research", "verify-receipts", str(ledger)]) == 1
    assert capsys.readouterr().out == (
        "FAIL: line 2: timestamp 2026-08-31T10:00:00Z is before "
        "line 1 timestamp 2026-08-31T10:01:00Z\n"
    )


def test_schema_violation_is_reported_with_line_number(tmp_path, capsys):
    ledger, _ = _fixture(tmp_path, [{"timestamp": "2026-08-31T10:00:00Z"}])

    assert main(["research", "verify-receipts", str(ledger)]) == 1
    assert capsys.readouterr().out == "FAIL: line 1: missing required field 'arm'\n"


def _ledger(tmp_path: Path, tamper: bool = False) -> Path:
    prereg = tmp_path / "PREREG.md"
    prereg.write_text("# Frozen experiment\n", encoding="utf-8")
    digest = hashlib.sha256(prereg.read_bytes()).hexdigest()
    (tmp_path / "FROZEN.txt").write_text(f"{digest}  {prereg.name}\n", encoding="utf-8")
    if tamper:
        prereg.write_text("tampered\n", encoding="utf-8")
    ledger = tmp_path / "e2-receipts.jsonl"
    ledger.write_text(json.dumps({"timestamp": "2026-08-31T10:00:00Z", "task": "T10", "arm": "X",
                                  "spend_usd": 0.25, "cap_usd": 1}) + "\n", encoding="utf-8")
    return ledger


def test_verify_receipts_json_on_a_ledger(tmp_path, capsys):
    assert main(["research", "verify-receipts", str(_ledger(tmp_path)), "--json"]) == 0
    obj = json.loads(capsys.readouterr().out)
    assert obj["ok"] is True and obj["ledger"]["receipts"] == 1 and obj["ledger"]["spend_usd"] == 0.25
    assert obj["message"].startswith("OK: 1 receipts")


def test_verify_receipts_json_on_a_bad_ledger(tmp_path, capsys):
    assert main(["research", "verify-receipts", str(_ledger(tmp_path, tamper=True)), "--json"]) == 1
    obj = json.loads(capsys.readouterr().out)
    assert obj["ok"] is False and obj["exit"] == 1 and obj["message"] == "FAIL: prereg hash mismatch for PREREG.md"


def test_verify_receipts_text_is_unchanged(tmp_path, capsys):
    assert main(["research", "verify-receipts", str(_ledger(tmp_path))]) == 0
    assert capsys.readouterr().out == "OK: 1 receipts, 1 task-arms, $0.25 spend; prereg hash verified (PREREG.md)\n"


def test_a_ledger_that_is_not_there_cannot_be_read(tmp_path, capsys, monkeypatch):
    """Until the research plugin, the end of tests/store/test_v024_store.py's verify-receipts test."""
    monkeypatch.chdir(tmp_path)
    assert main(["research", "verify-receipts", "e2-receipts.jsonl"]) == 1
    assert "cannot read ledger" in capsys.readouterr().out
