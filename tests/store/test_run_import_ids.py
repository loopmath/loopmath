"""Run ids with a colon (`pi-adapt:...`, as the adapters plugin mints) import.

The store keeps the id in the document and maps it to a file name (`store/run_names.py`), and the stored runs read
back through every reader of run files. The chain `adapt` -> `ocp migrate` -> `run import --finish` on every adapter
fixture and on `graph --format run` left with the adapters plugin
(plugins/adapters/tests/test_run_import_ids_adapters.py).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from store_helpers import cli, task, usual_config

from loopmath.store import Store
from loopmath.store import fitjob
from loopmath.store.run_names import file_name, file_stem, run_id
from loopmath.types import DEFAULT_RULE


@pytest.fixture
def spawned(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(fitjob, "spawn_fit", lambda home, **kw: calls.append(str(home)) or {"started": True, "pid": 0})
    return calls


# ---------------------------------------------------------------- the name map
@pytest.mark.parametrize("run", ["run_01ABC", "rq-a02", "x.y-z_9", "a" * 200])
def test_ids_that_were_valid_before_keep_their_file_names(run):
    assert file_stem(run) == run and run_id(run) == run


@pytest.mark.parametrize("run", ["pi-adapt:0ec5a6012805f8b22549006a", "loopmath-graph:qm-raid", "a:b", "a%3Ab",
                                 "a/../../b", "work space", "café:1", "a%"])
def test_the_map_is_one_to_one_and_reversible(run):
    stem = file_stem(run)
    assert stem is not None and run_id(stem) == run
    assert "/" not in stem and ":" not in stem and " " not in stem


def test_no_collisions_between_escaped_and_plain_ids():
    ids = ["a:b", "a_b", "a%3Ab", "a%b", "a-b", "a.b", "A:b"]
    stems = [file_stem(i) for i in ids]
    assert len(set(stems)) == len(ids)
    assert file_stem("a:b") == "a%3Ab" and file_stem("a%3Ab") == "a%253Ab"


@pytest.mark.parametrize("run", ["", ".", "..", ":x", "-x", ".hidden", "a\nb", "a\x00b", "a" * 201, "a" + ":" * 67, None, 7])
def test_ids_that_cannot_be_stored(run):
    assert file_stem(run) is None
    assert file_name(run) == ".not-a-run-id.ocp.json"


def test_the_store_refuses_an_unusable_id_with_the_rule(tmp_path):
    doc = _store_doc(tmp_path / "src", "run-x")
    doc["run"]["id"] = "bad\nid"
    with pytest.raises(Exception, match="starts with a letter or digit, has no control characters"):
        Store(tmp_path / "lm").import_run(doc)


def test_a_producer_capability_false_for_what_the_store_adds_is_lifted_and_kept(capsys, tmp_path, spawned):
    doc = _store_doc(tmp_path / "src", "orch:cap")
    doc["producer"] = {"name": "someone", "capabilities": {"events": False, "outcome_evidence": False, "signals": False,
                                                             "cost_usd": False}}
    doc.pop("events", None)
    path = tmp_path / "cap.ocp.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    code, out, err = cli(capsys, tmp_path / "lm", "run", "import", str(path), "--finish", "--no-fit", "--json")
    assert code == 0, err
    stored = Store(tmp_path / "lm").run_doc("orch:cap")
    caps = stored["producer"]["capabilities"]
    assert caps["events"] is True and caps["outcome_evidence"] is True and caps["signals"] is True
    assert caps["cost_usd"] is False  # the store adds no cost here, so the producer's promise stands
    assert stored["run"]["ext"]["dev.loopmath.import"].pop("content")["digest"].startswith("sha256:")
    assert stored["run"]["ext"]["dev.loopmath.import"] == {"capabilities_false": ["events", "outcome_evidence", "signals"],
                                                          "stored_by": "run import"}  # 0.2.7 marks what run import stored


# ---------------------------------------------------------------- reading an imported `:` run back
def _store_doc(src_home: Path, rid: str) -> dict:
    """A full run document written by the store (task, configuration with settings), renamed to `rid`."""
    store = Store(src_home)
    made = store.new_run(task(), usual_config(), source="usual", rec=None, slate=None, rule=DEFAULT_RULE,
                         base_commit=None, started_at="2026-09-20T10:00:00-07:00")
    doc = store.run_doc(made)
    doc["run"]["id"] = rid
    return doc


def test_an_imported_colon_run_reads_back_through_every_reader(capsys, tmp_path, spawned):
    from loopmath.builder import context
    from loopmath.recommend import storeread
    from loopmath.views import posterior, runs as runs_view

    rid = "orch:run-1"
    doc = _store_doc(tmp_path / "src", rid)
    cfg_id = doc["run"]["configuration"]["id"]
    path = tmp_path / "orch.ocp.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    home = tmp_path / "lm"
    code, out, err = cli(capsys, home, "run", "import", str(path), "--finish", "--no-fit")
    assert code == 0, err

    code, one, err = cli(capsys, home, "runs", "--run", rid, "--json")
    assert code == 0, err
    assert rid in json.dumps(one)
    assert rid in [d["run"]["id"] for d in runs_view.load_docs(Store(home))]
    code, status, err = cli(capsys, home, "status", "--json")
    assert code == 0 and not [h for h in status.get("health", []) if h.get("code", "").startswith("index_")], status
    model = next(iter(usual_config().settings.values())).model
    assert any(m == model for _, m, _ in storeread.model_habits(home))
    assert storeread.find_config(home, cfg_id) is not None
    found, level = storeread.recorded_configs(home, "feature", "acme/web")
    assert [c.id for c, _ in found] == [cfg_id] and level == "repo"
    assert [c.id for c, _ in context.recorded_runs(home)] == [cfg_id]
    assert posterior._run_config(home, rid, cfg_id) is not None


def test_a_receipt_naming_a_colon_run_verifies(capsys, tmp_path, spawned):
    """verify-receipts holds a receipt's run to the store's run id rule (`:` included), not the old file-name rule."""
    from loopmath import cli as loopmath_cli

    rid = "orch:run-2"
    path = tmp_path / "orch.ocp.json"
    path.write_text(json.dumps(_store_doc(tmp_path / "src", rid)), encoding="utf-8")
    home = tmp_path / "lm"
    code, out, err = cli(capsys, home, "run", "import", str(path), "--finish", "--no-fit")
    assert code == 0, err
    interval = {"mean": 1.0, "lo": 0.5, "hi": 2.0, "level": 0.8}
    Store(home).write_receipt({"id": "rct_colon", "rec": None, "run": rid, "fit": "fit_1",
                               "before": {"p_success": {"mean": 0.7}, "cost": {"usd": interval}}})
    code = loopmath_cli.main(["verify-receipts", "--home", str(home)])
    out = capsys.readouterr().out
    assert code == 0 and out.startswith("OK: 1 receipt(s)") and "1 waiting" in out, out
    assert "names no valid run" not in out


def test_the_finish_hint_names_the_escaped_run_file():
    """With more than five warnings the summary points at the stored file, which escapes the `:`."""
    from loopmath.store.commands import _finish_lines

    res = {"run": "pi-adapt:827e", "matched": {"verified": 0, "heuristic": 0, "unmatched": []},
           "cost": {"usd": 1.0, "tokens": 10, "attempts_not_costed": 0}, "receipt": None, "fit": {},
           "validation": {"warnings": [{"code": "W180", "path": "$", "message": "m"}] * 7}}
    hint = [line for line in _finish_lines(res) if "ocp validate" in line]
    assert hint == ["  and 2 more: loopmath ocp validate on runs/pi-adapt%3A827e.ocp.json in the store"]
