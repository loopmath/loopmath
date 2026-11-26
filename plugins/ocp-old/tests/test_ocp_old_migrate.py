"""`loopmath ocp-old migrate`: OCP v0.1 and v0.2 documents and contract v3 run files to v0.3, or to v0.4. These tests
drove `loopmath ocp migrate` until the command left the core (tests/ocp/test_cli_ocp.py, tests/ocp/test_migrate.py
and tests/ocp/test_checker_review_cases.py), and the migration they check is the core's (`loopmath.ocp.migrate`)."""

from __future__ import annotations

import json

import pytest
from ocp._common import EXAMPLES, MIGRATE_GOLDEN, example, load
from ocp_old_cli import main

from loopmath.ocp import conformance
from loopmath.ocp.migrate import MIGRATION_KEY


def run(capsys, *argv):
    code = main(list(argv))
    out, err = capsys.readouterr()
    return code, out, err


_cli = run


def errors(doc):
    return [f for f in conformance.validate_doc(doc) if f.level == "error"]


def _validate(capsys, paths) -> tuple[int, str]:
    """One `loopmath ocp validate` over all the files a migration wrote, which runs the rules across files too
    (E194); the core's command line has that command."""
    from loopmath.cli import main as core_main

    code = core_main(["ocp", "validate", *map(str, paths)])
    return code, capsys.readouterr().out


def test_migrate_to_stdout(capsys):
    code, out, err = run(capsys, "ocp-old", "migrate", str(MIGRATE_GOLDEN / "labeled-v02.ocp.json"))
    assert code == 0 and err == ""
    migrated = json.loads(out)
    assert migrated["ocp"] == "0.3" and migrated["run"]["task"]["id"] == "tsk_widget_since"


def test_migrate_out_dir_writes_one_file_per_input(capsys, tmp_path):
    inputs = [MIGRATE_GOLDEN / "contract-v3.run.json", MIGRATE_GOLDEN / "minimal-v01.ocp.json"]
    code, out, _ = run(capsys, "ocp-old", "migrate", *map(str, inputs), "--out", str(tmp_path / "out"))
    assert code == 0 and out.count("PASS") == 2
    written = sorted(p.name for p in (tmp_path / "out").iterdir())
    assert written == ["contract-v3.run.ocp.json", "minimal-v01.ocp.json"]
    code, _ = _validate(capsys, [tmp_path / "out" / n for n in written])
    assert code == 0


def test_the_written_files_are_checked_together(capsys, tmp_path):
    """The review's probe (round 1): two documents, each valid alone, whose slate members disagree on their task.
    `ocp validate` over both files exits 1 with E194, so the check above refuses them."""
    from ocp.test_rules_v03 import _pair

    paths = []
    for doc in _pair(task_b="tsk_other"):
        paths.append(tmp_path / f"{doc['run']['id']}.ocp.json")
        paths[-1].write_text(json.dumps(doc), encoding="utf-8")
    assert all(errors(load(p)) == [] for p in paths)  # each alone passes
    code, out = _validate(capsys, paths)
    assert code == 1 and "E194" in out


def test_migrate_never_overwrites_an_input(capsys, tmp_path):
    source = tmp_path / "run.ocp.json"
    source.write_text((MIGRATE_GOLDEN / "minimal-v01.ocp.json").read_text())
    before = source.read_text()
    code, _, err = run(capsys, "ocp-old", "migrate", str(source), "--out", str(tmp_path))
    assert code == 1 and "overwrite" in err
    assert source.read_text() == before


def test_migrate_several_files_need_out_or_json(capsys):
    inputs = [str(MIGRATE_GOLDEN / "minimal-v01.ocp.json"), str(MIGRATE_GOLDEN / "swarm-v02.ocp.json")]
    code, _, err = run(capsys, "ocp-old", "migrate", *inputs)
    assert code == 1 and "--out" in err
    code, out, _ = run(capsys, "ocp-old", "migrate", "--json", *inputs)
    payload = json.loads(out)
    assert code == 0 and payload["schema"] == "loopmath.ocp.migrate/1" and payload["ok"] is True  # one object
    assert [f["from"] for f in payload["files"]] == ["0.1", "0.2"]
    assert all(f["doc"]["ocp"] == "0.3" for f in payload["files"])


def test_migrate_reports_unreadable_and_missing_inputs(capsys, tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    future = tmp_path / "future.json"
    future.write_text(json.dumps({"ocp": "0.9"}))
    code, out, _ = run(capsys, "ocp-old", "migrate", "--json", str(bad), str(future))
    payload = json.loads(out)
    assert code == 1 and [f["ok"] for f in payload["files"]] == [False, False]
    assert "cannot read JSON" in payload["files"][0]["error"] and "0.9" in payload["files"][1]["error"]
    code, _, _ = run(capsys, "ocp-old", "migrate", "--json", str(tmp_path / "missing.json"))
    assert code == 2


def test_migrate_says_when_a_file_is_not_ocp(capsys, tmp_path):
    path = tmp_path / "MANIFEST.json"
    path.write_text(json.dumps({"runs": 3}))
    code, _, err = run(capsys, "ocp-old", "migrate", str(path))
    assert code == 1 and "None" not in err
    assert "not an OCP document (no 'ocp' version field) or a contract run file" in err


def test_migrate_names_both_inputs_that_would_share_an_output(capsys, tmp_path):
    inputs = [tmp_path / name / "swarm-a.ocp.json" for name in ("night", "viz")]
    for path in inputs:
        path.parent.mkdir()
        path.write_text((EXAMPLES / "swarm-v02.ocp.json").read_text())
    code, _, err = run(capsys, "ocp-old", "migrate", "--out", str(tmp_path / "out"), *map(str, inputs))
    assert code == 1 and f"{inputs[0]} and {inputs[1]} would both be written to" in err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("path", [EXAMPLES / "swarm-v02.ocp.json", EXAMPLES / "v0.3" / "full-fields.ocp.json"],
                         ids=lambda p: p.name)
def test_cli_migrate_to_v04_is_valid_and_idempotent(capsys, tmp_path, path):
    code, out, err = _cli(capsys, "ocp-old", "migrate", "--to", "0.4", str(path))
    assert code == 0, err
    migrated = json.loads(out)
    assert migrated["ocp"] == "0.4"
    assert migrated["run"]["ext"][MIGRATION_KEY] == {"from": load(path)["ocp"]}
    assert [f for f in conformance.validate_doc(migrated) if f.level == "error"] == []
    again = tmp_path / "again.ocp.json"
    again.write_text(out)
    code, out, err = _cli(capsys, "ocp-old", "migrate", "--to", "0.4", str(again))
    assert code == 0, err
    assert json.loads(out) == migrated


def test_cli_migrate_default_stays_v03_and_refuses_a_v04_input(capsys, tmp_path):
    code, out, _ = _cli(capsys, "ocp-old", "migrate", str(EXAMPLES / "swarm-v02.ocp.json"))
    assert code == 0 and json.loads(out)["ocp"] == "0.3"
    newer = tmp_path / "newer.ocp.json"
    newer.write_text(json.dumps(dict(example("solo"), ocp="0.4")))
    code, out, err = _cli(capsys, "ocp-old", "migrate", str(newer))
    assert code == 1 and out == ""
    assert "--to 0.4" in err


def test_cli_migrate_json_keeps_its_shape_for_v04(capsys):
    path = str(EXAMPLES / "swarm-v02.ocp.json")
    _, out_03, _ = _cli(capsys, "ocp-old", "migrate", "--json", path)
    code, out_04, _ = _cli(capsys, "ocp-old", "migrate", "--json", "--to", "0.4", path)
    at_03, at_04 = json.loads(out_03), json.loads(out_04)
    assert code == 0 and at_04["schema"] == at_03["schema"] == "loopmath.ocp.migrate/1"
    assert set(at_04) == set(at_03) and at_04["ok"] is True
    assert [set(row) for row in at_04["files"]] == [set(row) for row in at_03["files"]]
    assert at_04["files"][0]["doc"]["ocp"] == "0.4" and at_04["files"][0]["from"] == "0.2"


def _invalid_source(tmp_path):
    doc = example("solo")
    doc["run"]["acceptance_rule"].pop("name")
    src = tmp_path / "bad.json"
    src.write_text(json.dumps(doc))
    return src


def test_repro_invalid_migration_writes_nothing(tmp_path, capsys):
    src = _invalid_source(tmp_path)
    out = tmp_path / "out"
    assert main(["ocp-old", "migrate", str(src), "--out", str(out), "--json"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] is False and result["files"][0]["out"] is None
    assert "E010" in {f["code"] for f in result["files"][0]["findings"]}
    assert not (out / "bad.ocp.json").exists()


def test_invalid_migration_keeps_an_existing_output(tmp_path, capsys):
    src = _invalid_source(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / "bad.ocp.json").write_text("previous\n")
    assert main(["ocp-old", "migrate", str(src), "--out", str(out)]) == 1
    printed = capsys.readouterr().out
    assert printed.startswith("FAIL") and "nothing written" in printed and "E010" in printed
    assert (out / "bad.ocp.json").read_text() == "previous\n"


def test_invalid_migration_prints_no_document(tmp_path, capsys):
    src = _invalid_source(tmp_path)
    assert main(["ocp-old", "migrate", str(src)]) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and "nothing written" in captured.err and "E010" in captured.err
    assert main(["ocp-old", "migrate", "--json", str(src)]) == 1
    result = json.loads(capsys.readouterr().out)
    assert "doc" not in result["files"][0]
