"""A run with a model-free gate survives import and a fit, from an old store and through migration. The adapters'
synthetic output (pi, opencode and a graph run file) left with the adapters plugin, and its tests with it
(plugins/adapters/tests/test_adapter_learning.py)."""

from __future__ import annotations

import json

import pytest
from store_helpers import cli


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    home = tmp_path / "user-home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "matplotlib"))


@pytest.mark.parametrize("migrate", [False, True], ids=["old-store", "new-migration"])
def test_model_free_gate_survives_import_and_fit(migrate, tmp_path, capsys):
    from tests.belief.test_imported_membership import old_import
    from loopmath.ocp.migrate import migrate_doc

    doc = old_import()
    doc["run"].pop("recommendation", None)
    doc["nodes"].append({"id": "tests", "kind": "gate", "gate": {"rule": "tests"}})
    doc["attempts"].append({"id": "tests.a1", "node": "tests", "status": "done", "cost": {"usd": 0, "basis": "measured"}})
    doc["run"]["configuration"]["node_vertex"]["tests"] = "implement"
    if migrate:
        doc = migrate_doc(doc)
    source = tmp_path / "gate.json"
    source.write_text(json.dumps(doc))
    original = source.read_bytes()
    home = tmp_path / "store"
    code, imported, err = cli(capsys, home, "run", "import", str(source), "--finish", "--no-fit", "--json")
    assert code == 0, (imported, err)
    code, fitted, err = cli(capsys, home, "fit", "--no-prior", "--json")
    assert code == 0, (fitted, err)
    assert fitted["not_model_attempts"] == {"tests": 1}
    assert fitted["dropped"] == {"score runtime_s below 3 runs": 1}
    assert fitted["heads"]["cost"]["rows"] == 1
    assert source.read_bytes() == original
