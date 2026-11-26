"""Run ids that the adapters and `adapters graph --format run` mint (`pi-adapt:...`) import into loopmath's store.

The chain `adapt` -> `ocp-old migrate` -> `run import --finish` runs on every adapter fixture and on `graph --format run`,
then again (no duplicate). It came from loopmath's tests/store/test_run_import_ids.py, which keeps the store's side.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]  # the repository
sys.path.append(str(ROOT / "tests" / "store"))  # loopmath's store test helpers

from adapters_cli import main  # noqa: E402
from store_helpers import cli  # noqa: E402
from test_cli_graph import stubbed_pipeline  # noqa: E402,F401  (the fixture)

from loopmath.store import Store  # noqa: E402
from loopmath.store import fitjob  # noqa: E402
from loopmath.store import runs as R  # noqa: E402
from loopmath.store.run_names import file_stem  # noqa: E402
from tests.test_graph_extract import ALPHA  # noqa: E402


@pytest.fixture
def spawned(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(fitjob, "spawn_fit", lambda home, **kw: calls.append(str(home)) or {"started": True, "pid": 0})
    return calls


# ---------------------------------------------------------------- the chain on every adapter fixture
def _adapter_documents() -> list[tuple[str, dict]]:
    """Every adapter fixture, emitted by the adapter of the same name."""
    from loopmath_adapters.adapter_host import default_adapter_services
    from loopmath_adapters.adapters import lookup

    out = []
    for fixture_dir in sorted(p for p in (ROOT / "tests" / "fixtures" / "adapters").iterdir() if p.is_dir() and not p.name.startswith(".")):
        adapter = lookup(fixture_dir.name.replace("_", "-"))()
        adapter.configure_services(default_adapter_services(claude_code_root=fixture_dir / "vendor" / "claude-code",
                                                            codex_root=fixture_dir / "vendor" / "codex"))
        with adapter.fixture_selection(fixture_dir) as selection:
            out.append((fixture_dir.name, adapter.emit(selection)))
    return out



def test_every_adapter_names_itself_loopmath_adapter_name():
    names = {name: doc["producer"]["name"] for name, doc in _adapter_documents()}
    assert len(names) == 8 and names == {name: f"loopmath/adapter-{name}" for name in names}


def _migrate(capsys, tmp_path, files: list[Path]) -> Path:
    folder = tmp_path / "ocp03"
    capsys.readouterr()
    assert main(["ocp-old", "migrate", *map(str, files), "--out", str(folder)]) == 0, capsys.readouterr()
    return folder


def test_every_adapter_fixture_goes_through_adapt_migrate_import_finish_and_reimport(capsys, tmp_path, spawned):
    docs = _adapter_documents()
    assert {name for name, _ in docs} >= {"pi", "opencode", "omp", "bb", "otel-genai"}
    minted = {name: doc["run"]["id"] for name, doc in docs}
    assert sum(":" in rid for rid in minted.values()) >= 5  # the ids 0.2.3 refused
    folder = tmp_path / "adapt"
    folder.mkdir()
    files = []
    for name, doc in docs:
        path = folder / f"adapt-{name}.json"
        path.write_text(json.dumps(doc), encoding="utf-8")
        files.append(path)
    ocp03 = _migrate(capsys, tmp_path, files)
    home = tmp_path / "lm"

    code, out, err = cli(capsys, home, "run", "import", str(ocp03), "--finish", "--json")
    assert code == 0, (out, err)
    assert out["imported"] == len(docs) and out["failed"] == 0 and out["finished"] == len(docs)
    assert out["new"] == len(docs) and out["already_in_store"] == 0
    assert set(out["runs"]) == set(minted.values()) and spawned == [str(home)]
    store = Store(home)
    rows = store.index_rows()
    assert set(rows) == set(minted.values()) and all(r["state"] == "finished" for r in rows.values())
    names = sorted(p.name for p in store.runs_dir.glob("*.ocp.json"))
    assert names == sorted(f"{file_stem(r)}.ocp.json" for r in minted.values())
    for rid in minted.values():
        doc = store.run_doc(rid)
        assert doc["run"]["id"] == rid and R.is_finished(doc)

    code, out, err = cli(capsys, home, "run", "import", str(ocp03), "--finish")
    assert code == 0, err
    assert f"{len(docs)} runs imported (0 new, {len(docs)} unchanged), 0 failed" in out
    assert sorted(p.name for p in store.runs_dir.glob("*.ocp.json")) == names  # no duplicate file
    assert set(store.index_rows()) == set(minted.values())  # no duplicate run
    code, status, err = cli(capsys, home, "status", "--json")
    assert code == 0 and not [h for h in status.get("health", []) if h.get("code", "").startswith("index_")], status


def test_graph_format_run_goes_through_migrate_import_finish(stubbed_pipeline, capsys, tmp_path, monkeypatch, spawned):  # noqa: F811
    monkeypatch.chdir(tmp_path)
    assert main(["graph", "--workspace", ALPHA, "--all", "--format", "run", "--out", "alpha.run.json", "--quiet"]) == 0
    minted = json.loads((tmp_path / "alpha.run.json").read_text())["run"]["id"]
    assert minted.startswith("loopmath-graph:")
    ocp03 = _migrate(capsys, tmp_path, [tmp_path / "alpha.run.json"])
    home = tmp_path / "lm"
    for fresh in (True, False):
        code, out, err = cli(capsys, home, "run", "import", str(ocp03), "--finish", "--json")
        assert code == 0 and out["failed"] == 0 and out["runs"] == [minted], (out, err)
        assert (out["new"], out["already_in_store"]) == ((1, 0) if fresh else (0, 1))
    assert list(Store(home).index_rows()) == [minted]
    assert R.is_finished(Store(home).run_doc(minted))
