"""Run ids that the adapters and `adapters graph --format run` mint (`pi-adapt:...`) import into loopmath's store.

The chain `adapt` -> `ocp-old migrate` -> `run import --finish` runs on every adapter fixture and on `graph --format run`,
then again (no duplicate). It came from loopmath's tests/store/test_run_import_ids.py, which keeps the store's side.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]  # the repository
sys.path.append(str(ROOT / "tests" / "store"))  # loopmath's store test helpers

from adapters_cli import main  # noqa: E402
from test_cli_graph import stubbed_pipeline  # noqa: E402,F401  (the fixture)

from loopmath.store import fitjob  # noqa: E402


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
