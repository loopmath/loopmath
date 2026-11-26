"""Fixtures for the onboard tests; the history builder and fakes live in loopmath's tests/onboard/onboard_fixture.py,
which loopmath's own tests use too."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).resolve().parents[4] / "tests" / "onboard"))
from onboard_fixture import FixtureHistory, build_history  # noqa: E402


@pytest.fixture
def history_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FixtureHistory:
    """The synthetic history, with the parse and link caches kept inside tmp_path."""
    monkeypatch.setenv("LOOPMATH_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("LOOPMATH_HOME", str(tmp_path / "home"))
    from loopmath_adapters.onboard import history as history_mod

    history_mod._repo_cache.clear()
    history_mod._top_cache.clear()
    history_mod._origin_cache.clear()
    return build_history(tmp_path)
