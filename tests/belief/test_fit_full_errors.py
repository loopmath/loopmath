"""`fit --full` when its PyMC check fails, and where pytensor compiles.

The check is replaced by a fake `loopmath.belief.check_pymc` in `sys.modules` for one test at a time, so
nothing here imports pytensor or reaches a compiler, and a stubbed compile error cannot leak into other tests.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import types

import pytest
import simdata

from loopmath import fit_bayes as B

def _store(home, n=30):
    docs, _ = simdata.simulate(n, seed=61, source="live")
    runs = home / "runs"
    runs.mkdir(parents=True)
    for doc in docs:
        (runs / f"{doc['run']['id']}.ocp.json").write_text(json.dumps(doc), encoding="utf-8")


# ---------------------------------------------------------------- the compile folder

needs_pytensor = pytest.mark.skipif(importlib.util.find_spec("pytensor") is None, reason="needs the bayes extra")


@pytest.fixture
def no_pytensor_yet(monkeypatch):
    """As if pytensor were not imported yet (the function only sets the environment; nothing imports it)."""
    for name in [m for m in sys.modules if m == "pytensor" or m.startswith("pytensor.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.delenv("PYTENSOR_FLAGS", raising=False)


@needs_pytensor
def test_compile_folder_goes_in_the_store_cache(tmp_path, monkeypatch, no_pytensor_yet):
    folder = B.use_store_compiledir(tmp_path / "cache")
    assert folder == tmp_path / "cache" / "pytensor"
    flags = B._pytensor_flags(os.environ["PYTENSOR_FLAGS"])
    assert flags["base_compiledir"] == str(folder)
    if sys.platform == "darwin":
        stub = folder / "link-stub"
        assert flags["gcc__cxxflags"] == f"-L{stub}" and (stub / "libd64.a").read_bytes() == b"!<arch>\n"
    else:
        assert "gcc__cxxflags" not in flags


@needs_pytensor
def test_the_users_flags_are_kept(tmp_path, monkeypatch, no_pytensor_yet):
    monkeypatch.setenv("PYTENSOR_FLAGS", "base_compiledir=/their/dir,gcc__cxxflags=-O2 -g,floatX=float32")
    B.use_store_compiledir(tmp_path / "cache")
    flags = B._pytensor_flags(os.environ["PYTENSOR_FLAGS"])
    assert flags["base_compiledir"] == "/their/dir" and flags["floatX"] == "float32"
    if sys.platform == "darwin":
        assert flags["gcc__cxxflags"] == f"-O2 -g -L{tmp_path / 'cache' / 'pytensor' / 'link-stub'}"


@needs_pytensor
def test_a_folder_with_a_space_gets_no_link_flag(tmp_path, monkeypatch, no_pytensor_yet):
    B.use_store_compiledir(tmp_path / "my cache")
    flags = B._pytensor_flags(os.environ["PYTENSOR_FLAGS"])
    assert flags["base_compiledir"] == str(tmp_path / "my cache" / "pytensor") and "gcc__cxxflags" not in flags


def test_too_late_once_pytensor_is_imported(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pytensor", types.ModuleType("pytensor"))
    monkeypatch.setenv("PYTENSOR_FLAGS", "floatX=float32")
    assert B.use_store_compiledir(tmp_path / "cache") is None
    assert os.environ["PYTENSOR_FLAGS"] == "floatX=float32" and not (tmp_path / "cache").exists()
