"""The saved store fit through the public command line."""

import json
import re
import shlex
import shutil
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

from loopmath import cmd
from loopmath.belief import fit as library

RUNS = Path(__file__).parent / "data" / "home" / "runs"


@pytest.fixture
def prior(monkeypatch):
    """One prior run keeps the two real fits small."""
    doc = json.loads((RUNS / "run_b.ocp.json").read_text())
    monkeypatch.setattr(library.prior_data, "bundle_entries", lambda directory: [("sweep", doc)])


def test_self_fit_saves_the_library_fit_in_the_named_store(tmp_path, capsys, prior):
    home, reference = tmp_path / "store with spaces", tmp_path / "reference"
    for root in (home, reference):
        (root / "runs").mkdir(parents=True)
        shutil.copy(RUNS / "run_a.ocp.json", root / "runs")
    assert cmd.main(["self", "fit", "--json", "--home", str(home)]) == 0
    result = json.loads(capsys.readouterr().out)
    folder = home / "fits" / "latest"
    assert result == {"schema": "loopmath.self.fit/1", "ok": True, "fit": folder.readlink().name,
                      "path": str(folder.resolve()), "n_runs": {"user": 1, "prior": 1}}
    direct = library.fit(reference)
    assert (reference / "fits" / "latest").resolve() == direct
    assert {p.name for p in folder.iterdir()} == {p.name for p in direct.iterdir()} == {
        "design.json", "meta.json", "state.npz"}
    assert (folder / "design.json").read_bytes() == (direct / "design.json").read_bytes()
    command_meta, library_meta = [json.loads((p / "meta.json").read_text()) for p in (folder, direct)]
    for meta in (command_meta, library_meta):
        for field in ("fit", "created_at", "seconds"):
            del meta[field]
    assert command_meta == library_meta
    with ZipFile(folder / "state.npz") as got, ZipFile(direct / "state.npz") as expected:
        assert got.namelist() == expected.namelist()
        for array in expected.namelist():
            assert got.read(array) == expected.read(array), array


def test_empty_store_reports_a_fit_from_priors_alone(tmp_path, capsys, monkeypatch, prior):
    monkeypatch.setenv("LOOPMATH_HOME", str(tmp_path))
    assert cmd.main(["self", "fit"]) == 0
    assert "no usable stored runs and 1 prior run" in capsys.readouterr().out
    meta = json.loads((tmp_path / "fits" / "latest" / "meta.json").read_text())
    assert meta["n_runs"] == {"user": 0, "prior": 1}


def test_no_usable_input_preserves_latest(tmp_path, capsys, monkeypatch, prior):
    saved = library.fit(tmp_path)
    monkeypatch.setattr(library.prior_data, "bundle_entries", lambda directory: [])
    assert cmd.main(["self", "fit", "--home", str(tmp_path), "--json"]) == 5
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] is False and "nothing to fit" in result["error"]
    assert (saved.parent / "latest").resolve() == saved
    assert not list(saved.parent.glob("*.partial"))


def test_busy_fit_reports_the_lock_and_writes_nothing(tmp_path, capsys):
    fits = tmp_path / "fits"
    with library.fit_lock(tmp_path):
        before = {p.name: p.read_bytes() for p in fits.iterdir()}
        assert cmd.main(["self", "fit", "--home", str(tmp_path), "--json"]) == 4
        result = json.loads(capsys.readouterr().out)
        assert result["ok"] is False and result["error"] == "another fit is running"
        assert {p.name: p.read_bytes() for p in fits.iterdir()} == before


@pytest.mark.parametrize("old_fit", [True, False], ids=["incompatible", "missing"])
def test_following_fit_hint_repairs_the_selected_store(tmp_path, monkeypatch, capsys, prior, old_fit):
    from loopmath.recommend.commands import load_belief

    default = tmp_path / "default"
    selected = tmp_path / "Zoë's store"
    monkeypatch.setenv("LOOPMATH_HOME", str(default))
    (selected / "runs").mkdir(parents=True)
    shutil.copy(RUNS / "run_a.ocp.json", selected / "runs")
    if old_fit:
        folder = library.fit(selected)
        meta = folder / "meta.json"
        meta.write_text(json.dumps({**json.loads(meta.read_text()), "design_version": 1}))
        with pytest.raises(library.UnknownFit) as refused:
            library.load_fit(selected, "latest")
        message = str(refused.value)
    else:
        belief, code = load_belief(selected)
        assert belief is None and code == 5
        message = capsys.readouterr().err

    command = re.search(r"`(loopmath self fit[^`]*)`", message)
    assert command, message
    _, *args = shlex.split(command[1])
    assert cmd.main(args) == 0
    assert library.load_fit(selected, "latest").meta["n_runs"]["user"] == 1
    assert not (default / "fits").exists()


@pytest.mark.parametrize("configured", [False, True], ids=["home-directory", "environment"])
def test_default_store_hint_is_bare_and_installation_retry_keeps_its_path(tmp_path, monkeypatch, capsys, configured):
    from loopmath.output import home
    from loopmath.recommend.commands import load_belief

    monkeypatch.setenv("HOME", str(tmp_path))
    if configured:
        monkeypatch.setenv("LOOPMATH_HOME", "~/my store")
    else:
        monkeypatch.delenv("LOOPMATH_HOME", raising=False)
    default = home()
    default.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(default, target_is_directory=True)

    for selected in (default, alias):
        belief, code = load_belief(selected)
        assert belief is None and code == 5
        assert "`loopmath self fit`" in capsys.readouterr().err
    assert shlex.split(library.refit_command(default)) == [
        sys.executable, "-m", "loopmath", "self", "fit", "--home", str(default)]
