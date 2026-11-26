"""Background refits resolve relative homes in the invoking process's working folder.

(The end-to-end case through `run import`, `fit`, `outcome` and `status` went with the old command line in 0.5.)
"""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.mark.parametrize("spelling", ["relative", "parent", "tilde", "absolute", "symlink"])
@pytest.mark.parametrize("cache", [None, "relative", "absolute"])
def test_launch_boundary_anchors_home_and_cache_in_parent(tmp_path, monkeypatch, spelling, cache):
    from loopmath.store import fitjob

    working = tmp_path / "working"
    working.mkdir()
    monkeypatch.chdir(working)
    monkeypatch.setenv("HOME", str(tmp_path))
    selected = tmp_path / "store"
    selected.mkdir()
    link = working / "link"
    link.symlink_to(selected, target_is_directory=True)
    names = {"relative": "store", "parent": "../store", "tilde": "~/store",
             "absolute": str(selected), "symlink": "link"}
    target = Path(names[spelling]).expanduser().resolve()
    monkeypatch.setenv("LOOPMATH_HOME", "unrelated")
    if cache is None:
        monkeypatch.delenv("LOOPMATH_CACHE_DIR", raising=False)
    else:
        monkeypatch.setenv("LOOPMATH_CACHE_DIR", "cache" if cache == "relative" else str(tmp_path / "cache"))
    seen = {}

    def popen(argv, **kwargs):
        seen.update(argv=argv, **kwargs)
        return type("Child", (), {"pid": 12345})()

    monkeypatch.setattr(fitjob.subprocess, "Popen", popen)
    result = fitjob.spawn_fit(Path(names[spelling]), no_prior=True, without=["shared"], full=True)
    assert seen["argv"][seen["argv"].index("--home") + 1] == str(target)
    assert seen["cwd"] == seen["env"]["LOOPMATH_HOME"] == str(target)
    assert result["log"] == str(target / "fits/fit.log")
    assert all(flag in seen["argv"] for flag in ("--no-prior", "--without", "--full"))
    assert "--as-last-fit" not in seen["argv"]
    assert seen["start_new_session"] is True and seen["close_fds"] is True
    if cache is None:
        assert "LOOPMATH_CACHE_DIR" not in seen["env"]
    else:
        expected = (working if cache == "relative" else tmp_path) / "cache"
        assert seen["env"]["LOOPMATH_CACHE_DIR"] == str(expected)


def test_relative_alias_queues_at_the_existing_lock(tmp_path, monkeypatch):
    from loopmath.store import fitjob

    monkeypatch.chdir(tmp_path)
    home = tmp_path / "store"
    with fitjob.fit_lock(home) as got:
        assert got
        result = fitjob.spawn_fit(Path("store"))
        assert result["queued"] is True and not result["started"]
        assert (home / "fits/pending").is_file()
        assert not (home / "store").exists()
    seen = []
    assert fitjob.run_job(home, fit_fn=lambda home, **opts: seen.append(opts))["ran"] == 1
    assert len(seen) == 1 and not (home / "fits/pending").exists()
