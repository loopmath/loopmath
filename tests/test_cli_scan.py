"""`loopmath scan` and `loopmath view` on the old command line: scan is one line and touches nothing; view is not there
and says what to run instead. The commands they name, `graph` and `analyze`, left with the adapters plugin, whose tests
(plugins/adapters/tests/test_cli_graph.py) these two came from."""

from __future__ import annotations

import pytest

from loopmath import ingest
from loopmath.cli import main


def test_scan_is_one_line_and_has_no_discovery_cache_or_side_effects(
    tmp_path, monkeypatch, capsys
):
    cache = tmp_path / "cache"
    monkeypatch.setenv("LOOPMATH_CACHE_DIR", str(cache))

    def unexpected(*args, **kwargs):
        raise AssertionError("scan must not discover or parse logs")

    monkeypatch.setattr(ingest, "discover", unexpected)
    monkeypatch.setattr(ingest, "parse_all", unexpected)

    assert main(["scan"]) == 0
    captured = capsys.readouterr()
    assert captured.out == (
        "Scanning is implicit in loopmath graph and loopmath analyze; "
        "run either command to scan local logs.\n"
    )
    assert captured.err == ""
    assert not cache.exists()


def test_scan_help_html_and_unsupported_view_are_truthful(capsys):
    with pytest.raises(SystemExit) as scan_help_exit:
        main(["scan", "--help"])
    assert scan_help_exit.value.code == 0
    assert "Scanning is implicit in loopmath graph and loopmath analyze." in capsys.readouterr().out

    with pytest.raises(SystemExit) as help_exit:
        main(["--help"])
    assert help_exit.value.code == 0
    top_help = capsys.readouterr().out
    assert "scan" not in top_help  # hidden in 0.3.1, still callable by name
    assert "view" not in top_help

    with pytest.raises(SystemExit) as view_exit:
        main(["view", "--help"])
    assert view_exit.value.code == 2
    view_error = capsys.readouterr().err
    assert "loopmath view is unavailable" in view_error
    assert "loopmath graph --format dot" in view_error and "Graphviz" in view_error
    assert "loopmath graph --format run" in view_error and "herdr-dagr viewer" in view_error
