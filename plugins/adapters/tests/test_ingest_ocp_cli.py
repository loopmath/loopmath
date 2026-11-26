"""`adapters graph` and `adapters analyze` on OCP documents alone: no native scan, no repricing, and a usage error for
an OCP version they cannot read. From loopmath's tests/test_ingest_ocp.py, which keeps the reader's tests."""

from __future__ import annotations

import json

from adapters_cli import main

from loopmath import ingest
from tests.test_ingest_ocp import _doc


def test_graph_cli_accepts_multiple_ocp_sources_without_native_scan(tmp_path, monkeypatch, capsys):
    paths = []
    for node in ("one", "two"):
        path = tmp_path / f"{node}.json"
        path.write_text(json.dumps(_doc(node)))
        paths.append(path)

    def native_scan_forbidden(*args, **kwargs):
        raise AssertionError("OCP-only graph must not scan native logs")

    monkeypatch.setattr(ingest, "parse_all", native_scan_forbidden)
    rc = main([
        "graph", "--ocp", str(paths[0]), "--ocp", str(paths[1]),
        "--format", "json", "--quiet",
    ])
    assert rc == 0
    captured = capsys.readouterr()
    graph = json.loads(captured.out)
    assert {node["id"] for node in graph["nodes"]} == {"one", "two"}
    assert graph["meta"]["n_nodes"] == 2
    assert "imported 2 OCP document(s)" in captured.err


def test_analyze_ocp_only_is_repeatable_and_does_not_scan_or_reprice(tmp_path, monkeypatch, capsys):
    paths = []
    for node in ("one", "two"):
        path = tmp_path / f"{node}.json"
        path.write_text(json.dumps(_doc(node)))
        paths.append(path)

    monkeypatch.setattr(ingest, "discover", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no native discovery")))
    monkeypatch.setattr(ingest, "parse_all", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no native parse")))
    rc = main([
        "analyze", "--ocp", str(paths[0]), "--ocp", str(paths[1]),
        "--min-n", "1", "--boot", "4", "--quiet",
    ])
    assert rc == 0
    captured = capsys.readouterr()
    assert "2 OCP document(s), 2 attempts imported" in captured.out
    assert "OCP costs from 2 document(s) were preserved as supplied" in captured.out
    assert "gpt-test.high" in captured.out


def test_cli_reports_bad_ocp_as_a_usage_error(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text('{"ocp": "0.1"}')
    assert main(["graph", "--ocp", str(bad), "--quiet"]) == 2
    assert "only OCP v0.2 is supported" in capsys.readouterr().err
