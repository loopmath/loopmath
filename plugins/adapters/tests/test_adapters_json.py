"""Under --json each adapters command that succeeds prints one object on standard output and nothing else: `ok`, and
the file it wrote when it writes one (review round 1). With no file named, the document goes in the object. Text mode
is unchanged and tested with each command."""

from __future__ import annotations

import json
import sqlite3

import pytest

from adapters_cli import REPO, main

SWARM = REPO / "spec" / "examples" / "swarm-v02.ocp.json"
BB = REPO / "tests" / "fixtures" / "adapters" / "bb" / "bb.sql"
ROWS = REPO / "spec" / "examples" / "harness-runs" / "hand-ab.jsonl"

CASES = {  # argv, the file it writes under the scratch folder, the key the document goes under when none is named
    "graph ocp": (["graph", "--ocp", "SWARM", "--quiet"], None, "document"),
    "graph json to a file": (["graph", "--ocp", "SWARM", "--format", "json", "--out", "OUT/graph.json"],
                             "graph.json", None),
    "graph dot": (["graph", "--ocp", "SWARM", "--format", "dot", "--quiet"], None, "text"),
    "graph html to a file": (["graph", "--ocp", "SWARM", "--format", "html", "--quiet", "--out", "OUT/graph.html"],
                             "graph.html", None),
    "adapt an ADE store": (["adapt", "bb", "--store", "BB"], None, "document"),
    "adapt an ADE store to a file": (["adapt", "bb", "--store", "BB", "--out", "OUT/bb.ocp.json"], "bb.ocp.json", None),
    "adapt a run importer": (["adapt", "harness-runs", "ROWS", "--out", "OUT/runs"], "runs", None),
    "adapt a run importer to stdout": (["adapt", "harness-runs", "ROWS"], None, "documents"),  # review round 2
    "analyze": (["analyze", "--ocp", "SWARM", "--quiet", "--home", "OUT/home"], None, None),
}


@pytest.mark.parametrize("case", list(CASES))
def test_one_object_under_json(case, tmp_path, capsys):
    argv, wrote, key = CASES[case]
    store = tmp_path / "bb.db"
    with sqlite3.connect(store) as connection:
        connection.executescript(BB.read_text(encoding="utf-8"))
    out = tmp_path / "out"
    names = {"SWARM": str(SWARM), "BB": str(store), "ROWS": str(ROWS)}
    argv = [names.get(word, word.replace("OUT", str(out))) for word in argv]
    code = main([*argv, "--json"])
    printed = capsys.readouterr().out
    assert code == 0
    got = json.loads(printed)  # the whole of standard output is one object
    assert isinstance(got, dict) and got["ok"] is True and got["schema"]
    if wrote:
        assert got["out"] == str(out / wrote) and (out / wrote).exists()
    if key:
        assert got["out"] is None and got[key]
        if key == "document":
            assert got[key]["ocp"]
        if key == "documents":
            assert all(doc["ocp"] and doc["run"]["id"] for doc in got[key])
