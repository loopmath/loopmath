"""Run ids with a colon (`pi-adapt:...`, as the adapters plugin mints) import.

The store keeps the id in the document and maps it to a file name (`store/run_names.py`), and the stored runs read
back through every reader of run files. The chain `adapt` -> `ocp migrate` -> `run import --finish` on every adapter
fixture and on `graph --format run` left with the adapters plugin
(plugins/adapters/tests/test_run_import_ids_adapters.py).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from store_helpers import task, usual_config

from loopmath.store import Store
from loopmath.store import fitjob
from loopmath.store.run_names import file_name, file_stem, run_id
from loopmath.types import DEFAULT_RULE


@pytest.fixture
def spawned(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(fitjob, "spawn_fit", lambda home, **kw: calls.append(str(home)) or {"started": True, "pid": 0})
    return calls


# ---------------------------------------------------------------- the name map
@pytest.mark.parametrize("run", ["run_01ABC", "rq-a02", "x.y-z_9", "a" * 200])
def test_ids_that_were_valid_before_keep_their_file_names(run):
    assert file_stem(run) == run and run_id(run) == run


@pytest.mark.parametrize("run", ["pi-adapt:0ec5a6012805f8b22549006a", "loopmath-graph:qm-raid", "a:b", "a%3Ab",
                                 "a/../../b", "work space", "café:1", "a%"])
def test_the_map_is_one_to_one_and_reversible(run):
    stem = file_stem(run)
    assert stem is not None and run_id(stem) == run
    assert "/" not in stem and ":" not in stem and " " not in stem


def test_no_collisions_between_escaped_and_plain_ids():
    ids = ["a:b", "a_b", "a%3Ab", "a%b", "a-b", "a.b", "A:b"]
    stems = [file_stem(i) for i in ids]
    assert len(set(stems)) == len(ids)
    assert file_stem("a:b") == "a%3Ab" and file_stem("a%3Ab") == "a%253Ab"


@pytest.mark.parametrize("run", ["", ".", "..", ":x", "-x", ".hidden", "a\nb", "a\x00b", "a" * 201, "a" + ":" * 67, None, 7])
def test_ids_that_cannot_be_stored(run):
    assert file_stem(run) is None
    assert file_name(run) == ".not-a-run-id.ocp.json"


def test_the_store_refuses_an_unusable_id_with_the_rule(tmp_path):
    doc = _store_doc(tmp_path / "src", "run-x")
    doc["run"]["id"] = "bad\nid"
    with pytest.raises(Exception, match="starts with a letter or digit, has no control characters"):
        Store(tmp_path / "lm").import_run(doc)


# ---------------------------------------------------------------- reading an imported `:` run back
def _store_doc(src_home: Path, rid: str) -> dict:
    """A full run document written by the store (task, configuration with settings), renamed to `rid`."""
    store = Store(src_home)
    made = store.new_run(task(), usual_config(), source="usual", rec=None, slate=None, rule=DEFAULT_RULE,
                         base_commit=None, started_at="2026-09-20T10:00:00-07:00")
    doc = store.run_doc(made)
    doc["run"]["id"] = rid
    return doc


def test_the_finish_hint_names_the_escaped_run_file():
    """With more than five warnings the summary points at the stored file, which escapes the `:`."""
    from loopmath.store.commands import _finish_lines

    res = {"run": "pi-adapt:827e", "matched": {"verified": 0, "heuristic": 0, "unmatched": []},
           "cost": {"usd": 1.0, "tokens": 10, "attempts_not_costed": 0}, "receipt": None, "fit": {},
           "validation": {"warnings": [{"code": "W180", "path": "$", "message": "m"}] * 7}}
    hint = [line for line in _finish_lines(res) if "ocp validate" in line]
    assert hint == ["  and 2 more: loopmath ocp validate on runs/pi-adapt%3A827e.ocp.json in the store"]
