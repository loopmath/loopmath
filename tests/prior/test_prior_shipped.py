"""The prior data that ships: the readers, the overlap with the user's runs, the run summary, and what the shipped files
may hold. No real date or clock time ships, from any source: every time is on a synthetic clock that starts in 1970, and
the manifest has the build's UTC date."""

from __future__ import annotations

import copy
import gzip
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pytest

from loopmath.priors import (bundle_docs, bundle_entries, manifest, overlap_note, run_id_of, shipped_overlap,
                             stable_run_id)
from loopmath.priors.show import run_summary

SHIPPED = Path(__file__).resolve().parents[2] / "src" / "loopmath" / "priors" / "bundle"
LANES = "lanes"
EPOCH_TEXT = "1970-01-01T00:00:00Z"
CLOCK = "synthetic, starts at the epoch"


def _doc(run_id, kind=None):
    task = {"id": f"tsk_{run_id}", "type": "feature", "repo": "acme/api"}
    if kind:
        task["source"] = {"kind": kind}
    return {"ocp": "0.3", "run": {"id": run_id, "task": task}}


def _bundle(tmp_path, sources):
    manifest = {"schema": "loopmath.prior.manifest/1", "sources": {}}
    for name, docs in sources.items():
        with gzip.open(tmp_path / f"{name}.jsonl.gz", "wt", encoding="utf-8") as fh:
            for doc in docs:
                fh.write(json.dumps(doc) + "\n")
        manifest["sources"][name] = {"file": f"{name}.jsonl.gz", "runs": len(docs)}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return tmp_path


def test_entries_name_the_manifest_source_whatever_the_label(tmp_path):
    d = _bundle(tmp_path, {"sweep": [_doc("s1"), _doc("s2", kind="user")], "rq1": [_doc("r1")]})
    assert [(src, doc["run"]["id"]) for src, doc in bundle_entries(directory=d)] == [
        ("sweep", "s1"), ("sweep", "s2"), ("rq1", "r1")]
    assert [src for src, _ in bundle_entries(["rq1"], directory=d)] == ["rq1"]
    # bundle_docs is unchanged: it skips a left-out source and keeps a document's own label
    assert [doc["run"]["id"] for doc in bundle_docs(without=["sweep"], directory=d)] == ["r1"]
    labels = [doc["run"]["task"]["source"]["kind"] for doc in bundle_docs(directory=d)]
    assert labels == ["sweep", "user", "rq1"]


def test_run_id_of_matches_the_fit(tmp_path):
    assert run_id_of(_doc("r1")) == "r1"
    assert run_id_of({"run": {"task": {"id": "tsk_x"}}}) == "tsk_x"
    assert run_id_of({"run": {"labels": {"task": "t9"}}}) == "t9"


def test_shipped_overlap_counts_the_users_runs_per_source(tmp_path):
    d = _bundle(tmp_path, {"sweep": [_doc("s1")], "rq1": [_doc("r1"), _doc("r2"), _doc("r3")]})
    assert shipped_overlap(["r1", "r2", "r2", "mine"], directory=d) == {"rq1": 2}
    assert shipped_overlap(["r1", "s1"], directory=d) == {"rq1": 1, "sweep": 1}
    assert shipped_overlap(["mine"], directory=d) == {}


def test_overlap_note_wording():
    assert overlap_note({}) is None and overlap_note(None) is None and overlap_note({"rq1": 0}) is None
    assert overlap_note({"rq1": 1}) == "1 of your runs is also in the shipped rq1 prior (same run): fits use your copy"
    assert overlap_note({"rq1": 44}) == ("44 of your runs are also in the shipped rq1 prior (same runs): "
                                         "fits use your copies")
    assert overlap_note({"sweep": 1, "rq1": 3}) == ("4 of your runs are also in the shipped prior (rq1 3, sweep 1) "
                                                    "(same runs): fits use your copies")


STAMPED = "rq1-ahc039-A01-20260102-030405-phase1"  # the RQ1 conversion's id, as an RQ1 store keeps it


def test_a_stored_run_matches_its_shipped_copy_without_the_start_stamp(tmp_path):
    assert stable_run_id(STAMPED) == run_id_of(_doc(STAMPED)) == "rq1-ahc039-A01-phase1"
    for plain in ("r1", "rq1-ahc039-A01-phase1", "sweep0925/t7-regex--gpt-6-luna--low", "e0/00c1022b46d2a26c"):
        assert stable_run_id(plain) == plain
    d = _bundle(tmp_path, {"rq1": [_doc("rq1-ahc039-A01-phase1"), _doc("rq1-ahc039-A02-phase1")]})
    assert shipped_overlap([STAMPED, "rq1-ahc039-A02-20260102-040506-phase1", "mine"], directory=d) == {"rq1": 2}


def test_bundle_docs_filters_sources(tmp_path):
    _bundle(tmp_path, {"sweep": [_doc("sweep/x"), _doc("sweep/y")], "rq1": [_doc("rq1/x")]})
    all_docs = list(bundle_docs(directory=tmp_path))
    assert len(all_docs) == 3
    assert {d["run"]["task"]["source"]["kind"] for d in all_docs} == {"sweep", "rq1"}
    assert [d["run"]["id"] for d in bundle_docs(without=["sweep"], directory=tmp_path)] == ["rq1/x"]
    assert len(list(bundle_docs(sources=["sweep"], directory=tmp_path))) == 2
    assert manifest(tmp_path)["sources"]["rq1"]["runs"] == 1


def test_read_api_is_not_shadowed_by_a_submodule(tmp_path):
    import importlib
    import pkgutil

    import loopmath.priors as priors

    for mod in pkgutil.iter_modules(priors.__path__):
        importlib.import_module(f"loopmath.priors.{mod.name}")  # binds the submodule's name on the package
    for name in ("bundle_dir", "manifest", "sources", "bundle_docs", "iter_runs"):
        assert callable(getattr(priors, name)), name
    assert priors.sources() == sorted(priors.manifest()["sources"]) != []  # A priors/sources.py hid this
    assert priors.sources(tmp_path) == []


def test_empty_bundle_dir_reads_as_no_runs(tmp_path):
    assert list(bundle_docs(directory=tmp_path)) == []
    assert manifest(tmp_path)["sources"] == {}


def test_shipped_bundle_is_small_valid_and_consistent():
    from loopmath.priors.validate import validate_bundle_doc

    m = manifest(SHIPPED)
    if not m.get("sources"):
        pytest.skip("no bundle built in this checkout")
    total = 0
    for name, entry in m["sources"].items():
        path = SHIPPED / entry["file"]
        total += path.stat().st_size
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            docs = [json.loads(line) for line in fh if line.strip()]
        assert len(docs) == entry["runs"], name
        for doc in docs:
            assert doc["run"]["task"]["source"]["kind"] == name
            errors = [f for f in validate_bundle_doc(doc)[0] if f["level"] == "error"]
            assert errors == [], (doc["run"]["id"], errors[:2])
            text = json.dumps(doc)
            assert "/Users/" not in text and "\u2014" not in text
    assert total == m["size_bytes"] < 5_000_000
    assert not m.get("problems")


# ---- the run summary

MEMBERS = {"text": ["text"], "number": [5], "null": [None], "list": [[]], "true": [True], "two": ["x", 7]}
CONTAINERS = {"object": {"a": 1}, "empty-object": {}, "text": "xy", "empty-text": "", "number": 5, "zero": 0,
              "null": None, "true": True, "false": False}


def _members(doc: dict, shape: str) -> dict:
    """`doc` with the signals of `MEMBERS[shape]`, which are not objects, before its own and again after them."""
    out = copy.deepcopy(doc)
    bad = MEMBERS[shape]
    out["run"]["signals"] = [*copy.deepcopy(bad), *out["run"]["signals"], *copy.deepcopy(bad)]
    return out


def _signals(doc: dict, signals: object) -> dict:
    """`doc` with a copy of `signals` as its `run.signals`."""
    out = copy.deepcopy(doc)
    out["run"]["signals"] = copy.deepcopy(signals)
    return out


def _review_run(value: str) -> dict:
    """The shape of the run that found the raise: one run whose rule requires a `review` verdict."""
    review = {"id": "s1", "kind": "verdict", "name": "review", "value": value, "tier": "reported",
              "observed_at": "2026-11-04T00:00:00-08:00"}
    return {"run": {"id": "r1", "task": {"id": "t1", "type": "coding", "source": {"kind": "sweep"}},
                    "configuration": {"workflow": {"id": "w1"}}, "acceptance_rule": {"requires": ["review"]},
                    "signals": [review]}, "attempts": []}


def _score_run(values: tuple) -> dict:
    """A run whose rule is a score: its last value against the target decides."""
    scores = [{"id": f"s{i}", "kind": "score", "name": "tests_pass_fraction", "value": v, "tier": "reported",
               "observed_at": f"2026-11-04T00:0{i}:00-08:00"} for i, v in enumerate(values)]
    doc = _signals(_review_run("pass"), scores)
    doc["run"]["acceptance_rule"] = {"score": {"name": "tests_pass_fraction", "target": 0.5, "better": "higher"}}
    return doc


@pytest.mark.parametrize("shape", sorted(MEMBERS))
def test_the_run_summary_reads_a_verdict_past_a_signal_that_is_not_an_object(shape):
    for value, outcome in (("pass", "accepted"), ("reject", "not accepted")):
        clean = _review_run(value)
        assert run_summary([clean])["outcomes"] == {outcome: 1}
        assert run_summary([_members(clean, shape)]) == run_summary([clean])
    assert run_summary([_signals(_review_run("pass"), MEMBERS[shape])])["outcomes"] == {"unknown": 1}
    assert run_summary([_signals(_review_run("pass"), [])])["outcomes"] == {"unknown": 1}


@pytest.mark.parametrize("shape", sorted(MEMBERS))
def test_the_run_summary_reads_a_score_past_a_signal_that_is_not_an_object(shape):
    for values, outcome in (((0.2, 0.9), "accepted"), ((0.9, 0.2), "not accepted")):
        clean = _score_run(values)
        assert run_summary([clean])["outcomes"] == {outcome: 1}
        assert run_summary([_members(clean, shape)]) == run_summary([clean])
    assert run_summary([_signals(_score_run((0.9,)), MEMBERS[shape])])["outcomes"] == {"unknown": 1}


@pytest.mark.parametrize("shape", sorted(CONTAINERS))
def test_the_run_summary_reads_signals_that_are_not_a_list_as_none(shape):
    """Both walks: the verdicts a rule requires, and the scores of a rule with a score and no requires."""
    runs = [(_review_run("pass"), "accepted"), (_review_run("reject"), "not accepted"),
            (_score_run((0.2, 0.9)), "accepted"), (_score_run((0.9, 0.2)), "not accepted")]
    for doc, outcome in runs:
        assert run_summary([doc])["outcomes"] == {outcome: 1}
        assert run_summary([_signals(doc, CONTAINERS[shape])])["outcomes"] == {"unknown": 1}


# ---- the clock of the shipped files

TIME = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d")
DATE = re.compile(r"(19|20)\d\d-[01]\d-[0-3]\d")
COMPACT = re.compile(r"(?<![0-9A-Za-z])(19|20)\d\d[01]\d[0-3]\d(?![0-9A-Za-z])")
OFFSET = re.compile(r"[+-]\d\d:\d\d")
SYNTHETIC = re.compile(r"^1970-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
TIME_KEYS = {"started_at", "ended_at", "observed_at", "emitted_at"}
ANY_DATE = re.compile(r"\d{4}-\d\d-\d\d")


def _walk(obj, path=()):
    """(key path, scalar) for every value, but the price table's as-of date."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not (k == "date" and path[-1:] == ("tariff",)):
                yield from _walk(v, path + (k,))
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk(v, path)
    else:
        yield path, obj


def _shipped():
    m = manifest(SHIPPED)
    if not m.get("sources"):
        pytest.skip("no bundle built in this checkout")
    docs = {}
    for name, entry in m["sources"].items():
        with gzip.open(SHIPPED / entry["file"], "rt", encoding="utf-8") as fh:
            docs[name] = [json.loads(line) for line in fh if line.strip()]
    return m, docs


# Our runs' real times fall in 2026; a Unix-seconds number within a year of that range is a leak.
_LO = datetime(2025, 8, 1, tzinfo=timezone.utc).timestamp()
_HI = datetime(2027, 10, 1, tzinfo=timezone.utc).timestamp()


def _assert_clean(obj, *, allow=()):
    for path, leaf in _walk(obj):
        if isinstance(leaf, str):
            if path in allow:
                continue
            assert not COMPACT.search(leaf), (path, leaf)
            assert all(m.group().startswith("1970-") for m in DATE.finditer(leaf)), (path, leaf)  # notes name the epoch
            if path[-1:] and path[-1] in TIME_KEYS:
                assert SYNTHETIC.match(leaf), (path, leaf)
            assert not (TIME.search(leaf) and OFFSET.search(leaf)), (path, leaf)
        elif isinstance(leaf, (int, float)) and not isinstance(leaf, bool) and not str(path[-1]).endswith("tokens"):
            for scale in (1, 1e3, 1e6):
                assert not _LO <= leaf / scale <= _HI, (path, leaf)


def test_the_shipped_runs_carry_no_real_time():
    _, docs = _shipped()
    assert set(docs) >= {"sweep", "e0", "rq1", "lanes"}
    for name, runs in docs.items():
        _assert_clean(runs)
        for d in runs:
            assert d["run"]["started_at"] == EPOCH_TEXT, (name, d["run"]["id"])
            assert d["run"]["ext"]["dev.loopmath.prior"]["clock"] == CLOCK, (name, d["run"]["id"])


def test_the_shipped_manifest_carries_the_build_date_only():
    m, _ = _shipped()
    assert re.fullmatch(r"\d{4}-\d\d-\d\d", m["built_at"])
    _assert_clean(m, allow={("built_at",)})


def _leaves(obj):
    """Every key and scalar of a document, recursively, but the price table's as-of date (public, one per table)."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _leaves({t: x for t, x in v.items() if t != "date"} if k == "tariff" else v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _leaves(v)
    else:
        yield obj


def test_the_shipped_lanes_runs_carry_no_real_time():
    docs = list(bundle_docs(sources=(LANES,)))
    assert docs
    for leaf in _leaves(docs):
        if isinstance(leaf, str) and (ANY_DATE.search(leaf) or OFFSET.search(leaf)):
            assert leaf.startswith("1970-01-01T") and leaf.endswith("Z") and not OFFSET.search(leaf), leaf
