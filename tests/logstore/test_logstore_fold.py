"""What the store makes of a log: the same as `FakeStore`, and the same bytes whenever and wherever it is made."""

import json
import random
import time

import pytest

from logstore_helpers import TABLE, document_log, filled, generation, held, log_of, rich_log, run_files
from loopmath.contracts import builders, ext, fakes, lines, state
from loopmath.contracts.builders import Arm, Plan, Reader, Study
from loopmath.contracts.canon import canonical
from loopmath.contracts.testing import a_row, a_score, a_truth
from loopmath.logstore import LogStore
from loopmath.ocp import conformance

JUDGES = {"j1": Reader(noise=0.05, calls=2), "ana": Reader(bias=0.1, by="person", share=0.5, usd=2.0, minutes=3.0, sd=0.1)}
TOKENS = {"old": Arm(0.5, base=True, tokens={"input": 1000000, "output": 1000}, model="claude-opus-5-5"),
          "new": Arm(0.7, 0.0000004, parts={"prompt": "v2"})}
BUILT = {
    "plain": lambda: builders.build_log(a_truth(), Plan(), 1),
    "late, failed, no dollars": lambda: builders.build_log(a_truth(late=0.3, failed=0.2, no_usd=0.3), Plan(), 2),
    "two judges": lambda: builders.build_log(a_truth(judges=JUDGES), Plan(blocks=2), 3),
    "criteria": lambda: builders.build_log(a_truth(criteria={"a": 0.1, "b": -0.1}), Plan(blocks=2), 4),
    "outcomes": lambda: builders.build_log(a_truth(judges={"outcome": Reader()}), Plan(form="outcome"), 5),
    "accepted": lambda: builders.build_log(a_truth(judges={"outcome": Reader()}), Plan(
        form="accepted", goal={"kind": "cost_per_accepted", "accept_at": 0.5}), 6),
    "a range, lower is better": lambda: builders.build_log(a_truth(), Plan(score="depth", range=(1.0, 5.0), better="lower",
                                                                          held_back=("t3",)), 7),
    "tokens": lambda: builders.build_log(a_truth(arms=TOKENS), Plan(blocks=2), 8),
    "a study": lambda: builders.build_study(Study({"a": {"x": 0.4, "y": 0.5}, "b": {"x": 0.6, "y": 0.7}},
                                                  {"i1": 0.1, "i2": -0.1}, JUDGES), 9),
}
LOGS = {**{name: lambda made=made: log_of(made()) for name, made in BUILT.items()}, "much in it": rich_log,
        "a document": document_log, "empty": fakes.FakeLog}


@pytest.mark.parametrize("name", LOGS)
def test_it_and_the_fake_store_agree(name, tmp_path):
    log = LOGS[name]()
    fake, warm = filled(None, log, fakes.FakeStore), filled(tmp_path, log, LogStore)
    cold = filled(tmp_path, log, LogStore)
    assert (warm.folds, cold.folds) == (1, 0)
    assert held(warm) == held(fake)
    assert held(cold) == held(fake)
    for store in (warm, cold):
        assert store.experiments() == fake.experiments()
        for doc in fake.runs(None):
            ident = doc["run"]["ext"]["dev.loopmath.log"]["run"]
            assert canonical(store.run(ident)) == canonical(doc)


@pytest.mark.parametrize("name", LOGS)
def test_every_document_passes_the_check_of_its_version_and_the_check_of_our_keys(name, tmp_path):
    log = LOGS[name]()
    store = filled(tmp_path, log, LogStore)
    flows = {line["experiment"]: json.loads(log.attached(line["document"]["sha256"]))
             for line in log.read(["experiment"]) if line["event"] == "define"}
    for doc in store.runs(None):
        about = [flows[doc["run"]["flow"]["id"]]] if doc["run"].get("flow") else []
        found = [f for several in conformance.validate_many([*about, doc]) for f in several]
        bad = [f for f in [*found, *conformance.validate_doc(doc)] if f.level == "error"]
        assert not bad, bad[:3]
        assert not ext.check_ext(doc)


def scattered(log, seed):
    """The lines of a log in another order, over other files, some of them twice with their members in another order."""
    rng = random.Random(seed)
    every = [line for line in log.read()] + [line for line in log.snapshot().held]
    rng.shuffle(every)
    out = fakes.FakeLog()
    out.docs = dict(log.docs)
    data = {f"w{i}.jsonl": b"" for i in range(3)}
    for line in every:
        data[rng.choice(sorted(data))] += lines.to_bytes(line)
        if rng.random() < 0.3:
            turned = json.loads(json.dumps(line), object_pairs_hook=lambda pairs: dict(reversed(pairs)))
            data[rng.choice(sorted(data))] += lines.to_bytes(turned)
    names = list(data)
    rng.shuffle(names)
    out.files = {name: data[name] for name in names}
    return out


@pytest.mark.parametrize("name", LOGS)
def test_shuffled_lines_and_files_give_the_same_bytes(name, tmp_path):
    log = LOGS[name]()
    filled(tmp_path / "one", log, LogStore)
    for seed in range(3):
        other = filled(tmp_path / f"other{seed}", scattered(log, seed), LogStore)
        assert run_files(tmp_path / f"other{seed}") == run_files(tmp_path / "one")
        assert [w["text"] for w in other.report() if w["code"].startswith("waiting")] == [
            w["text"] for w in filled(None, log, fakes.FakeStore).report()
            if w["code"].startswith("waiting") and "hand.jsonl" not in w["text"]]


@pytest.mark.parametrize("name", LOGS)
def test_delete_and_rebuild_the_same_bytes(name, tmp_path):
    log = LOGS[name]()
    store = filled(tmp_path, log, LogStore)
    before, was = run_files(tmp_path), held(store)
    everything = {p.name: p.read_bytes() for p in generation(tmp_path).rglob("*.json")}
    store.rebuild(log, TABLE)
    assert store.folds == 2 and held(store) == was and run_files(tmp_path) == before
    assert {p.name: p.read_bytes() for p in generation(tmp_path).rglob("*.json")} == everything


def test_twice_a_second_apart_where_no_harness_folder_is_the_same_bytes(tmp_path, monkeypatch):
    here, there = tmp_path / "here", tmp_path / "there"
    (here / "harness").mkdir(parents=True)
    (here / "harness" / "config.toml").write_text('model = "claude-opus-5-5"\n')
    (here / "harness" / "AGENTS.md").write_text("Be brief.\n")
    there.mkdir()
    rows = [a_row("r-path", harness=str(here / "harness"), arm="a"), a_row("r-near", harness="harness", agent="codex"),
            a_row("r-tokens", model="claude-opus-5-5", cost={"tokens": {"input": 5000, "output": 7}}),
            a_row("r-timed", started_at="2026-11-02T00:00:00+00:00", harness=None)]  # only the last has a time
    log = fakes.FakeLog()
    assert log.append([*rows, a_score("s-1", "r-near")]).ok
    monkeypatch.chdir(here)
    monkeypatch.setenv("HOME", str(here))
    filled(tmp_path / "one", log, LogStore)
    (here / "harness").rename(tmp_path / "gone")
    copy = fakes.FakeLog()
    copy.files = {name: bytes(data) for name, data in log.files.items()}
    monkeypatch.chdir(there)
    monkeypatch.setenv("HOME", str(there))
    for name in ("two", "three"):
        time.sleep(1.1)
        filled(tmp_path / name, copy, LogStore)
        assert run_files(tmp_path / name) == run_files(tmp_path / "one")
        assert (generation(tmp_path / name) / "state.json").read_bytes() == (
            generation(tmp_path / "one") / "state.json").read_bytes()


def test_a_late_score_finds_its_run_by_the_id_of_its_line_and_edits_that_document_alone(tmp_path):
    built = builders.build_log(a_truth(late=0.4), Plan(blocks=2), 2)
    log = log_of(built, late=False)
    store = filled(tmp_path, log, LogStore)
    before = run_files(tmp_path)
    late = built.late[0]
    ident = store.run(late["run"])["run"]["id"]
    assert ident != late["run"] and not store.run(late["run"])["run"]["signals"]
    with pytest.raises(KeyError):
        store.run(ident)
    assert log.append([late]).ok
    store.refresh(log, TABLE)
    after = run_files(tmp_path)
    assert [n for n in after if after[n] != before[n]] == [f"{late['run']}.ocp.json"] and after.keys() == before.keys()
    assert [s["id"] for s in store.run(late["run"])["run"]["signals"]] == [late["id"]]


def test_a_second_reading_by_one_judge_is_a_second_signal(tmp_path):
    log = fakes.FakeLog()
    log.append([a_row(), a_score("s-1", call="1"), a_score("s-2", call="2", value=0.7)])
    store = filled(tmp_path, log, LogStore)
    assert [(s["id"], s["value"]) for s in store.run("r-1")["run"]["signals"]] == [("s-1", 0.5), ("s-2", 0.7)]


def test_a_correction_is_kept_beside_the_reading_it_replaces(tmp_path):
    built = builders.build_log(a_truth(), Plan(blocks=1), 1)
    log = log_of(built)
    run = lines.line_id(built.lines[1])
    first = built.lines[2]
    assert log.append([a_score("s-fixed", run, value=0.125, replaces=first["id"], at="2026-11-09T00:00:00+00:00")]).ok
    store = filled(tmp_path, log, LogStore)
    assert {s["id"] for s in store.run(run)["run"]["signals"]} == {first["id"], "s-fixed"}
    seen = state.loop_state(store, store.experiment("exp-1"))
    assert [u["value"] for u in seen.used if u["run"] == run] == [0.125]
    assert first["id"] in {s["id"] for s in seen.skipped}


def test_a_score_that_waits_is_filled_when_its_run_arrives(tmp_path):
    log = fakes.FakeLog()
    log.append([a_score(), a_score("s-2", "r-2")])
    store = filled(tmp_path, log, LogStore)
    assert store.runs(None) == [] and [w["code"] for w in store.report()] == ["waiting_run"] * 2
    log.append([a_row()])
    store.refresh(log, TABLE)
    assert [s["id"] for s in store.run("r-1")["run"]["signals"]] == ["s-1"]
    assert [w["code"] for w in filled(tmp_path, log, LogStore).report()] == ["waiting_run"]


def test_a_run_line_with_a_document(tmp_path):
    log = document_log()
    store = filled(tmp_path, log, LogStore)
    doc = store.run("run_theirs")
    assert doc["run"]["id"] == "run_theirs" and "run_theirs.ocp.json" in run_files(tmp_path)
    signals = {s["id"]: s for s in doc["run"]["signals"]}
    assert "s-theirs" in signals and len(signals) > 1  # what the document held, and what came in the log
    assert "run_theirs" in [d["run"]["ext"]["dev.loopmath.log"]["run"] for d in store.runs("exp-1")]


def test_a_document_that_comes_later(tmp_path):
    full = document_log()
    sha = next(line for line in full.read(["run"]) if line.get("document"))["document"]["sha256"]
    log = fakes.FakeLog()
    log.files, log.docs = full.files, {k: v for k, v in full.docs.items() if k != sha}
    store = filled(tmp_path, log, LogStore)
    assert "waiting_document" in {w["code"] for w in store.report()}
    with pytest.raises(KeyError):
        store.run("run_theirs")
    log.docs[sha] = full.docs[sha]
    store.refresh(log, TABLE)
    assert store.run("run_theirs") and store.report() == []


def test_a_run_of_a_candidate_that_is_not_listed_is_there(tmp_path):
    store = filled(tmp_path, rich_log(), LogStore)
    assert "r-odd" in [d["run"]["ext"]["dev.loopmath.log"]["run"] for d in store.runs("exp-3")]
