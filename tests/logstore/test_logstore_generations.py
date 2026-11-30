"""The generations: one at a time, switched when complete, and never a half of one."""

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from logstore_helpers import TABLE, filled, files_of, generation, held, log_of, rich_log, run_files
from loopmath.app import build
from loopmath.contracts import answers, builders, fakes, pipeline, readings
from loopmath.contracts import prices as price_tables
from loopmath.contracts.canon import sha256
from loopmath.contracts.testing import a_row, a_score, a_truth, dearer, define
from loopmath.contracts.values import is_name
from loopmath.logstore import LogStore
from loopmath.logstore import generation as generations
from loopmath.store import lock

SRC = Path(generations.__file__).resolve().parents[2]


def small_log():
    return log_of(builders.build_log(a_truth(), builders.Plan(blocks=2), 1))


def generation_names(home):
    return sorted(p.name for p in (home / "store").glob("gen-*"))


def test_what_is_in_the_folder(tmp_path):
    log = small_log()
    store = filled(tmp_path, log, LogStore)
    store.cache("key_1", answers.seal({"schema": "loopmath.next/1"}))
    inside = {p.name for p in (tmp_path / "store").iterdir()}
    assert inside == {"lock", "current", "answers", generation(tmp_path).name}
    assert {p.name for p in generation(tmp_path).iterdir()} == {"made.json", "runs", "state.json"}
    made = json.loads((generation(tmp_path) / "made.json").read_text())
    there = {name: sha256(data) for name, data in files_of(generation(tmp_path)).items() if name != "made.json"}
    assert made == {"generation": generation(tmp_path).name, "files": there}
    names = {f"{d['run']['ext']['dev.loopmath.log']['run']}.ocp.json" for d in store.runs(None)}
    assert set(run_files(tmp_path)) == names and len(names) == 12
    state = json.loads((generation(tmp_path) / "state.json").read_text())
    assert state["as_of"] == store.as_of and set(store.as_of) == {"log", "prices", "software", "files"}


def test_nothing_changed_reads_and_writes_nothing(tmp_path, monkeypatch):
    log = small_log()
    store = filled(tmp_path, log, LogStore)
    was = {p: p.stat().st_mtime_ns for p in (tmp_path / "store").rglob("*")}
    monkeypatch.setattr(LogStore, "_current", lambda self: 1 / 0)
    assert store.refresh(log, TABLE) == store.as_of and store.folds == 1
    assert {p: p.stat().st_mtime_ns for p in (tmp_path / "store").rglob("*")} == was


def test_a_line_or_a_price_table_makes_a_new_generation_and_the_old_one_goes(tmp_path):
    log = small_log()
    store = filled(tmp_path, log, LogStore)
    names = [generation(tmp_path).name]
    log.append([a_row("another")])
    store.refresh(log, TABLE)
    names.append(generation(tmp_path).name)
    store.refresh(log, price_tables.load(dearer(tmp_path / "prices")))
    names.append(generation(tmp_path).name)
    assert len(set(names)) == 3 and store.folds == 3
    assert generation_names(tmp_path) == [names[-1]]


def test_another_version_of_the_software_folds_again(tmp_path, monkeypatch):
    log = small_log()
    filled(tmp_path, log, LogStore)
    old = generation(tmp_path).name
    monkeypatch.setattr(generations, "SOFTWARE", "loopmath-of-tomorrow")
    assert filled(tmp_path, log, LogStore).folds == 1
    assert generation_names(tmp_path) == [generation(tmp_path).name] != [old]


def test_reopening_a_store_without_reading_origins_refolds_the_same_log(tmp_path, monkeypatch):
    app = build(home=tmp_path)
    define(app, a_truth(judges={"j1": builders.Reader()}), builders.Plan())
    assert app.log.append([
        a_row("pass", experiment="exp-1", arm="old", outcome={"accepted": True, "by": "j1"}),
        a_row("graded", experiment="exp-1", arm="new"),
        a_score("reading", "graded", value=1, origin="direct_outcome"),
    ]).ok
    raw = files_of(tmp_path / "log")
    assert any(name.endswith(".jsonl") for name in raw)

    # Layout 1 discarded the source of row outcomes and copied every extra field from a score line.
    from_outcome = readings.from_outcome

    def old_outcomes(row, experiment):
        found = from_outcome(row, experiment)
        for reading in found:
            reading.pop("origin", None)
        return found

    with monkeypatch.context() as old:
        old.setattr(generations, "LAYOUT", 1)
        old.setattr(readings, "from_outcome", old_outcomes)
        old.setattr(readings, "from_line", lambda line: {k: v for k, v in line.items() if k not in ("schema", "kind")})
        pipeline.refresh(app)
        assert filled(tmp_path, app.log, LogStore).folds == 0

    reopened = build(home=tmp_path)
    look = pipeline.look(reopened, "exp-1")
    assert {r["run"]: r["origin"] for r in look.state.used} == {"pass": "direct_outcome", "graded": "judge"}
    assert look.scores.quality["pass"] == (1.0, 0.0)
    value, sd = look.scores.quality["graded"]
    assert value == 1.0 and sd > 0
    assert reopened.store.folds == 1 and filled(tmp_path, reopened.log, LogStore).folds == 0
    assert files_of(tmp_path / "log") == raw


def test_a_reader_that_started_on_the_old_generation_finishes_on_it(tmp_path):
    log = small_log()
    reader = filled(tmp_path, log, LogStore)
    was = held(reader)
    log.append([a_row("another")])
    writer = filled(tmp_path, log, LogStore)
    assert len(writer.runs(None)) == 13
    assert held(reader) == was and len(reader.runs("exp-1")) == 12
    reader.refresh(log, TABLE)
    assert reader.folds == 1 and held(reader) == held(writer)  # it took the one the writer made


def test_a_reader_whose_generation_goes_while_it_is_read_takes_the_next(tmp_path, monkeypatch):
    log = small_log()
    filled(tmp_path, log, LogStore)
    reading, whole = [], generations.unpack

    def unpack(get):
        def slow(file):
            if reading == ["state.json"]:  # the state is read and no run is, and another process makes the next one
                reading.append("gone")
                log.append([a_row("another")])
                filled(tmp_path, log, LogStore)
            reading.append(file)
            return get(file)

        return whole(slow if not reading else get)

    monkeypatch.setattr("loopmath.logstore.store.unpack", unpack)
    reader = filled(tmp_path, log, LogStore)
    assert reading[:2] == ["state.json", "gone"] and len(reader.runs(None)) == 13
    assert reader.as_of["log"] == log.stamp()


KILLED = """
import os, sys
from pathlib import Path
sys.path.insert(0, {tests!r})
from logstore_helpers import TABLE, log_of
from loopmath.contracts import builders, fakes
from loopmath.contracts.testing import a_row, a_truth
from loopmath.logstore import LogStore, store as module

log = log_of(builders.build_log(a_truth(), builders.Plan(blocks=2), 1))
store = LogStore({home!r})
store.refresh(log, TABLE)
log.append([a_row("another"), a_row("and-another")])
write, open_fd, left = Path.write_bytes, os.fdopen, [{files}]

def dies(self, data):
    if left[0] == 0:
        write(self, data[:len(data) // 2])
        os._exit(7)
    left[0] -= 1
    return write(self, data)

class Dies:  # a file that was opened by its descriptor, of which half is written
    def __init__(self, held):
        self.held = held

    def __enter__(self):
        return self

    def __exit__(self, *given):
        self.held.close()

    def __getattr__(self, name):
        return getattr(self.held, name)

    def write(self, data):
        if left[0] == 0:
            self.held.write(data[:len(data) // 2])
            self.held.flush()
            os._exit(7)
        left[0] -= 1
        return self.held.write(data)

def dies_at_the_switch(*given, **more):
    os._exit(7)

if {files} >= 0:
    Path.write_bytes = dies
    os.fdopen = lambda fd, mode, *more: Dies(open_fd(fd, mode, *more)) if mode == "wb" else open_fd(fd, mode, *more)
elif {files} == -1:
    module.replace = dies_at_the_switch
elif {files} == -2:
    take = LogStore._take_out
    LogStore._take_out = lambda self, place: os._exit(7) if (self.folder / place).exists() else take(self, place)
else:
    module.atomic_write_bytes = dies_at_the_switch
store.{door}(log, TABLE)
"""


def kill(home, files, door="refresh"):
    code = KILLED.format(tests=str(Path(__file__).parent), home=str(home), files=files, door=door)
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 7, done.stderr


# In the middle of the list, of a run, of the state or of the pointer, or at the switch.
@pytest.mark.parametrize("files", [0, 1, 8, 14, 15, 16, -1])
def test_a_process_killed_during_a_fold_leaves_the_old_generation_in_use(files, tmp_path):
    log = small_log()
    filled(tmp_path / "fine", log, LogStore)
    kill(tmp_path / "home", files)
    new = [p for p in (tmp_path / "home" / "store").glob("gen-*") if p.name != generation(tmp_path / "home").name]
    for folder in new:  # what is there is whole
        there = files_of(folder)
        made = json.loads(there.pop("made.json", b'{"files": {}}'))["files"]
        assert {name: sha256(data) for name, data in there.items()}.items() <= made.items()
    cold = filled(tmp_path / "home", log, LogStore)
    assert cold.folds == 0 and generation(tmp_path / "home").name == generation(tmp_path / "fine").name
    assert held(cold) == held(filled(None, log, fakes.FakeStore))
    assert run_files(tmp_path / "home") == run_files(tmp_path / "fine")
    log.append([a_row("another"), a_row("and-another")])  # the same log that was being folded, over what is left of it
    after = filled(tmp_path / "home", log, LogStore)
    assert after.folds == 1 and held(after) == held(filled(None, log, fakes.FakeStore)) and after.left == []
    assert generation_names(tmp_path / "home") == [generation(tmp_path / "home").name]
    assert generation(tmp_path / "home").name.count("-") == 1 and len(run_files(tmp_path / "home")) == 14
    rest = [p.name for p in (tmp_path / "home" / "store").iterdir() if not p.name.startswith("gen-")]
    cut_short = [name for name in rest if name not in ("lock", "current")]  # what was being written stays, unused
    assert len(cut_short) == (files >= 0) and all(name.startswith((".part-", ".current.")) for name in cut_short)


def test_a_process_killed_after_the_switch_leaves_the_new_one_in_use(tmp_path):
    kill(tmp_path, -2)
    log = small_log()
    log.append([a_row("another"), a_row("and-another")])
    assert len(generation_names(tmp_path)) == 2
    assert filled(tmp_path, log, LogStore).folds == 0
    log.append([a_row("a-third")])
    assert filled(tmp_path, log, LogStore).folds == 1
    assert generation_names(tmp_path) == [generation(tmp_path).name]


def test_a_process_killed_during_a_rebuild_leaves_nothing_that_is_used(tmp_path):
    kill(tmp_path, 3, "rebuild")
    log = small_log()
    log.append([a_row("another"), a_row("and-another")])
    assert not (tmp_path / "store" / "current").exists()
    store = filled(tmp_path, log, LogStore)
    assert store.folds == 1 and held(store) == held(filled(None, log, fakes.FakeStore))


def test_a_process_killed_while_it_deletes_leaves_what_the_next_one_can_delete(tmp_path):
    log = small_log()
    store = filled(tmp_path, log, LogStore)
    old = generation(tmp_path)
    sorted((old / "runs").iterdir())[0].unlink()  # it had begun: the list is the last to go
    (old / "state.json").unlink()
    log.append([a_row("another")])
    store.refresh(log, TABLE)
    assert generation_names(tmp_path) == [generation(tmp_path).name] and not old.exists() and store.left == []


def test_a_rebuild_deletes_the_generations_first(tmp_path, monkeypatch):
    log, seen = small_log(), []
    store = filled(tmp_path, log, LogStore)
    pack = generations.pack
    monkeypatch.setattr("loopmath.logstore.store.pack", lambda *given: seen.append(
        (generation_names(tmp_path), (tmp_path / "store" / "current").exists())) or pack(*given))
    store.rebuild(log, TABLE)
    assert seen == [([], False)] and generation_names(tmp_path) == [generation(tmp_path).name]


def denied(*given, **more):
    raise PermissionError


def test_an_old_generation_that_cannot_be_deleted_is_no_reason_to_fail(tmp_path, monkeypatch):
    log = small_log()
    store = filled(tmp_path, log, LogStore)
    old = generation(tmp_path)
    log.append([a_row("another")])
    with monkeypatch.context() as patched:
        patched.setattr("loopmath.logstore.store.delete_file", denied)
        store.refresh(log, TABLE)
    assert old.exists() and generation(tmp_path) != old and filled(tmp_path, log, LogStore).folds == 0
    log.append([a_row("a-third")])
    store.refresh(log, TABLE)
    assert generation_names(tmp_path) == [generation(tmp_path).name]


def cut(path):
    path.write_bytes(path.read_bytes()[:-20])


DAMAGE = {
    "a run is cut": lambda g: cut(sorted((g / "runs").iterdir())[3]),
    "a run is another": lambda g: sorted((g / "runs").iterdir())[3].write_text("{}"),
    "a run is gone": lambda g: sorted((g / "runs").iterdir())[3].unlink(),
    "the state is cut": lambda g: cut(g / "state.json"),
    "the state is empty": lambda g: (g / "state.json").write_text("{}"),
    "the state is a list": lambda g: (g / "state.json").write_text("[]"),
    "the state is a number": lambda g: (g / "state.json").write_text("3"),
    "the state is not text": lambda g: (g / "state.json").write_bytes(b"\xff\xfe{"),
    "the state is gone": lambda g: (g / "state.json").unlink(),
    "the pointer is empty": lambda g: (g.parent / "current").write_text(""),
    "the pointer is not text": lambda g: (g.parent / "current").write_bytes(b"\xff\xfe"),
    "the pointer is gone": lambda g: (g.parent / "current").unlink(),
    "the pointer names nothing": lambda g: (g.parent / "current").write_text("gen-nothing"),
    "a file is too many": lambda g: (g / "runs" / "more.ocp.json").write_text("{}") and cut(g / "state.json"),
    "a run is a link": lambda g: link(sorted((g / "runs").iterdir())[3]),
    "a run is a folder": lambda g: (sorted((g / "runs").iterdir())[3].unlink(), (g / "runs" / "a.ocp.json").mkdir()),
    "the list is cut": lambda g: cut(g / "made.json"),
    "the list is empty": lambda g: (g / "made.json").write_text("{}"),
    "the list is another": lambda g: (g / "made.json").write_text(
        (g / "made.json").read_text().replace("gen-", "gen-0")),
    "the list is gone": lambda g: (g / "made.json").unlink(),
    "the pointer is of no list": lambda g: (g.parent / "current").write_text(g.name),
    "the pointer is of another list": lambda g: (g.parent / "current").write_text(f"{g.name} {'0' * 64}"),
    "the pointer leads outside": lambda g: (g.parent / "current").write_text(f"../../fine/store/{g.name} {'0' * 64}"),
}
IN_DOUBT = {"a run is cut", "a run is another", "the state is cut", "the state is empty", "the state is a list",
            "the state is a number", "the state is not text", "a file is too many", "a run is a link",
            "a run is a folder", "the list is cut", "the list is empty", "the list is another", "the list is gone"}
# In doubt: something in the folder is not what the store wrote there. It stays, and the next one goes beside it.


def link(path):
    path.unlink()
    path.symlink_to(path.parent)


@pytest.mark.parametrize("name", DAMAGE)
def test_a_damaged_generation_is_made_again(name, tmp_path):
    log = rich_log()
    filled(tmp_path / "fine", log, LogStore)
    filled(tmp_path / "home", log, LogStore)
    was = generation(tmp_path / "home")
    DAMAGE[name](was)
    again = filled(tmp_path / "home", log, LogStore)
    assert again.folds == 1 and held(again) == held(filled(None, log, fakes.FakeStore))
    now, whole = files_of(generation(tmp_path / "home")), files_of(generation(tmp_path / "fine"))
    assert (generation(tmp_path / "home") == was) == (name not in IN_DOUBT) and was.exists()
    assert again.left == ([was.name] if name in IN_DOUBT else [])
    assert {**now, "made.json": b""} == {**whole, "made.json": b""}
    assert (now["made.json"] == whole["made.json"]) == (name not in IN_DOUBT)
    assert filled(tmp_path / "home", log, LogStore).folds == 0


IDS = ["a:b", "A", "a", "B-1", "b-1", "B-1 ", "_x", ".x", "-x", "r" * 300, "é", "é" * 60, "run/../../x", "a%3Ab",
       "a\tb", "CON", "..", "x.ocp.json"]


def test_any_id_of_a_run_is_found_warm_and_cold(tmp_path):
    log = fakes.FakeLog()
    scores = [a_score(f"s {i}", i) for i in IDS if is_name(i) and len(i) < 150]  # not every id of a run is a name
    report = log.append([*map(a_row, IDS), *scores])
    assert report.ok, report.to_dict()
    for store in (filled(tmp_path, log, LogStore), filled(tmp_path, log, LogStore)):
        for ident in IDS:
            doc = store.run(ident)
            assert doc["run"]["ext"]["dev.loopmath.log"]["run"] == ident
            assert [s["value"] for s in doc["run"]["signals"]] == [0.5 for s in scores if s["run"] == ident]
    assert store.folds == 0 and len(run_files(tmp_path)) == len(IDS)
    assert all(p.resolve().parent.name == "runs" for p in (generation(tmp_path) / "runs").iterdir())


def test_a_file_name_depends_on_the_ids_alone():
    names = generations.file_names(["A", "a", "b", "_c", "r" * 300])
    assert names == {**generations.file_names(["r" * 300, "_c", "b", "a", "A"])}
    assert names["b"] == "b.ocp.json" and len({n.lower() for n in names.values()}) == 5
    assert all(n.startswith("_") for i, n in names.items() if i != "b")
    assert generations.file_names(["A"]) == {"A": "A.ocp.json"}


def test_two_readers_of_a_moved_log_fold_it_once(tmp_path):
    log = small_log()
    filled(tmp_path, log, LogStore)
    log.append([a_row("another")])
    stores = [LogStore(tmp_path) for _ in range(4)]
    threads = [threading.Thread(target=s.refresh, args=(log, TABLE)) for s in stores]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sum(s.folds for s in stores) == 1 and len({held(s) for s in stores}) == 1
    assert generation_names(tmp_path) == [generation(tmp_path).name]


def test_the_last_to_write_has_the_newest_log(tmp_path, monkeypatch):
    """A process that waited for the lock looks at the log again when it has it."""
    log = small_log()
    store, read = LogStore(tmp_path), LogStore._read

    def moved_meanwhile(self, snapshot, prices):
        if len(log.read(["run"])) == 12:
            log.append([a_row("another")])
        return read(self, snapshot, prices)

    monkeypatch.setattr(LogStore, "_read", moved_meanwhile)
    store.refresh(log, TABLE)
    assert len(store.runs(None)) == 13 and store.as_of["log"] == log.stamp()


def held_lock(folder):
    """Hold the lock in another thread until it is told to let go."""
    has, go = threading.Event(), threading.Event()

    def hold():
        with lock.store_lock(folder):
            has.set()
            go.wait(60)

    thread = threading.Thread(target=hold)
    thread.start()
    assert has.wait(10)
    return lambda: (go.set(), thread.join())


def test_a_lock_that_is_held_too_long_keeps_nobody_from_an_answer(tmp_path, monkeypatch):
    log = small_log()
    filled(tmp_path, log, LogStore)
    old = generation(tmp_path).name
    log.append([a_row("another")])
    monkeypatch.setattr(lock, "LOCK_TIMEOUT_S", 0.1)
    let_go = held_lock(tmp_path / "store")
    try:
        store = filled(tmp_path, log, LogStore)
        assert len(store.runs(None)) == 13 and held(store) == held(filled(None, log, fakes.FakeStore))
        assert generation(tmp_path).name == old
        with pytest.raises(lock.StoreLocked):
            store.rebuild(log, TABLE)
    finally:
        let_go()
    assert filled(tmp_path, log, LogStore).folds == 1 and generation(tmp_path).name != old


def test_a_folder_that_cannot_be_written_to_keeps_nobody_from_an_answer(tmp_path):
    (tmp_path / "store").write_text("in the way")
    log = small_log()
    store = filled(tmp_path, log, LogStore)
    assert held(store) == held(filled(None, log, fakes.FakeStore))
    one = answers.seal({"schema": "loopmath.next/1"})
    store.cache("key_1", one)
    assert store.cached("key_1") is None and store.answer(one["id"]) is None
    with pytest.raises(OSError):
        store.rebuild(log, TABLE)
    assert (tmp_path / "store").read_text() == "in the way"


def test_a_disk_that_is_full_leaves_the_old_generation(tmp_path, monkeypatch):
    log = small_log()
    filled(tmp_path, log, LogStore)
    old = generation(tmp_path).name
    log.append([a_row("another")])
    open_fd = os.fdopen

    class Full:
        def __init__(self, held):
            self.held = held

        def __enter__(self):
            return self

        def __exit__(self, *given):
            self.held.close()

        def write(self, data):
            self.held.write(data[:10])
            if b'"as_of"' in data:  # the state
                raise OSError(28, "No space left on device")
            return self.held.write(data[10:])

    monkeypatch.setattr(os, "fdopen", lambda fd, mode, *more: Full(open_fd(fd, mode)) if mode == "wb"
                        else open_fd(fd, mode, *more))
    store = filled(tmp_path, log, LogStore)
    assert store.folds == 1 and len(store.runs(None)) == 13 and generation(tmp_path).name == old
    assert not list((tmp_path / "store").glob(".*"))  # what could not be written whole is gone
    monkeypatch.undo()
    after = filled(tmp_path, log, LogStore)
    assert len(after.runs(None)) == 13 and generation(tmp_path).name != old and after.left == []


def test_a_log_that_cannot_be_read_is_an_error(tmp_path):
    log = small_log()
    log.snapshot = lambda: (_ for _ in ()).throw(PermissionError("the log"))
    with pytest.raises(PermissionError):
        LogStore(tmp_path).refresh(log, TABLE)
    assert not (tmp_path / "store").exists()


def test_two_homes_and_two_logs_do_not_meet(tmp_path):
    one, two = small_log(), rich_log()
    a, b = filled(tmp_path / "a", one, LogStore), filled(tmp_path / "b", two, LogStore)
    assert held(a) != held(b) and len(filled(tmp_path / "a", one, LogStore).runs(None)) == 12
    shared = filled(tmp_path / "a", two, LogStore)  # another log under the same home: the store is of that one then
    assert held(shared) == held(b) and held(a) == held(filled(tmp_path / "c", one, LogStore))
