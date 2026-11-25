"""The log in folders: its files, its lock, what a kill leaves behind, and what it is like to read."""

import errno
import gc
import itertools
import json
import multiprocessing
import os
import random
import signal
import threading
import time

import pytest

from loopmath.contracts import builders, lines, testing
from loopmath.contracts.canon import canonical, sha256
from loopmath.contracts.interfaces import Log
from loopmath.contracts.testing import a_row, a_score, an_input
from loopmath.log import FolderLog, folder as module

SPAWN = multiprocessing.get_context("spawn")


def put(path, *given):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(lines.to_bytes(x) for x in given))


def ids(log, kind="run"):
    return {lines.line_id(x) for x in log.read([kind])}


def codes(log):
    return [w["code"] for w in log.diagnostics()]


def in_processes(target, *each):
    """Run a function in one new process for each list of arguments, all at once. Gives what they ended with."""
    every = [SPAWN.Process(target=target, args=args) for args in each]
    for one in every:
        one.start()
    for one in every:
        one.join(60)
    return [one.exitcode for one in every]


def test_it_is_a_log(tmp_path):
    assert isinstance(FolderLog([tmp_path]), Log)


# Several at once.


def add_many(folder, name, count, start):
    log = FolderLog([folder])
    start.wait()
    for i in range(count):
        assert log.append([a_row(f"{name}-{i}"), a_score(f"s-{name}-{i}", f"{name}-{i}")]).ok


def test_two_processes_append_to_one_file_at_once(tmp_path):
    folder, start = tmp_path / "log", SPAWN.Barrier(2)
    assert in_processes(add_many, (folder, "a", 40, start), (folder, "b", 40, start)) == [0, 0]
    log = FolderLog([folder])
    assert [p.name for p in folder.glob("*.jsonl")] == [f"{log.writer}.jsonl"]
    assert ids(log) == {f"{name}-{i}" for name in "ab" for i in range(40)}
    assert len(ids(log, "score")) == 80 and not log.diagnostics()
    assert (folder / f"{log.writer}.jsonl").read_bytes().count(b"\n") == 160


def write_once(folder, name, stamps, start, told):
    for n, stamp in enumerate(stamps):
        log = FolderLog([folder / str(n)])
        start.wait()
        report = log.append([a_row(f"r-{name}")], expect=stamp)
        told.put((n, report.moved, report.count("written")))


def test_of_two_processes_that_expect_one_stamp_one_writes(tmp_path):
    stamps, rounds = [], 15
    for n in range(rounds):
        log = FolderLog([tmp_path / str(n)])
        log.append([a_row()])
        stamps.append(log.stamp())
    start, told = SPAWN.Barrier(2), SPAWN.Queue()
    assert in_processes(write_once, *((tmp_path, name, stamps, start, told) for name in "ab")) == [0, 0]
    said = [told.get(timeout=10) for _ in range(2 * rounds)]
    for n in range(rounds):
        assert sorted((moved, written) for m, moved, written in said if m == n) == [(False, 1), (True, 0)]
        assert len(ids(FolderLog([tmp_path / str(n)]))) == 2


def test_reading_waits_for_an_append_that_is_on_its_way(tmp_path):
    log, seen = FolderLog([tmp_path]), []
    log.append([a_row()])
    reader = threading.Thread(target=lambda: seen.append(len(FolderLog([tmp_path]).read())))
    with log._writing():
        reader.start()
        reader.join(0.2)
        assert not seen
    reader.join(10)
    assert seen == [1]


# What goes wrong while writing.


def die_half_way(folder, share):
    real = os.write

    def half(fd, data):
        real(fd, data[:int(len(data) * share)])
        os.kill(os.getpid(), signal.SIGKILL)

    module.os.write = half
    FolderLog([folder]).append([a_row("r-2"), a_row("r-3"), a_row("r-4")])


@pytest.mark.parametrize("share", [0.1, 0.5, 0.9])
def test_a_write_that_is_killed_half_way(tmp_path, share):
    log = FolderLog([tmp_path])
    log.append([a_row()])
    assert in_processes(die_half_way, (tmp_path, share)) == [-signal.SIGKILL]
    whole = ids(log)
    assert "r-1" in whole and "r-4" not in whole and codes(log) == ["torn_line"]
    new = FolderLog([tmp_path])
    report = new.append([a_row("r-2"), a_row("r-3"), a_row("r-4"), a_row("r-5")])  # sent again, and one more
    assert report.ok and report.count("unchanged") == len(whole) - 1
    assert ids(new) == {"r-1", "r-2", "r-3", "r-4", "r-5"} and codes(new) == ["line_refused"]


def test_a_write_that_is_killed_half_way_and_then_repaired(tmp_path):
    log = FolderLog([tmp_path])
    log.append([a_row()])
    before = (tmp_path / f"{log.writer}.jsonl").read_bytes()
    assert in_processes(die_half_way, (tmp_path, 0.1)) == [-signal.SIGKILL]
    assert log.repair() == [f"{log.writer}.jsonl"] and log.cuts[f"{log.writer}.jsonl"].startswith(b"{")
    assert (tmp_path / f"{log.writer}.jsonl").read_bytes() == before and not log.diagnostics()


def stops_short(monkeypatch):
    real = os.write
    monkeypatch.setattr(module.os, "write", lambda fd, data: real(fd, data[:len(data) // 2]))


def no_sync(monkeypatch):
    def fails(fd):
        raise OSError(errno.ENOSPC, "no space")

    monkeypatch.setattr(module.os, "fsync", fails)


@pytest.mark.parametrize("breaks", [stops_short, no_sync])
@pytest.mark.parametrize("torn", [b"", b'{"schema": "loopm'])
def test_a_write_that_fails_is_cut_back(tmp_path, monkeypatch, breaks, torn):
    log = FolderLog([tmp_path])
    log.append([a_row()])
    path = tmp_path / f"{log.writer}.jsonl"
    path.write_bytes(path.read_bytes() + torn)
    before = path.read_bytes()
    with monkeypatch.context() as patch:
        breaks(patch)
        with pytest.raises(OSError):
            log.append([a_row("r-2"), a_row("r-3")])
    assert path.read_bytes() == before
    assert log.append([a_row("r-2")]).ok and ids(log) == {"r-1", "r-2"}  # the lock is free again


def test_another_program_may_hold_the_lock_of_a_file_as_today(tmp_path):
    """`harness_runs.append` locks the file it writes. A cut waits for it."""
    from loopmath.harness_runs import rows

    log, done = FolderLog([tmp_path]), []
    path = tmp_path / "theirs.jsonl"
    put(path, a_row())
    with rows.locked(path) as held:
        path.write_bytes(path.read_bytes() + b'{"half')
        cut = threading.Thread(target=lambda: done.append(log.repair()))
        cut.start()
        cut.join(0.2)
        assert not done
        path.write_bytes(path.read_bytes()[:-len(b'{"half')])  # as `_write` cuts its own line back
        held.append(a_row("r-2"))
    cut.join(10)
    assert done == [[]] and ids(log) == {"r-1", "r-2"}


# The same lines, wherever they are.


def test_the_same_lines_in_one_file_or_split_over_files_and_folders_in_any_order(tmp_path):
    built = builders.build_log(testing.a_truth(late=0.2, failed=0.1), builders.Plan(blocks=2), 1)
    every = built.lines + built.late
    put(tmp_path / "one" / "one.jsonl", *every)
    one = FolderLog([tmp_path / "one"])
    for data in built.files.values():
        one.attach(data)
    whole = one.read()
    assert len(whole) == len(every) and not one.diagnostics()
    shuffled = list(every)
    random.Random(4).shuffle(shuffled)
    parts = [shuffled[i::3] for i in range(3)]
    for n, order in enumerate(itertools.permutations(range(3))):
        places = [tmp_path / f"{n}a" / "1.jsonl", tmp_path / f"{n}a" / "2.jsonl", tmp_path / f"{n}b" / "1.jsonl"]
        for place, i in zip(places, order):
            put(place, *parts[i], *parts[i][:2])  # some lines are there twice
        folders = [tmp_path / f"{n}a", tmp_path / f"{n}b"]
        for data in built.files.values():
            FolderLog([folders[n % 2]]).attach(data)
        for given in (folders, folders[::-1]):
            split = FolderLog(given)
            assert split.read() == whole and not split.diagnostics() and split.snapshot().duplicates == 6


def test_one_id_with_two_contents_has_one_winner_in_any_order(tmp_path):
    early = a_row(ended_at="2026-11-02T10:00:00+02:00", arm="early")
    late = a_row(ended_at="2026-11-02T09:00:00+00:00", arm="late")
    none = a_row(ended_at=None, arm="none")
    for pair, winner in (((early, late), early), ((early, none), None), ((late, none), None)):
        found = []
        for n, (one, two) in enumerate(itertools.permutations(pair)):
            at = tmp_path / f"{pair[0]['arm']}{pair[1]['arm']}{n}"
            put(at / "a" / "1.jsonl", one)
            put(at / "b" / "1.jsonl", two)
            for folders in ([at / "a", at / "b"], [at / "b", at / "a"]):
                log = FolderLog(folders)
                found.append(log.read())
                assert codes(log) == ["duplicate_id"]
        assert all(f == found[0] for f in found) and (winner is None or found[0] == [winner])


def test_two_files_of_one_name_are_told_apart(tmp_path):
    for name in "ab":
        put(tmp_path / name / "runner.jsonl", a_row(f"r-{name}"))
        with open(tmp_path / name / "runner.jsonl", "ab") as file:
            file.write(b"{broken\n{torn")
    log = FolderLog([tmp_path / "a", tmp_path / "b"])
    assert ids(log) == {"r-a", "r-b"} and codes(log) == ["line_refused"] * 2 + ["torn_line"] * 2
    for name in "ab":
        assert sum(os.path.realpath(tmp_path / name / "runner.jsonl") in w["text"] for w in log.diagnostics()) == 2
    assert FolderLog([tmp_path / "b", tmp_path / "a"]).stamp() == log.stamp()


def test_a_folder_named_twice_is_one_folder(tmp_path):
    put(tmp_path / "a" / "1.jsonl", a_row())
    (tmp_path / "link").symlink_to(tmp_path / "a")
    log = FolderLog([tmp_path / "a", tmp_path / "link", str(tmp_path / "a")])
    assert log.folders == [tmp_path / "a"] and log.snapshot().duplicates == 0
    both = FolderLog([tmp_path / "a", tmp_path / "b", tmp_path / "a"])
    assert both.folders == [tmp_path / "a", tmp_path / "b"]


def test_only_files_of_lines_are_read(tmp_path):
    put(tmp_path / "1.jsonl", a_row())
    put(tmp_path / "._1.jsonl", a_row("r-2"))
    put(tmp_path / "notes.txt", a_row("r-3"))
    put(tmp_path / "deeper" / "1.jsonl", a_row("r-4"))
    (tmp_path / "folder.jsonl").mkdir()
    (tmp_path / "gone.jsonl").symlink_to(tmp_path / "nowhere")
    log = FolderLog([tmp_path])
    assert ids(log) == {"r-1"} and not log.diagnostics()


@pytest.mark.skipif(os.geteuid() == 0, reason="root may read everything")
def test_what_cannot_be_read_is_said_and_the_rest_is_read(tmp_path):
    for name in ("1", "2"):
        put(tmp_path / "a" / f"{name}.jsonl", a_row(f"r-{name}"))
    log = FolderLog([tmp_path / "a", tmp_path / "missing"])
    assert ids(log) == {"r-1", "r-2"} and codes(log) == ["log_unreadable"]
    assert str(tmp_path / "missing") in log.diagnostics()[0]["text"]
    before = log.stamp()
    (tmp_path / "a" / "2.jsonl").chmod(0)
    assert ids(log) == {"r-1"} and codes(log) == ["log_unreadable"] * 2 and log.stamp() != before
    (tmp_path / "a" / "2.jsonl").chmod(0o644)
    assert ids(log) == {"r-1", "r-2"} and log.stamp() == before
    assert not FolderLog([tmp_path / "not yet"]).diagnostics()  # nothing was written there, which is no problem


# The lines an append takes.


def test_a_line_that_names_a_missing_file(tmp_path):
    line, data = builders.define_line(an_input())
    log = FolderLog([tmp_path / "a"])
    item = log.append([line]).items[0]
    assert item.status == "refused" and sha256(data) in item.reason
    put(tmp_path / "a" / "theirs.jsonl", line)
    assert not log.read() and codes(log) == ["waiting_document"]
    log.attach(data)
    assert log.read() == [line] and not log.diagnostics()


@pytest.mark.parametrize("chosen", [{"by": "luck"}, {"p": 0.5}, "plan", {"by": "plan", "p": 2}])
def test_a_row_of_an_experiment_with_a_bad_chosen_is_refused(tmp_path, chosen):
    log = FolderLog([tmp_path])
    report = log.append([a_row(experiment="exp-1", arm="new", pair="t1#1", chosen=chosen), a_row("r-2")])
    assert [i.status for i in report.items] == ["refused", "written"] and "chosen" in report.items[0].reason
    assert ids(log) == {"r-2"}


def test_ten_thousand_lines_are_read_in_under_a_second(tmp_path, record_property, capsys):
    built = builders.build_log(testing.a_truth(), builders.Plan(blocks=850, budget={"runs": 100000}), 1)
    every = built.lines[:10000]
    assert len(every) == 10000
    for n in range(4):
        put(tmp_path / f"{n}.jsonl", *every[n::4])
    log = FolderLog([tmp_path])
    for data in built.files.values():
        log.attach(data)
    took = []
    for _ in range(3):
        since = time.perf_counter()
        found = log.read()
        took.append(time.perf_counter() - since)
    record_property("seconds", min(took))
    with capsys.disabled():
        print(f"\n10,000 lines read in {min(took):.3f} s")
    assert len(found) == 10000 and min(took) < 1.0


# The stamp.


def test_a_stamp_is_worked_out_once(tmp_path, monkeypatch):
    log, reads = FolderLog([tmp_path / "a", tmp_path / "b"]), []
    (tmp_path / "b").mkdir()
    log.append([a_row()])
    real = lines.read
    monkeypatch.setattr(lines, "read", lambda *given: reads.append(1) or real(*given))
    first = log.stamp()
    assert len(reads) == 1 and [log.stamp() for _ in range(3)] == [first] * 3 and len(reads) == 1
    assert log.stamp() == FolderLog([tmp_path / "a", tmp_path / "b"]).stamp() == log.snapshot().stamp


def test_a_stamp_moves_with_everything_a_snapshot_rests_on(tmp_path):
    line, data = builders.define_line(an_input())
    log, seen = FolderLog([tmp_path / "a", tmp_path / "b"]), []
    doc = tmp_path / "a" / "docs" / f"{sha256(data)}.json"

    def moved():
        seen.append(log.stamp())
        assert seen[-1] == FolderLog(log.folders).stamp()
        return seen[-1] not in seen[:-1]

    assert moved()
    put(tmp_path / "a" / "1.jsonl", line)
    assert moved()
    put(tmp_path / "b" / "2.jsonl", a_row())
    assert moved()
    log.attach(data)
    assert moved()
    doc.write_bytes(data.replace(b"exp-1", b"exp-2"))  # as long as before, and no longer what its name says
    assert not moved() and log.stamp() == seen[-3] and not log.read(["experiment"])  # it is not there any more
    log.attach(data)
    assert log.stamp() == seen[-2] and log.read(["experiment"]) == [line]
    held = (tmp_path / "b" / "2.jsonl").stat()
    put(tmp_path / "b" / "2.jsonl", a_row("r-9"))  # as long as before, at the same time
    os.utime(tmp_path / "b" / "2.jsonl", ns=(held.st_atime_ns, held.st_mtime_ns))
    assert moved() and ids(log) == {"r-9"}


def test_reading_makes_nothing(tmp_path):
    log = FolderLog([tmp_path / "a", tmp_path / "b"])
    log.read(), log.stamp(), log.diagnostics(), log.repair(), log.attached("0" * 64)
    assert not list(tmp_path.iterdir())


# Attached files.


def test_attached_files_are_named_by_what_they_are(tmp_path):
    log = FolderLog([tmp_path])
    given = {b'{"a": 1}': ".json", b" [1, 2]\n": ".json", b"\x00\xff": ".bin", b"no json": ".bin", b"": ".bin",
             b"NaN": ".bin", b"[" * 300000: ".bin"}
    for data, kind in given.items():
        sha = log.attach(data)
        assert (tmp_path / "docs" / f"{sha}{kind}").read_bytes() == data == log.attached(sha)
    assert len(list((tmp_path / "docs").iterdir())) == len(given)  # and no file was left half written


def test_an_attached_file_whose_content_is_not_its_name_is_not_there(tmp_path):
    log, data = FolderLog([tmp_path / "a", tmp_path / "b"]), b'{"a": 1}'
    sha = log.attach(data)
    (tmp_path / "a" / "docs" / f"{sha}.json").write_bytes(b'{"a": 2}')
    assert log.attached(sha) is None
    FolderLog([tmp_path / "b"]).attach(data)
    assert log.attached(sha) == data
    log.attach(data)
    assert (tmp_path / "a" / "docs" / f"{sha}.json").read_bytes() == data


@pytest.mark.parametrize("name", ["", "x", "../1", "a" * 63, "A" * 64, None, 5])
def test_only_a_digest_names_an_attached_file(tmp_path, name):
    put(tmp_path / "1.json", a_row())
    assert FolderLog([tmp_path / "log"]).attached(name) is None


def test_an_attached_file_may_be_read_by_whoever_may_read_the_lines(tmp_path):
    log = FolderLog([tmp_path])
    sha = log.attach(b"1")
    log.append([a_row()])
    modes = {p.stat().st_mode & 0o777 for p in (tmp_path / "docs" / f"{sha}.json", tmp_path / f"{log.writer}.jsonl")}
    assert len(modes) == 1 and modes.pop() & 0o400


@pytest.mark.parametrize("mode", [0o755, 0o775, 0o700])
def test_whoever_may_write_in_the_folder_may_hold_its_lock(tmp_path, mode):
    (tmp_path / "log").mkdir()
    (tmp_path / "log").chmod(mode)
    FolderLog([tmp_path / "log"]).append([a_row()])
    assert (tmp_path / "log" / module.LOCK).stat().st_mode & 0o777 == mode & 0o666


# The names of files, and repair.


def test_the_writer(tmp_path):
    assert FolderLog([tmp_path / "log"]).writer == module.file_name(os.uname().nodename)
    (tmp_path / "config.toml").write_text('[log]\nwriter = "ana / laptop"\n')
    log = FolderLog([tmp_path / "log"])
    log.append([a_row()])
    assert log.writer == "ana-laptop" and (tmp_path / "log" / "ana-laptop.jsonl").is_file()
    assert FolderLog([tmp_path / "log"], writer="ci").writer == "ci"
    for text in ("not toml [", "log = 3", "[log]\nwriter = 3\n", "[other]\n"):
        (tmp_path / "config.toml").write_text(text)
        assert FolderLog([tmp_path / "log"]).writer == module.file_name(os.uname().nodename)
    assert [module.file_name(x) for x in ("a.b_c-1", "../x", ".hidden", "é", "x" * 200)] == \
        ["a.b_c-1", "x", "hidden", "writer", "x" * 100]


def test_repair_cuts_every_file_of_its_own_folder_and_no_other(tmp_path):
    torn = b'{"schema": "torn'
    for place in ("a/1.jsonl", "a/2.jsonl", "b/3.jsonl"):
        put(tmp_path / place, a_row(f"r-{place[2]}"))
        (tmp_path / place).write_bytes((tmp_path / place).read_bytes() + torn)
    put(tmp_path / "a" / "whole.jsonl", a_row("r-4"))
    (tmp_path / "a" / "no newline.jsonl").write_bytes(lines.to_bytes(a_row("r-5")).rstrip(b"\n"))
    log = FolderLog([tmp_path / "a", tmp_path / "b"])
    assert log.repair() == ["1.jsonl", "2.jsonl"] and log.cuts == {"1.jsonl": torn, "2.jsonl": torn}
    assert codes(log) == ["torn_line"] and "3.jsonl" in log.diagnostics()[0]["text"]
    assert ids(log) == {f"r-{n}" for n in range(1, 6)}
    assert log.repair() == [] and log.cuts == {}


@pytest.mark.skipif(os.geteuid() == 0, reason="root may write everything")
def test_repair_goes_on_past_a_file_it_may_not_write(tmp_path):
    for name in ("1", "2", "3"):
        (tmp_path / f"{name}.jsonl").write_bytes(lines.to_bytes(a_row(f"r-{name}")) + b"{torn" * (name != "3"))
    (tmp_path / "1.jsonl").chmod(0o444)
    (tmp_path / "3.jsonl").chmod(0o444)
    log = FolderLog([tmp_path])
    assert log.repair() == ["2.jsonl"] and codes(log) == ["torn_line"]


def test_with_no_folder_it_is_a_log_of_its_own():
    log, other = FolderLog(()), FolderLog(())
    assert log.append([a_row()]).ok and not other.read()
    place = log.folder
    assert place.is_dir()
    del log
    gc.collect()
    assert not place.exists()


def test_the_log_is_the_files_and_nothing_else(tmp_path):
    """Every line as it was given, one a line, in canonical or any other JSON: nothing is kept elsewhere."""
    log = FolderLog([tmp_path])
    given = [a_row(note="é x"), a_score()]
    log.append(given)
    text = (tmp_path / f"{log.writer}.jsonl").read_text("utf-8")
    assert [canonical(json.loads(x)) for x in text.split("\n") if x] == [canonical(x) for x in given]
