"""The log in folders: its files, its lock, what a kill leaves behind, and what it is like to read."""

import contextlib
import errno
import gc
import itertools
import json
import multiprocessing
import os
import random
import signal
import stat
import threading
import time

import pytest

from loopmath.app import build
from loopmath.contracts import builders, lines, prices, testing
from loopmath.contracts.canon import canonical, sha256
from loopmath.contracts.interfaces import Log
from loopmath.contracts.testing import a_row, a_score, an_input
from loopmath.log import FolderLog, folder as module

SPAWN = multiprocessing.get_context("spawn")
PAID = a_row("paid", cost={"usd": 7.0}, ended_at="2026-01-01T00:00:00Z")
EARLIER = a_row("paid", cost={"usd": 2.0}, ended_at="2020-01-01T00:00:00Z")  # of two with one id the earlier holds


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


def syncs(monkeypatch, fails=None, code=errno.EIO):
    """Note what is synced, as (device, inode). `fails` says of which files it fails."""
    real, seen = os.fsync, set()

    def one(fd):
        held = os.fstat(fd)
        if fails is not None and fails(held):
            raise OSError(code, os.strerror(code))
        real(fd)
        seen.add((held.st_dev, held.st_ino))

    monkeypatch.setattr(module.os, "fsync", one)
    return seen


def is_folder(held):
    return stat.S_ISDIR(held.st_mode)


def at(*paths):
    return {(p.stat().st_dev, p.stat().st_ino) for p in paths}


def test_a_name_that_may_not_last_is_not_acknowledged(tmp_path, monkeypatch):
    """A crash can lose a name whose folder was not synced. Sent again, it is synced before it is acknowledged."""
    folder = tmp_path / "new" / "log"
    log = FolderLog([folder])
    with monkeypatch.context() as broken:
        syncs(broken, is_folder)
        for _ in range(2):
            with pytest.raises(OSError):
                log.append([a_row()])
            with pytest.raises(OSError):
                log.attach(b"1")
    assert not ids(FolderLog([folder]))
    seen = syncs(monkeypatch)
    assert log.append([a_row()]).count("written") == 1
    assert at(folder / f"{log.writer}.jsonl", folder, folder.parent, tmp_path) <= seen
    seen.clear()
    log.attach(b"1")
    assert at(folder / "docs", folder, folder.parent, tmp_path) <= seen


def test_a_line_that_may_not_last_is_synced_before_it_is_acknowledged(tmp_path, monkeypatch):
    """The sync and the cut both failed, or the process was killed between the two: the line is there all the same."""
    log = FolderLog([tmp_path])
    log.append([a_row()])
    with monkeypatch.context() as broken:
        syncs(broken, lambda held: not is_folder(held))
        broken.setattr(module.os, "ftruncate", lambda fd, size: os.fsync(fd))
        for _ in range(2):
            with pytest.raises(OSError):
                FolderLog([tmp_path]).append([a_row("r-2")])
    seen = syncs(monkeypatch)
    assert FolderLog([tmp_path]).append([a_row("r-2")]).count("unchanged") == 1
    assert at(tmp_path / f"{log.writer}.jsonl") <= seen


def test_a_line_in_the_file_of_another_writer_is_synced_before_it_is_acknowledged(tmp_path, monkeypatch):
    """Sent again by another writer of the folder. A file that does not hold the line, and one of a folder that is only
    read, are left alone."""
    here, there = tmp_path / "a", tmp_path / "b"
    one, two = (FolderLog([here, there], writer=name) for name in ("one", "two"))
    put(here / "third.jsonl", a_row("r-3"), a_row("r-1", cost={"usd": 9.0}, ended_at="2027-01-01T00:00:00Z"))
    put(there / "theirs.jsonl", a_row(), a_row("r-4"))
    one.append([a_row("r-0")])
    read_bytes = module.Path.read_bytes

    def of(*paths):
        held = at(*paths)
        return lambda found: (found.st_dev, found.st_ino) in held

    def read_and_gone(path):  # by the time it is synced
        data = read_bytes(path)
        if path.name == "one.jsonl":
            path.rename(tmp_path / "gone")
        return data

    with monkeypatch.context() as broken:
        put(here / "one.jsonl", a_row("r-0"), a_row())  # what an append leaves whose sync and whose cut both failed
        syncs(broken, of(here / "one.jsonl"))
        for given in ([a_row()], [a_row("r-2"), a_row()]):
            with pytest.raises(OSError, match="one.jsonl"):
                two.append(given)
        assert not (here / "two.jsonl").exists()
        assert two.append([a_row("r-3"), a_row("r-4")]).count("unchanged") == 2  # these are in other files
        broken.setattr(module.Path, "read_bytes", read_and_gone)
        with pytest.raises(FileNotFoundError, match="one.jsonl"):
            two.append([a_row()])
        (tmp_path / "gone").rename(here / "one.jsonl")
    seen = syncs(monkeypatch, of(here / "third.jsonl", there / "theirs.jsonl"))
    assert [i.status for i in two.append([a_row("r-2"), a_row()]).items] == ["written", "unchanged"]
    assert at(here / "one.jsonl", here / "two.jsonl", here) <= seen
    seen.clear()
    assert two.append([a_row("r-4")]).count("unchanged") == 1 and not at(here / "one.jsonl", here / "two.jsonl") & seen


def test_a_line_that_names_a_file_is_synced_before_it_is_acknowledged_too(tmp_path, monkeypatch):
    line, data = builders.define_line(an_input())
    one, two = (FolderLog([tmp_path], writer=name) for name in ("one", "two"))
    one.attach(data)
    one.append([line])
    seen = syncs(monkeypatch)
    assert two.append([line]).count("unchanged") == 1 and at(tmp_path / "one.jsonl", tmp_path) <= seen


@pytest.mark.parametrize("code", [errno.EINVAL, errno.EBADF, errno.ENOTSUP])
def test_a_disk_that_cannot_sync_a_folder_is_taken_as_it_is(tmp_path, monkeypatch, code):
    syncs(monkeypatch, is_folder, code)
    log = FolderLog([tmp_path])
    assert log.append([a_row()]).ok and log.attached(log.attach(b"1")) == b"1"


@pytest.mark.parametrize("code", [errno.EACCES, errno.EPERM, errno.EIO, errno.EROFS, errno.ENOSPC, errno.ENOENT])
def test_a_sync_that_fails_is_told(tmp_path, monkeypatch, code):
    FolderLog([tmp_path]).attach(b"1")
    syncs(monkeypatch, is_folder, code)
    for what in (lambda log: log.append([a_row()]), lambda log: log.attach(b"1"), lambda log: log.attach(b"2")):
        with pytest.raises(OSError) as said:
            what(FolderLog([tmp_path]))
        assert said.value.errno == code
    assert not ids(FolderLog([tmp_path]))


@pytest.mark.skipif(os.geteuid() == 0, reason="root may read everything")
def test_an_attached_file_whose_folder_may_not_be_opened_is_not_acknowledged(tmp_path, monkeypatch):
    """The file can be written there, and its name cannot be synced."""
    log, docs = FolderLog([tmp_path]), tmp_path / "docs"
    docs.mkdir()
    docs.chmod(0o300)
    try:
        for _ in range(2):
            with pytest.raises(PermissionError, match="docs"):
                log.attach(b"1")
    finally:
        docs.chmod(0o755)
    seen = syncs(monkeypatch)
    assert log.attached(log.attach(b"1")) == b"1" and at(docs, tmp_path) <= seen


@pytest.mark.skipif(os.geteuid() == 0, reason="root may read everything")
def test_a_folder_above_that_only_others_write_in_need_not_be_opened(tmp_path):
    """Homes on shared machines are in one. The log made no name in it."""
    above = tmp_path / "home"
    log = FolderLog([above / "me" / "log"])
    (above / "me").mkdir(parents=True)
    above.chmod(0o111)
    try:
        assert log.append([a_row()]).ok and log.attached(log.attach(b"1")) == b"1"
        above.chmod(0o300)  # in this one it may have made one
        with pytest.raises(PermissionError, match="home"):
            log.attach(b"2")
        with pytest.raises(PermissionError, match="home"):
            FolderLog([above / "new"]).append([a_row()])
    finally:
        above.chmod(0o755)


def test_another_program_may_hold_the_lock_of_a_file_as_today(tmp_path):
    """`harness_runs.append` locks the file it writes. A cut waits for it."""
    from loopmath.harness_runs import rows

    log, done = FolderLog([tmp_path]), []
    path = tmp_path / f"{log.writer}.jsonl"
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
    for n in (1, 2):  # by what the files hold
        assert sum(f"{n}/runner.jsonl" in w["text"] for w in log.diagnostics()) == 2
    assert not any(os.path.realpath(tmp_path) in w["text"] for w in log.diagnostics())
    assert FolderLog([tmp_path / "b", tmp_path / "a"]).stamp() == log.stamp()


def test_two_files_of_one_name_are_named_with_no_path_in_what_an_answer_holds(tmp_path, monkeypatch):
    """Found at integration: their full paths went into `as_of.files` and into the stamp, and a full path holds the
    user's home folder. The same files in another place gave another stamp, also when the folders sort the other way
    there (the review)."""
    monkeypatch.setenv("HOME", str(tmp_path))
    roots = [tmp_path / "one" / "log", tmp_path / "two" / "deeper" / "log"]
    moved = [tmp_path / "elsewhere" / "b", tmp_path / "elsewhere" / "a"]  # the copy of the first sorts last
    for n, root in enumerate(roots):
        for folder in (root, moved[n]):
            put(folder / "runner.jsonl", a_row(f"r-{n}"))
    app = build({"log": FolderLog}, home=tmp_path / "root", logs=roots)
    as_of = app.store.refresh(app.log, prices.load())
    assert [f["name"] for f in as_of["files"]] == ["1/runner.jsonl", "2/runner.jsonl"]
    text = json.dumps([as_of, app.log.snapshot().files])
    assert str(tmp_path) not in text and os.path.realpath(tmp_path) not in text and os.path.expanduser("~") not in text
    assert as_of["log"] == app.log.stamp() == FolderLog(roots).stamp() == FolderLog(roots[::-1]).stamp()
    assert FolderLog(moved).stamp() == FolderLog(moved[::-1]).stamp() == as_of["log"]  # so no path is in the stamp
    mixed = [roots[0], moved[1]]  # as in the review: the same two files, one of them read from its copy
    assert FolderLog(mixed).stamp() == FolderLog(mixed[::-1]).stamp() == as_of["log"]


def test_a_file_that_shares_its_name_keeps_it_as_it_grows(tmp_path):
    put(tmp_path / "a" / "runner.jsonl", a_row("r-a"), a_row("r-a2"))
    put(tmp_path / "b" / "runner.jsonl", a_row("r-b"))
    log = FolderLog([tmp_path / "a", tmp_path / "b"])

    def counts():
        return {f["name"]: f["lines"] for f in log.snapshot().files}

    before = counts()
    assert sorted(before) == ["1/runner.jsonl", "2/runner.jsonl"] and sorted(before.values()) == [1, 2]
    growing, still = (name for lines_now in (1, 2) for name, n in before.items() if n == lines_now)
    for n in range(2, 9):
        with open(tmp_path / "b" / "runner.jsonl", "ab") as file:
            file.write(lines.to_bytes(a_row(f"r-b{n}")))
        assert counts() == {growing: n, still: 2}


def test_a_folder_named_twice_is_one_folder(tmp_path):
    put(tmp_path / "a" / "1.jsonl", a_row())
    (tmp_path / "link").symlink_to(tmp_path / "a")
    log = FolderLog([tmp_path / "a", tmp_path / "link", str(tmp_path / "a")])
    assert log.folders == [tmp_path / "a"] and log.snapshot().duplicates == 0
    both = FolderLog([tmp_path / "a", tmp_path / "b", tmp_path / "a"])
    assert both.folders == [tmp_path / "a", tmp_path / "b"]


def test_only_files_of_lines_are_read(tmp_path):
    put(tmp_path / "1.jsonl", a_row())
    put(tmp_path / "notes.txt", a_row("r-3"))
    put(tmp_path / "deeper" / "1.jsonl", a_row("r-4"))
    (tmp_path / "folder.jsonl").mkdir()
    log = FolderLog([tmp_path])
    assert ids(log) == {"r-1"} and not log.diagnostics()


def test_a_file_whose_name_begins_with_a_dot_is_one_of_the_log(tmp_path):
    put(tmp_path / "a" / ".runner.jsonl", PAID)
    put(tmp_path / "b" / ".jsonl", a_row("r-2"))
    log = FolderLog([tmp_path / "a", tmp_path / "b"])
    assert log.append([EARLIER]).count("refused") == 1
    assert [x for x in log.read() if x["id"] == "paid"] == [PAID] and ids(log) == {"paid", "r-2"}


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


def hide_file(place):
    (place / "theirs.jsonl").chmod(0)
    return place / "theirs.jsonl", lambda: (place / "theirs.jsonl").chmod(0o644)


def hide_folder(place):
    place.chmod(0)
    return place, lambda: place.chmod(0o755)


def hide_files(place):  # their names can be read, and nothing else
    place.chmod(0o444)
    return place / "theirs.jsonl", lambda: place.chmod(0o755)


def take_away(place):
    place.rename(place.with_name("away"))
    return place, lambda: place.with_name("away").rename(place)


def take_the_file_away(place):  # what a link in the folder points at
    (place / "theirs.jsonl").rename(place / "away")
    (place / "theirs.jsonl").symlink_to(place / "away.jsonl")
    return place / "theirs.jsonl", lambda: (place / "away").rename(place / "theirs.jsonl")


@pytest.mark.skipif(os.geteuid() == 0, reason="root may read everything")
@pytest.mark.parametrize("place, hide", [("a", hide_file), ("a", take_the_file_away), ("b", hide_file),
                                         ("b", hide_folder), ("b", hide_files), ("b", take_away),
                                         ("b", take_the_file_away)])
def test_nothing_is_written_while_a_part_of_the_log_cannot_be_read(tmp_path, place, hide):
    """The id that is sent may be in it, with another cost."""
    put(tmp_path / place / "theirs.jsonl", PAID)
    log = FolderLog([tmp_path / "a", tmp_path / "b"], writer="mine")
    (tmp_path / "b").mkdir(exist_ok=True)
    assert log.append([a_row()]).ok
    stamp = log.stamp()
    path, show = hide(tmp_path / place)
    try:
        for given in ([EARLIER], [a_row("r-2")]):
            for expect in (None, log.stamp(), stamp):
                with pytest.raises(OSError) as said:
                    log.append(given, expect)
                assert str(path) in str(said.value)
        assert ids(log) == {"r-1"} and "log_unreadable" in codes(log)  # what can be read is read
    finally:
        show()
    assert log.stamp() == stamp and [x for x in log.read() if x["id"] == "paid"] == [PAID]
    assert [i.status for i in log.append([EARLIER, a_row("r-2")]).items] == ["refused", "written"]


@pytest.mark.parametrize("when", ["listed", "opened"])
@pytest.mark.parametrize("what", ["a/theirs.jsonl", "b/theirs.jsonl", "b"])
def test_nothing_is_written_when_a_part_of_the_log_goes_away_while_it_is_read(tmp_path, monkeypatch, what, when):
    """A folder is moved, or a disk is taken out, after its files were listed, or just before one of them is opened."""
    path = tmp_path / what[0] / "theirs.jsonl"
    put(path, PAID)
    (tmp_path / "b").mkdir(exist_ok=True)
    log, away = FolderLog([tmp_path / "a", tmp_path / "b"], writer="mine"), tmp_path / "away"
    log.append([a_row()])
    before, listdir, read_bytes = log.stamp(), os.listdir, module.Path.read_bytes

    def listed(folder):
        names = listdir(folder)
        if when == "listed" and str(folder) == str(path.parent):
            (tmp_path / what).rename(away)
        return names

    def opened(at_path):
        if when == "opened" and at_path == path:
            (tmp_path / what).rename(away)
        return read_bytes(at_path)

    def gone(call):
        with monkeypatch.context() as patch:
            patch.setattr(module.os, "listdir", listed)
            patch.setattr(module.Path, "read_bytes", opened)
            try:
                return call()
            finally:
                away.rename(tmp_path / what)  # it did go away, and is back

    for given, expect in (([EARLIER], None), ([EARLIER], before), ([a_row("r-2")], None)):
        with pytest.raises(OSError) as said:
            gone(lambda: log.append(given, expect))
        assert str(path) in str(said.value)
    assert (tmp_path / "a" / "mine.jsonl").read_bytes() == lines.to_bytes(a_row())
    found = gone(log.snapshot)  # a read says it
    assert [w["code"] for w in found.problems] == ["log_unreadable"] and [x["id"] for x in found.lines] == ["r-1"]
    assert [i.status for i in log.append([EARLIER, a_row("r-2")]).items] == ["refused", "written"]
    assert [x for x in log.read() if x["id"] == "paid"] == [PAID] and not log.diagnostics()


def test_nothing_is_written_when_the_first_folder_is_away_while_it_is_listed(tmp_path, monkeypatch):
    """Before its first line it need not be there. An append has made it, and its lock."""
    folder, listdir = tmp_path / "a", os.listdir
    put(folder / "theirs.jsonl", PAID)
    log = FolderLog([folder], writer="mine")

    def away(of):
        patch.undo()
        folder.rename(tmp_path / "away")
        try:
            return listdir(of)
        finally:
            (tmp_path / "away").rename(folder)

    with monkeypatch.context() as patch:
        patch.setattr(module.os, "listdir", away)
        with pytest.raises(OSError) as said:
            log.append([EARLIER])
    assert str(folder) in str(said.value) and log.read() == [PAID]


@pytest.mark.skipif(os.geteuid() == 0, reason="root may read everything")
def test_nothing_is_written_while_a_file_that_a_line_names_cannot_be_read(tmp_path):
    line, data = builders.define_line(an_input())
    log = FolderLog([tmp_path / "a", tmp_path / "b"])
    (tmp_path / "b").mkdir()
    path = tmp_path / "a" / "docs" / f"{log.attach(data)}.json"
    log.append([line])
    path.chmod(0)
    with pytest.raises(OSError) as said:
        log.append([a_row()])
    assert str(path) in str(said.value) and codes(log) == ["waiting_document"]
    FolderLog([tmp_path / "b"]).attach(data)  # it can be read elsewhere
    assert log.append([a_row()]).ok and not log.diagnostics()


@pytest.mark.skipif(os.geteuid() == 0, reason="root may read everything")
def test_what_an_append_need_not_read_does_not_stop_it(tmp_path):
    log = FolderLog([tmp_path / "a" / "log", tmp_path / "b"])  # the first is not there yet
    put(tmp_path / "b" / "notes.txt", a_row())
    (tmp_path / "b" / "notes.txt").chmod(0)
    (tmp_path / "b" / "deeper.jsonl").mkdir()
    (tmp_path / "b" / "deeper.jsonl").chmod(0)
    try:
        assert log.append([a_row()]).ok
    finally:
        (tmp_path / "b" / "deeper.jsonl").chmod(0o755)
    (tmp_path / "a" / "log" / "docs" / f"{log.attach(b'1')}.json").chmod(0)  # no line names it
    assert log.append([a_row("r-2")]).ok and ids(log) == {"r-1", "r-2"}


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


@pytest.mark.parametrize("name", ["", "x", "x\0", "../1", "a" * 63, "A" * 64, None, 5])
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
    """The name that is given, else the machine's. The config of the root folder is read by the application, which
    gives the name it finds (`spec/log.md`); the log reads no config itself, also not one beside its folder."""
    machine = module.file_name(os.uname().nodename)
    assert FolderLog([tmp_path / "log"]).writer == machine
    (tmp_path / "config.toml").write_text('[log]\nwriter = "ana / laptop"\n')
    assert FolderLog([tmp_path / "log"]).writer == machine
    log = build({"log": FolderLog}, home=tmp_path).log
    log.append([a_row()])
    assert log.writer.startswith("ana-laptop~") and (tmp_path / "log" / f"{log.writer}.jsonl").is_file()
    assert build({"log": FolderLog}, home=tmp_path, logs=[tmp_path / "far" / "log"]).log.writer == log.writer
    (tmp_path / "config.toml").write_text("[other]\n")
    assert build({"log": FolderLog}, home=tmp_path).log.writer == machine


def test_the_writer_that_is_given_comes_before_the_config_and_the_machine(tmp_path):
    (tmp_path / "config.toml").write_text('[log]\nwriter = "beside"\n')
    log = FolderLog([tmp_path / "log"], writer="given")
    log.append([a_row()])
    assert log.writer == "given" and [p.name for p in (tmp_path / "log").glob("*.jsonl")] == ["given.jsonl"]
    for name in ("given", "beside"):
        (tmp_path / "log" / f"{name}.jsonl").write_bytes(b"{torn")
    assert log.repair() == ["given.jsonl"]
    assert build({"log": FolderLog}, home=tmp_path).log.writer == "beside"


@pytest.mark.parametrize("name", ["a", "a.b_c-1", "Anas-MacBook-Pro.local", "ip-10-0-0-1", "x" * 100])
def test_a_writer_whose_name_is_safe_has_the_file_of_that_name(tmp_path, name):
    log = FolderLog([tmp_path], writer=name)
    log.append([a_row()])
    assert log.writer == name and (tmp_path / f"{name}.jsonl").is_file()


def test_two_writers_have_two_files(tmp_path):
    names = ["rack-1", "rack 1", "rack  1", "rack/1", "rack--1", "-rack-1", "rack-1-", ".rack-1", "rack-1.", "../rack-1",
             "rack\n1", "é", "è", "writer", "-", "..", "x" * 100, "x" * 101, "x" * 200, "x" * 100 + "y", "\udcff",
             *(module.file_name(x) for x in ("rack 1", "é"))]
    files = {name: FolderLog([tmp_path], writer=name).writer for name in names}
    assert len({f.lower() for f in files.values()}) == len(files) == len(names)
    assert files["rack-1"] == "rack-1" and files["writer"] == "writer"
    for i, name in enumerate(("rack 1", "rack-1")):
        assert FolderLog([tmp_path], writer=name).append([a_row(f"r-{i}")]).ok
        (tmp_path / f"{files[name]}.jsonl").write_bytes((tmp_path / f"{files[name]}.jsonl").read_bytes() + b"{torn")
    assert FolderLog([tmp_path], writer="rack 1").repair() == [f"{files['rack 1']}.jsonl"]
    assert (tmp_path / "rack-1.jsonl").read_bytes() == lines.to_bytes(a_row("r-1")) + b"{torn"


def test_two_writers_whose_names_differ_only_in_case(tmp_path):
    """Where the disk takes the two names for one, the second writer is told, and the file of the first is left alone."""
    assert FolderLog([tmp_path], writer="rack").append([a_row()]).ok
    other, path = FolderLog([tmp_path], writer="Rack"), tmp_path / "rack.jsonl"
    if not (tmp_path / "Rack.jsonl").exists():
        assert other.append([a_row("r-2")]).ok and path.read_bytes() == lines.to_bytes(a_row())
        return
    path.write_bytes(lines.to_bytes(a_row()) + b"{torn")
    before = path.read_bytes()
    with pytest.raises(OSError, match="it is rack.jsonl.*Rack.jsonl"):
        other.append([a_row("r-2")])
    assert other.repair() == [] and not other.cuts and path.read_bytes() == before
    assert FolderLog([tmp_path], writer="rack").repair() == ["rack.jsonl"]


def test_repair_cuts_no_file_that_came_after_it_looked(tmp_path, monkeypatch):
    """`Rack` has no file. While it looks, `rack` writes one, which some disks give for `Rack` too."""
    path, is_file, torn = tmp_path / "rack.jsonl", module.Path.is_file, lines.to_bytes(a_row()) + b"{torn"

    def looks(of):
        if not path.exists():
            assert FolderLog([tmp_path], writer="rack").append([a_row()]).ok
            path.write_bytes(torn)
        return is_file(of)

    monkeypatch.setattr(module.Path, "is_file", looks)
    log = FolderLog([tmp_path], writer="Rack")
    assert log.repair() == [] and not log.cuts and path.read_bytes() == torn and codes(log) == ["torn_line"]


def test_repair_looks_for_the_name_of_its_file_right_before_the_cut(tmp_path, monkeypatch):
    """As on a disk that takes two names for one: the file it holds the lock of has the name of another by then."""
    path, locked, listdir, names = tmp_path / "Rack.jsonl", module._locked, os.listdir, {}
    path.write_bytes(lines.to_bytes(a_row()) + b"{torn")

    @contextlib.contextmanager
    def holds(of, *how):
        with locked(of, *how) as fd:
            if of.name == path.name:
                names[path.name] = "rack.jsonl"
            yield fd

    with monkeypatch.context() as patch:
        patch.setattr(module, "_locked", holds)
        patch.setattr(module.os, "listdir", lambda of: [names.get(n, n) for n in listdir(of)])
        log = FolderLog([tmp_path], writer="Rack")
        assert log.repair() == [] and not log.cuts and path.read_bytes().endswith(b"{torn")
    assert log.repair() == ["Rack.jsonl"] and path.read_bytes() == lines.to_bytes(a_row())


def test_repair_cuts_this_machines_file_and_no_other(tmp_path):
    torn = b'{"schema": "torn'
    for place in ("a/mine.jsonl", "a/theirs.jsonl", "b/mine.jsonl"):
        put(tmp_path / place, a_row(f"r-{place}"))
        (tmp_path / place).write_bytes((tmp_path / place).read_bytes() + torn)
    held = {p: p.read_bytes() for p in (tmp_path / "a" / "theirs.jsonl", tmp_path / "b" / "mine.jsonl")}
    log = FolderLog([tmp_path / "a", tmp_path / "b"], writer="mine")
    assert log.repair() == ["mine.jsonl"] and log.cuts == {"mine.jsonl": torn}
    assert {p: p.read_bytes() for p in held} == held and codes(log) == ["torn_line"] * 2
    assert (tmp_path / "a" / "mine.jsonl").read_bytes() == lines.to_bytes(a_row("r-a/mine.jsonl"))
    assert log.repair() == [] and log.cuts == {} and len(ids(log)) == 3


def test_repair_leaves_a_whole_last_line_with_no_newline(tmp_path):
    (tmp_path / "mine.jsonl").write_bytes(lines.to_bytes(a_row()).rstrip(b"\n"))
    log = FolderLog([tmp_path], writer="mine")
    assert log.repair() == [] and ids(log) == {"r-1"}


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
