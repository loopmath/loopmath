"""The store takes out only what it made itself, and nothing through a link."""

import json
import os
import shutil
from pathlib import Path

import pytest

from logstore_helpers import ALL_FAKE, TABLE, filled, files_of, generation, held, log_of
from loopmath import app as application
from loopmath.cmd import main
from loopmath.contracts import answers, builders, fakes
from loopmath.contracts.canon import sha256
from loopmath.contracts.testing import a_row, a_truth
from loopmath.logstore import LogStore, kept, owned
from loopmath.logstore import generation as generations

OWN_FORM = "gen-" + "a" * 32  # a name as the store gives


def small_log():
    return log_of(builders.build_log(a_truth(), builders.Plan(blocks=1), 1))


def answer(n):
    return answers.seal({"schema": "loopmath.next/1", "experiment": "exp-1", "n": n})


def cleaned(home, log, store):
    """Every way to take out a generation: the log moves, and a rebuild."""
    log.append([a_row("another")])
    store.refresh(log, TABLE)
    store.rebuild(log, TABLE)
    assert held(store) == held(filled(None, log, fakes.FakeStore))


def a_backup(home, name):
    """A generation that somebody copied to another name."""
    shutil.copytree(generation(home), home / "store" / name)


def a_folder(home, name):
    folder = home / "store" / name
    (folder / "runs").mkdir(parents=True)
    (folder / "state.json").write_text("{}")
    (folder / "runs" / "r-1.ocp.json").write_text("{}")


def a_file(home, name):
    (home / "store" / name).write_text("{}")


@pytest.mark.parametrize("name", ["gen-archive", "gen-older", OWN_FORM, "gen-" + "a" * 33, "gen-" + "A" * 32])
@pytest.mark.parametrize("make", [a_folder, a_backup, a_file])
def test_a_folder_the_store_did_not_make_stays(make, name, tmp_path):
    log = small_log()
    store = filled(tmp_path, log, LogStore)
    make(tmp_path, name)
    theirs = {path: data for path, data in files_of(tmp_path / "store").items() if path.startswith(name)}
    cleaned(tmp_path, log, store)
    assert theirs and theirs.items() <= files_of(tmp_path / "store").items()
    assert store.left == ([name] if name == OWN_FORM else [])


def test_what_somebody_put_in_a_generation_stays_and_the_store_takes_out_its_own(tmp_path):
    log = small_log()
    store = filled(tmp_path, log, LogStore)
    old = generation(tmp_path)
    theirs = {"notes.txt": b"n", "runs/notes.txt": b"m", "runs/more.ocp.json": b"{}", "deep/er/x.json": b"1"}
    for name, data in theirs.items():
        (old / name).parent.mkdir(parents=True, exist_ok=True)
        (old / name).write_bytes(data)
    cleaned(tmp_path, log, store)
    assert files_of(old) == theirs and generation(tmp_path) != old and store.left == [old.name]


def test_a_link_among_the_files_of_a_generation_is_not_followed_and_stays(tmp_path):
    log, theirs = small_log(), tmp_path / "theirs"
    theirs.mkdir()
    (theirs / "x").write_text("x")
    store = filled(tmp_path, log, LogStore)
    old = generation(tmp_path)
    run = sorted((old / "runs").iterdir())[0]
    run.unlink()
    run.symlink_to(theirs / "x")
    (old / "runs" / "folder").symlink_to(theirs)
    cleaned(tmp_path, log, store)
    assert files_of(theirs) == {"x": b"x"} and run.is_symlink() and (old / "runs" / "folder").is_symlink()
    assert files_of(old).keys() <= {f"runs/{run.name}"}


@pytest.mark.parametrize("named", ["../../current", "runs/../../../current", "/nowhere/x", "current", "runs", "runs/x",
                                   "runs/theirs/x.ocp.json", "runs/..", "runs/", "", 3, None, ["state.json"]])
def test_a_list_names_nothing_outside_its_generation(named, tmp_path):
    log = small_log()
    store = filled(tmp_path, log, LogStore)
    old = generation(tmp_path)
    theirs = [tmp_path / "current", old / "current", old / "runs" / "x", old / "runs" / "theirs" / "x.ocp.json"]
    (old / "runs" / "theirs").mkdir()
    for path in theirs:
        path.write_text("theirs")
    made = json.loads((old / "made.json").read_text())
    made["files"] = {**made["files"], str(named): "0" * 64} if isinstance(named, str) else named
    (old / "made.json").write_text(json.dumps(made))
    was = files_of(old)
    log.append([a_row("another")])
    store.refresh(log, TABLE)
    assert files_of(old) == was  # a list that the store did not write is the list of nothing
    assert [path.read_text() for path in theirs] == ["theirs"] * 4 and store.left == [old.name]
    assert generation(tmp_path) != old and filled(tmp_path, log, LogStore).folds == 0


def unreadable(path):
    path.chmod(0)


def a_pipe(path):
    path.unlink()
    os.mkfifo(path)


OTHER = {
    "other bytes": lambda path: path.write_text("theirs"),
    "more bytes": lambda path: path.write_bytes(path.read_bytes() + b" "),
    "fewer bytes": lambda path: path.write_bytes(path.read_bytes()[:-1]),
    "no bytes": lambda path: path.write_bytes(b""),
    "one that cannot be read": unreadable,
    "a pipe": a_pipe,
}


@pytest.mark.parametrize("door", ["refresh", "rebuild", "both"])
@pytest.mark.parametrize("file", ["state.json", "runs"])
@pytest.mark.parametrize("what", OTHER)
def test_a_file_that_is_not_what_the_list_says_stays(what, file, door, tmp_path):
    log, home = small_log(), tmp_path / "home"
    store = filled(home, log, LogStore)
    old = generation(home)
    path = old / file if file != "runs" else sorted((old / "runs").iterdir())[2]
    OTHER[what](path)
    was = path.lstat()
    if door != "rebuild":
        log.append([a_row("another")])
        store.refresh(log, TABLE)
    if door != "refresh":
        store.rebuild(log, TABLE)
    now = path.lstat()
    assert (now.st_ino, now.st_mode, now.st_size, now.st_mtime_ns) == \
        (was.st_ino, was.st_mode, was.st_size, was.st_mtime_ns)
    assert [p.name for p in old.rglob("*") if not p.is_dir()] == [path.name]  # what is the store's own went
    assert store.left == [old.name] and generation(home) != old
    assert generation(home).name == f"{old.name}-1" or door != "rebuild"
    assert held(store) == held(filled(None, log, fakes.FakeStore))
    assert filled(home, log, LogStore).folds == 0
    path.chmod(0o644)


def test_a_document_that_was_put_back_at_a_listed_path_stays(tmp_path):
    """A list as the store writes it, of a document that is not the one at its path."""
    log = small_log()
    store = filled(tmp_path, log, LogStore)
    folder = tmp_path / "store" / OWN_FORM
    (folder / "runs").mkdir(parents=True)
    (folder / "runs" / "r-1.ocp.json").write_text('{"restored": true}')
    (folder / "made.json").write_bytes(generations.list_of(OWN_FORM, {"runs/r-1.ocp.json": b"another"}))
    cleaned(tmp_path, log, store)
    assert (folder / "runs" / "r-1.ocp.json").read_text() == '{"restored": true}' and store.left == [OWN_FORM]


def linked(home, *names):
    """Put a folder of the store elsewhere, and a link in its place."""
    place, away = (home / "store").joinpath(*names), home.parent / "away"
    place.rename(away)
    place.symlink_to(away)
    return away


def test_a_store_that_is_a_link_is_not_written_to_and_nothing_is_taken_out_through_it(tmp_path, monkeypatch):
    monkeypatch.setattr(kept, "KEEP", 2)
    log, home = small_log(), tmp_path / "home"
    store = filled(home, log, LogStore)
    for n in range(2):
        store.cache(f"key_{n}", answer(n))
    away = linked(home)
    was = files_of(away)
    log.append([a_row("another")])
    again = filled(home, log, LogStore)
    assert held(again) == held(filled(None, log, fakes.FakeStore))
    for n in range(5, 9):
        again.cache(f"key_{n}", answer(n))
    with pytest.raises(OSError, match="link"):
        again.rebuild(log, TABLE)
    assert files_of(away) == was and (home / "store").is_symlink()


@pytest.mark.parametrize("empty", [False, True])  # an empty folder is taken out where there is no link
@pytest.mark.parametrize("inside", [(), ("runs",)])
def test_nothing_is_taken_out_of_a_generation_through_a_link(inside, empty, tmp_path):
    log, home = small_log(), tmp_path / "home"
    store = filled(home, log, LogStore)
    name = generation(home).name
    away = linked(home, name, *inside)
    if empty:
        for path in [*away.glob("*.ocp.json"), *away.glob("runs/*")]:
            path.unlink()
    was, there = files_of(away), sorted(away.rglob("*"))
    cleaned(home, log, store)
    assert files_of(away) == was and sorted(away.rglob("*")) == there and away.is_dir()
    assert (home / "store").joinpath(name, *inside).is_symlink()


def test_a_generation_that_is_a_link_is_made_again_beside_it(tmp_path):
    log, home = small_log(), tmp_path / "home"
    store = filled(home, log, LogStore)
    name = generation(home).name
    (generation(home) / "state.json").write_text("{}")
    away = linked(home, name)
    was = files_of(away)
    again = filled(home, log, LogStore)
    assert again.folds == 1 and held(again) == held(store)
    again.rebuild(log, TABLE)
    assert files_of(away) == was and (home / "store" / name).is_symlink()
    assert generation(home).name == f"{name}-1" and again.left == [name]
    assert filled(home, log, LogStore).folds == 0


@pytest.mark.parametrize("name", ["current", "lock"])
def test_a_file_of_the_store_that_is_a_link_stays(name, tmp_path):
    log, home = small_log(), tmp_path / "home"
    filled(home, log, LogStore)
    path, away = home / "store" / name, tmp_path / "away"
    there = sorted(p.name for p in (home / "store").iterdir())
    path.unlink()
    away.write_text("theirs")
    path.symlink_to(away)
    log.append([a_row("another")])
    store = filled(home, log, LogStore)
    assert held(store) == held(filled(None, log, fakes.FakeStore))
    with pytest.raises(OSError):
        store.rebuild(log, TABLE)
    assert path.is_symlink() and away.read_text() == "theirs"
    assert sorted(p.name for p in (home / "store").iterdir()) == there  # what cannot be used is not written


def test_nothing_is_deleted_below_a_link(tmp_path):
    """The check is made again at each delete, below the folder that the store took for its own."""
    (tmp_path / "away" / "empty").mkdir(parents=True)
    (tmp_path / "away" / "file").write_text("theirs")
    (tmp_path / "link").symlink_to(tmp_path / "away")
    (tmp_path / "to-file").symlink_to(tmp_path / "away" / "file")
    owned.delete_file(tmp_path, "to-file")
    owned.delete_file(tmp_path / "link", "file")
    owned.delete_folder(tmp_path / "link", "empty")
    owned.delete_folder(tmp_path, "link")
    assert (tmp_path / "away" / "empty").is_dir() and (tmp_path / "away" / "file").is_file()
    assert (tmp_path / "link").is_symlink() and (tmp_path / "to-file").is_symlink()
    owned.delete_file(tmp_path / "away", "file")
    owned.delete_folder(tmp_path / "away", "empty")
    assert list((tmp_path / "away").iterdir()) == []


def test_a_folder_that_becomes_a_link_in_the_middle_of_a_delete_is_not_followed(tmp_path, monkeypatch):
    for place in ("store/gen/runs", "theirs/runs"):
        (tmp_path / place).mkdir(parents=True)
        (tmp_path / place / "x").write_text(place)
    look = os.stat

    def swapped(path, *given, **more):
        if path == "x":  # it was found to be a plain file, and now the generation is a link to another folder
            (tmp_path / "store" / "gen").rename(tmp_path / "store" / "moved")
            (tmp_path / "store" / "gen").symlink_to(tmp_path / "theirs")
        return look(path, *given, **more)

    with monkeypatch.context() as patched:
        patched.setattr(os, "stat", swapped)
        owned.delete_file(tmp_path / "store", "gen", "runs", "x")
    assert files_of(tmp_path / "theirs") == {"runs/x": b"theirs/runs"}
    assert files_of(tmp_path / "store" / "moved") == {}


def test_a_file_is_at_its_name_only_when_it_is_whole(tmp_path, monkeypatch):
    (tmp_path / "gen").mkdir()
    owned.write_new(tmp_path, b"whole", "gen", "x")
    assert files_of(tmp_path) == {"gen/x": b"whole"}
    move = os.rename

    def stopped(old, new):
        assert Path(old).read_bytes() == b"more" and Path(old).parent == tmp_path and not Path(new).exists()
        raise KeyboardInterrupt

    with monkeypatch.context() as patched:
        patched.setattr(os, "rename", stopped)
        with pytest.raises(KeyboardInterrupt):
            owned.write_new(tmp_path, b"more", "gen", "y")
    assert os.rename is move and files_of(tmp_path) == {"gen/x": b"whole"}


def test_a_file_is_deleted_only_when_it_holds_what_it_should(tmp_path):
    (tmp_path / "gen").mkdir()
    path = tmp_path / "gen" / "x"
    path.write_bytes(b"mine")
    for wrong in (sha256(b"theirs"), "", "0" * 64, 3):
        owned.delete_file(tmp_path, "gen", "x", holding=wrong)
        assert path.read_bytes() == b"mine"
    owned.delete_file(tmp_path, "gen", "x", holding=sha256(b"mine"))
    assert not path.exists()


def test_a_file_that_becomes_a_link_in_the_middle_of_a_delete_stays(tmp_path, monkeypatch):
    (tmp_path / "gen").mkdir()
    (tmp_path / "theirs").write_bytes(b"same")
    (tmp_path / "gen" / "x").write_bytes(b"same")
    look = os.stat

    def swapped(path, *given, **more):
        found = look(path, *given, **more)
        if path == "x":  # it was found to be a plain file, and now it is a link to another with the same bytes
            os.unlink(tmp_path / "gen" / "x")
            os.symlink(tmp_path / "theirs", tmp_path / "gen" / "x")
        return found

    with monkeypatch.context() as patched:
        patched.setattr(os, "stat", swapped)
        owned.delete_file(tmp_path, "gen", "x", holding=sha256(b"same"))
    assert (tmp_path / "gen" / "x").is_symlink() and (tmp_path / "theirs").read_bytes() == b"same"


def test_every_folder_that_was_opened_is_closed(tmp_path):
    (tmp_path / "a" / "b").mkdir(parents=True)
    (tmp_path / "a" / "link").symlink_to(tmp_path / "a" / "b")
    (tmp_path / "a" / "b" / "x").write_text("x")
    (tmp_path / "a" / "b" / "closed").write_text("x")
    (tmp_path / "a" / "b" / "closed").chmod(0)
    before = sorted(os.listdir("/dev/fd"))
    for name in ("x", "closed", "none"):
        owned.delete_file(tmp_path, "a", "b", name, holding="0" * 64)
    assert sorted(os.listdir("/dev/fd")) == before
    for names in (("a", "b", "x"), ("a", "link", "x"), ("a", "none", "x"), ("a",), ("none", "x")):
        owned.delete_file(tmp_path, *names)
        owned.delete_folder(tmp_path, *names)
    assert sorted(os.listdir("/dev/fd")) == before


def test_answers_that_are_a_link_are_not_written_to_and_not_taken_out(tmp_path, monkeypatch):
    home = tmp_path / "home"
    store = LogStore(home)
    for n in range(6):
        store.cache(f"key_{n}", answer(n))
    away = linked(home, "answers")
    was = files_of(away)
    monkeypatch.setattr(kept, "KEEP", 2)
    store.cache("key_9", answer(9))
    assert files_of(away) == was and len(was) == 12 and store.cached("key_9") is None


@pytest.mark.parametrize("kind", ["id", "key"])
def test_an_answer_that_is_a_link_stays(kind, tmp_path):
    store = LogStore(tmp_path / "home")
    store.cache("key_1", answer(1))
    path, = (tmp_path / "home" / "store" / "answers").glob(f"{kind}-*.json")
    path.unlink()
    (tmp_path / "theirs").write_text("theirs")
    path.symlink_to(tmp_path / "theirs")
    store.cache("key_1", answer(1))
    assert path.is_symlink() and (tmp_path / "theirs").read_text() == "theirs" and store.cached("key_1") is None


def test_only_answers_of_the_store_are_taken_out(tmp_path, monkeypatch):
    monkeypatch.setattr(kept, "KEEP", 2)
    store, folder = LogStore(tmp_path), tmp_path / "store" / "answers"
    store.cache("key_0", answer(0))
    theirs = {"id-notes.json": "n", "key-old.json": "{}", f"id-{'a' * 64}.json": json.dumps(answer(0)),
              f"key-{'b' * 64}.json": '{"key": "key_0"}', f"id-{'c' * 64}.json": "{", f"key-{'d' * 64}.json": "[]",
              f"id-{'e' * 64}.json": json.dumps({"id": 3}), f"id-{'a' * 64}.json.bak": "x"}
    for name, text in theirs.items():
        (folder / name).write_text(text)
        os.utime(folder / name, ns=(0, 0))
    (folder / f"id-{'f' * 64}.json").symlink_to(folder / "id-notes.json")
    (folder / f"key-{'f' * 64}.json").mkdir()
    for n in range(1, 8):
        store.cache(f"key_{n}", answer(n))
        for path in folder.iterdir():
            if path.name not in theirs and not path.is_symlink() and path.is_file():
                os.utime(path, ns=(path.stat().st_mtime_ns - 10**9, path.stat().st_mtime_ns - 10**9))
    assert {name: (folder / name).read_text() for name in theirs} == theirs
    assert (folder / f"id-{'f' * 64}.json").is_symlink() and (folder / f"key-{'f' * 64}.json").is_dir()
    assert store.cached("key_7") == answer(7) and store.cached("key_1") is None and store.cached("key_0") is None
    assert store.answer(answer(1)["id"]) is None
    ours = [p for p in folder.iterdir() if p.name not in theirs and not p.name.endswith("f" * 64 + ".json")]
    assert 2 <= len(ours) <= 4


def test_a_rebuild_says_what_it_left(tmp_path, capsys):
    log = small_log()
    app = application.build({**ALL_FAKE, "log": lambda folders: log, "store": LogStore}, tmp_path)
    assert main(["self", "rebuild", "--json"], app) == 0
    assert json.loads(capsys.readouterr().out)["left"] == []
    a_folder(tmp_path, OWN_FORM)
    a_folder(tmp_path, "gen-archive")
    assert main(["self", "rebuild", "--json"], app) == 0
    assert json.loads(capsys.readouterr().out)["left"] == [OWN_FORM]
    assert main(["self", "rebuild"], app) == 0
    said = capsys.readouterr().out.splitlines()
    assert [line for line in said if line.startswith("left")] == [
        f"left     {OWN_FORM}: it holds what the store did not make"]


def test_what_is_in_the_way_is_not_written_over_and_the_generation_goes_beside_it(tmp_path):
    """Files of another's, under the very names the store would write."""
    log = small_log()
    filled(tmp_path / "fine", log, LogStore)
    name, run = generation(tmp_path / "fine").name, sorted((generation(tmp_path / "fine") / "runs").iterdir())[0].name
    place = tmp_path / "home" / "store" / name / "runs"
    place.mkdir(parents=True)
    (place / run).write_text("theirs")
    (tmp_path / "home" / "store" / f"{name}-1").write_text("theirs")
    store = filled(tmp_path / "home", log, LogStore)
    store.rebuild(log, TABLE)
    assert held(store) == held(filled(None, log, fakes.FakeStore))
    assert (place / run).read_text() == (tmp_path / "home" / "store" / f"{name}-1").read_text() == "theirs"
    assert generation(tmp_path / "home").name == f"{name}-2" and store.left == [name, f"{name}-1"]
    assert filled(tmp_path / "home", log, LogStore).folds == 0
