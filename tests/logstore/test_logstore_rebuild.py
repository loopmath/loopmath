"""The command `self rebuild`."""

import json
import threading

import pytest

from logstore_helpers import ALL_FAKE, TABLE, files_of, generation, held, rich_log
from loopmath import app as application
from loopmath.cmd import main
from loopmath.contracts import answers, fakes
from loopmath.contracts.testing import a_row, a_score, dearer
from loopmath.logstore import LogStore
from loopmath.store import lock


@pytest.fixture
def made(tmp_path):
    log = rich_log()
    return application.build({**ALL_FAKE, "log": lambda folders: log, "store": LogStore}, tmp_path), tmp_path


def run(capsys, *argv, app):
    code = main(["self", "rebuild", *argv], app)
    out = capsys.readouterr()
    return code, out.out, out.err


def test_it_deletes_the_generations_and_folds_again_and_says_the_counts(made, capsys):
    app, home = made
    app.store.refresh(app.log, TABLE)
    one = answers.seal({"schema": "loopmath.next/1"})
    app.store.cache("key_1", one)
    before, was = files_of(home / "store"), held(app.store)
    (home / "store" / ("gen-" + "a" * 32)).mkdir()
    code, out, err = run(capsys, app=app)
    assert (code, err) == (0, "") and app.store.folds == 2
    assert files_of(home / "store") == before and not (home / "store" / ("gen-" + "a" * 32)).exists()
    assert held(app.store) == was and app.store.answer(one["id"]) == app.store.cached("key_1") == one
    first, *rest = out.splitlines()
    readings = sum(len(d["run"]["signals"]) for d in app.store.runs(None))
    assert first == f"runs {len(app.store.runs(None))}, readings {readings}, refused 3, waiting 4"
    assert [line.split()[0] for line in rest] == ["refused"] * 3 + ["waiting"] * 4
    assert "waiting  score 's-late' is waiting for run 'r-nobody'" in rest


def test_json(made, capsys):
    app, _ = made
    code, out, _ = run(capsys, "--json", app=app)
    said = json.loads(out)
    assert code == 0 and list(said) == ["schema", "as_of", "runs", "readings", "refused", "waiting", "left"]
    assert said["schema"] == "loopmath.rebuild/1" and said["as_of"] == app.store.as_of
    assert said["runs"] == len(app.store.runs(None))
    assert {w["code"] for w in said["refused"]} == {"line_refused", "duplicate_id"}
    assert {w["code"] for w in said["waiting"]} == {"waiting_experiment", "waiting_line", "waiting_run"}


def test_the_counts_are_those_of_the_log(tmp_path, capsys):
    log = fakes.FakeLog()
    app = application.build({**ALL_FAKE, "log": lambda folders: log, "store": LogStore}, tmp_path)
    assert run(capsys, app=app)[1] == "runs 0, readings 0, refused 0, waiting 0\n"
    report = log.append([a_row("r-1", outcome={"score": 0.1, "name": "quality", "judge": "j1"}), a_row("r-2"),
                         a_score("s-1", "r-1"), a_score("s-2", "r-1", call="2"), a_score("s-3", "r-3")])
    assert report.ok, report.to_dict()
    out = run(capsys, app=app)[1]
    assert out.splitlines() == ["runs 2, readings 3, refused 0, waiting 1",
                                "waiting  score 's-3' is waiting for run 'r-3'"]


def test_it_uses_the_price_table_of_now(made, capsys):
    app, home = made
    run(capsys, app=app)
    old = generation(home).name
    app.prices = dearer(home / "prices")
    run(capsys, app=app)
    assert generation(home).name != old and app.store.as_of["prices"] != TABLE._contracts_digest


def test_a_store_that_keeps_nothing_only_folds(tmp_path, capsys):
    log = rich_log()
    for factory in (fakes.FakeStore, lambda home: LogStore()):
        app = application.build({**ALL_FAKE, "log": lambda folders: log, "store": factory}, tmp_path / "home")
        code, out, _ = run(capsys, app=app)
        assert code == 0 and out.startswith(f"runs {len(app.store.runs(None))}, readings ")
    assert not (tmp_path / "home").exists()


def test_a_lock_that_is_held_is_said(made, capsys, monkeypatch):
    app, home = made
    monkeypatch.setattr(lock, "LOCK_TIMEOUT_S", 0.1)
    has, go = threading.Event(), threading.Event()

    def hold():
        with lock.store_lock(home / "store"):
            has.set()
            go.wait(60)

    thread = threading.Thread(target=hold)
    thread.start()
    assert has.wait(10)
    try:
        code, out, err = run(capsys, "--json", app=app)
    finally:
        go.set()
        thread.join()
    assert code == 4 and json.loads(out)["schema"] == "loopmath.error/1" and "locked" in err


def test_a_folder_that_cannot_be_written_to_is_said(made, capsys):
    app, home = made
    (home / "store").write_text("in the way")
    code, out, err = run(capsys, app=app)
    assert code == 1 and out == "" and err.startswith("error: the store cannot be made: ")
