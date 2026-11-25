"""What the store reads back is what it made from the log, or it is made again."""

import json
from pathlib import Path

import pytest

from logstore_helpers import ALL_FAKE, TABLE, document_log, filled, files_of, generation, held, log_of, rich_log
from loopmath import app as application
from loopmath.cmd import main
from loopmath.contracts import answers, builders, fakes, pipeline
from loopmath.contracts.canon import sha256
from loopmath.contracts.testing import a_row, a_truth
from loopmath.logstore import LogStore, kept
from loopmath.logstore import generation as generations
from loopmath.score import JudgeScorer


def small_log():
    return log_of(builders.build_log(a_truth(), builders.Plan(blocks=2), 1))


def application_of(log, home):
    return application.build({**ALL_FAKE, "log": lambda folders: log, "store": LogStore}, home)


# The indexes of a generation.


def without_members(state):
    state["of"] = {ident: [] for ident in state["of"]}


def without_decisions(state):
    state["decisions"] = []


def without_reports(state):
    state["report"] = []


def without_a_run(state):
    del state["runs"][0]


def of_another_time(state):
    state["as_of"]["log"] = "sha256:" + "0" * 64


CHANGES = [without_members, without_decisions, without_reports, without_a_run, of_another_time]


@pytest.mark.parametrize("change", CHANGES)
@pytest.mark.parametrize("listed", [False, True])  # whether the list of the generation's files was changed with it
def test_a_changed_state_is_made_again(listed, change, tmp_path):
    log = rich_log()
    filled(tmp_path, log, LogStore)
    place, whole = generation(tmp_path), files_of(generation(tmp_path))
    state = json.loads((place / "state.json").read_text())
    change(state)
    (place / "state.json").write_text(json.dumps(state, separators=(",", ":")))
    if listed and (place / "made.json").exists():
        made = json.loads((place / "made.json").read_text())
        made["files"]["state.json"] = sha256((place / "state.json").read_bytes())
        (place / "made.json").write_text(json.dumps(made, separators=(",", ":")))
    changed = (place / "state.json").read_bytes()
    cold = filled(tmp_path, log, LogStore)
    assert cold.folds == 1 and held(cold) == held(filled(None, log, fakes.FakeStore))
    assert {**files_of(generation(tmp_path)), "made.json": b""} == {**whole, "made.json": b""}
    assert filled(tmp_path, log, LogStore).folds == 0
    if listed:
        assert generation(tmp_path) == place and cold.left == []
    else:  # it is not what the list says, so it is not the store's to delete
        assert cold.left == [place.name] and files_of(place) == {"state.json": changed}


def test_a_generation_of_another_state_under_the_name_of_this_one_is_made_again(tmp_path):
    one, two = small_log(), rich_log()
    filled(tmp_path / "one", one, LogStore)
    filled(tmp_path / "two", two, LogStore)
    target = generation(tmp_path / "one")
    for name, data in files_of(generation(tmp_path / "two")).items():  # whole, and of the other log
        (target / name).write_bytes(data)
    pointer = (tmp_path / "two" / "store" / "current").read_text()
    (tmp_path / "one" / "store" / "current").write_text(pointer.replace(generation(tmp_path / "two").name, target.name))
    cold = filled(tmp_path / "one", one, LogStore)
    assert cold.folds == 1 and held(cold) == held(filled(None, one, fakes.FakeStore))


def test_a_whole_generation_that_says_it_is_of_another_state_is_made_again(tmp_path):
    """Everything fits together, the pointer too, and only what the state is of does not."""
    one, two = small_log(), rich_log()
    filled(tmp_path / "one", one, LogStore)
    filled(tmp_path / "two", two, LogStore)
    target, files = generation(tmp_path / "one"), files_of(generation(tmp_path / "two"))
    del files["made.json"]
    for name, data in files.items():
        (target / name).write_bytes(data)
    made = generations.list_of(target.name, files)
    (target / "made.json").write_bytes(made)
    (target.parent / "current").write_text(f"{target.name} {sha256(made)}\n")
    cold = filled(tmp_path / "one", one, LogStore)
    assert cold.folds == 1 and held(cold) == held(filled(None, one, fakes.FakeStore))


# The answers.


def first_answer(log, home):
    """The first answer, and the files of it: by its id and by its key."""
    said = pipeline.next_answer(application_of(log, home), "exp-1")
    return said, [next((home / "store" / "answers").glob(f"{kind}-*.json")) for kind in ("id", "key")]


def test_a_kept_answer_that_was_changed_is_worked_out_again(tmp_path):
    log = small_log()
    said, (by_id, _) = first_answer(log, tmp_path)
    changed = json.loads(by_id.read_text())
    changed["spent"]["runs_usd"] += 1.0
    by_id.write_text(json.dumps(changed, separators=(",", ":")))
    assert LogStore(tmp_path).answer(said["id"]) is None
    again = pipeline.next_answer(application_of(log, tmp_path), "exp-1")
    assert json.dumps(again) == json.dumps(said) and LogStore(tmp_path).answer(said["id"]) == said


def test_members_in_another_order_are_other_bytes(tmp_path):
    log = small_log()
    said, (by_id, _) = first_answer(log, tmp_path)
    by_id.write_text(json.dumps(dict(reversed(said.items())), separators=(",", ":")))
    again = pipeline.next_answer(application_of(log, tmp_path), "exp-1")
    assert json.dumps(again) == json.dumps(said)


@pytest.mark.parametrize("what", ["the record", "the id in it"])
def test_a_key_record_of_another_key_is_no_answer(what, tmp_path):
    log = small_log()
    old, (_, old_key) = first_answer(log, tmp_path)
    was = old_key.read_text()
    log.append([a_row("another", experiment="exp-1", arm="new", pair="t1#7")])
    new = pipeline.next_answer(application_of(log, tmp_path), "exp-1")
    new_key = next(p for p in (tmp_path / "store" / "answers").glob("key-*.json") if p != old_key)
    edited = json.dumps({**json.loads(new_key.read_text()), "id": old["id"]})
    new_key.write_text(was if what == "the record" else edited)
    again = pipeline.next_answer(application_of(log, tmp_path), "exp-1")
    assert json.dumps(again) == json.dumps(new) and again["as_of"] != old["as_of"]


def test_a_record_under_the_name_of_another_key_is_no_answer(tmp_path):
    store = LogStore(tmp_path)
    for n in (1, 2):
        store.cache(f"key_{n}", answers.seal({"schema": "loopmath.next/1", "n": n}))
    one, two = ((tmp_path / "store" / "answers" / kept._file("key", f"key_{n}")) for n in (1, 2))
    two.write_bytes(one.read_bytes())
    assert store.cached("key_1")["n"] == 1 and store.cached("key_2") is None


@pytest.mark.parametrize("schema", ["loopmath.next/1", "loopmath.describe/1", "loopmath.pick/1", "loopmath.scores/1",
                                    "loopmath.of-tomorrow/7", None])
@pytest.mark.parametrize("on_disk", [True, False])
def test_every_sealed_answer_is_kept_and_given_back(on_disk, schema, tmp_path):
    one = answers.seal({"schema": schema, "experiment": "exp-1", "runs": [{"id": "r-1", "quality": None}]})
    LogStore(tmp_path if on_disk else None).cache("key_0", one)
    store = LogStore(tmp_path if on_disk else None)
    store.cache("key_1", one)
    for at in (store, LogStore(tmp_path)) if on_disk else (store,):
        assert json.dumps(at.cached("key_1")) == json.dumps(at.answer(one["id"])) == json.dumps(one)


@pytest.mark.parametrize("wrong", [
    {"schema": "loopmath.scores/1", "id": "ans_" + "0" * 24}, {"schema": "loopmath.scores/1"}, {},
    {"schema": "loopmath.scores/1", "id": None}, {"schema": "loopmath.scores/1", "id": 3}])
def test_an_answer_that_is_not_sealed_is_not_kept(wrong, tmp_path):
    for store in (LogStore(tmp_path), LogStore()):
        store.cache("key_1", wrong)
        assert store.cached("key_1") is None and store.answer(str(wrong.get("id"))) is None
    assert not (tmp_path / "store").exists()


def test_an_answer_that_cannot_be_written_as_json_is_not_kept(tmp_path):
    deep = []
    for _ in range(1_000_000):  # as deep as no Python writes it
        deep = [deep]
    for more in (float("nan"), {3, 4}, deep, "\ud800"):
        for store in (LogStore(tmp_path), LogStore()):
            store.cache("key_1", {"schema": "loopmath.scores/1", "id": "ans_1", "more": more})
            assert store.cached("key_1") is None and store.answer("ans_1") is None
    assert not (tmp_path / "store").exists()


def test_score_show_is_worked_out_once(tmp_path, capsys, monkeypatch):
    """The real command and the real scorer, on one application, on the same again, and on another of the same home."""
    log, scored, score = small_log(), [], JudgeScorer.score
    monkeypatch.setattr(JudgeScorer, "score", lambda self, given: (scored.append(given.experiment.id),
                                                                   score(self, given))[1])

    def app():
        return application.build({"log": lambda folders: log, "store": LogStore, "scorer": JudgeScorer}, tmp_path)

    def shown(of):
        assert main(["score", "show", "--experiment", "exp-1", "--json"], of) == 0
        return capsys.readouterr().out

    one, other = app(), app()
    first = shown(one)
    assert scored == ["exp-1"] and json.loads(first)["schema"] == "loopmath.scores/1" and json.loads(first)["runs"]
    assert shown(one) == shown(other) == first and scored == ["exp-1"]
    assert other.store.answer(json.loads(first)["id"]) == json.loads(first)
    assert log.append([a_row("another", experiment="exp-1", arm="new", pair="t1#9")]).ok
    assert shown(other) != first and scored == ["exp-1"] * 2  # the log moved, so it is another report


def test_a_score_report_that_was_changed_on_disk_is_no_answer(tmp_path):
    store = LogStore(tmp_path)
    one = answers.seal({"schema": "loopmath.scores/1", "runs": [{"id": "r-1", "quality": 0.5}]})
    store.cache("key_1", one)
    path, = (tmp_path / "store" / "answers").glob("id-*.json")
    path.write_text(path.read_text().replace("0.5", "0.9"))
    assert store.cached("key_1") is None and store.answer(one["id"]) is None


def test_what_is_given_is_what_was_checked(tmp_path, monkeypatch):
    """Another call keeps the same answer, with its members in another order, while this one is looked up."""
    store, other = LogStore(tmp_path), LogStore(tmp_path)
    one = answers.seal({"schema": "loopmath.next/1", "spent": {"runs_usd": 1.0, "judging_usd": 0.5, "unknown": 2}})
    turned = {**one, "spent": dict(reversed(one["spent"].items()))}
    assert turned == one and json.dumps(turned) != json.dumps(one)
    store.cache("key_1", one)
    read, turns = Path.read_bytes, []

    def meanwhile(self):
        data = read(self)
        if self.name.startswith("id-") and not turns:
            turns.append(self.name)
            other.cache("key_2", turned)
        return data

    monkeypatch.setattr(Path, "read_bytes", meanwhile)
    got = store.cached("key_1")
    assert turns and json.dumps(got) == json.dumps(one)
    assert json.dumps(store.cached("key_2")) == json.dumps(turned)


def test_an_answer_under_the_name_of_another_is_no_answer(tmp_path):
    store = LogStore(tmp_path)
    one, two = (answers.seal({"schema": "loopmath.next/1", "n": n}) for n in (1, 2))
    store.cache("key_1", one)
    path, = (tmp_path / "store" / "answers").glob("id-*.json")
    path.write_text(json.dumps(two, separators=(",", ":")))
    assert store.answer(one["id"]) is None and store.answer(two["id"]) is None and store.cached("key_1") is None


@pytest.mark.parametrize("ident", [3, None, ["x"], "ans_nobody"])
def test_a_key_record_with_no_id_in_it_is_no_answer(ident, tmp_path):
    store = LogStore(tmp_path)
    store.cache("key_1", answers.seal({"schema": "loopmath.next/1"}))
    path, = (tmp_path / "store" / "answers").glob("key-*.json")
    path.write_text(json.dumps({**json.loads(path.read_text()), "id": ident}))
    assert store.cached("key_1") is None


def test_an_answer_that_was_changed_is_not_kept_and_the_one_that_is_there_stays(tmp_path):
    for store in (LogStore(tmp_path), LogStore()):
        one = answers.seal({"schema": "loopmath.next/1", "experiment": "exp-1"})
        store.cache("key_1", one)
        for wrong in ({**one, "experiment": "exp-2"}, {**one, "id": "ans_other"}, {**one, "schema": "loopmath.other/1"},
                      {k: v for k, v in one.items() if k != "id"}):
            store.cache("key_1", wrong)
            store.cache("key_2", wrong)
        assert store.cached("key_1") == store.answer(one["id"]) == one
        assert store.cached("key_2") is None and store.answer("ans_other") is None


# The files that the log names.


class Flaky(fakes.FakeLog):
    """A log whose attached files cannot be read for a while: there when the log is stamped, and gone after."""

    reading, gone = False, 0

    def snapshot(self):
        self.reading = True
        try:
            return super().snapshot()
        finally:
            self.reading = False

    def attached(self, sha):
        if not self.reading and self.gone > 0:
            self.gone -= 1
            return self.instead
        return super().attached(sha)

    instead = None


def flaky(log):
    made = Flaky()
    made.files, made.docs = log.files, log.docs
    return made


@pytest.mark.parametrize("instead", [None, b"{}"])
@pytest.mark.parametrize("make", [small_log, rich_log, document_log])
def test_a_file_that_is_gone_for_a_moment_leaves_nothing_stale(make, instead, tmp_path):
    log = flaky(make())
    log.gone, log.instead = 1, instead
    store = filled(tmp_path, log, LogStore)
    assert log.gone == 0
    full = held(filled(None, log, fakes.FakeStore))
    assert held(store) == full and held(filled(tmp_path, log, LogStore)) == full
    assert held(filled(tmp_path / "fresh", log, LogStore)) == full
    log.gone = 1
    store.rebuild(log, TABLE)
    assert log.gone == 0 and held(store) == held(filled(tmp_path, log, LogStore)) == full


@pytest.mark.parametrize("home", [True, False])
def test_a_file_that_stays_gone_is_an_error_and_nothing_is_published(home, tmp_path):
    log = flaky(small_log())
    log.gone = 10**9
    place = tmp_path / "home" if home else None
    store = LogStore(place)
    for door in (store.refresh, store.rebuild):
        with pytest.raises(OSError, match="could not be read"):
            door(log, TABLE)
    assert not home or not (place / "store" / "current").exists()
    assert store.runs(None) == [] and store.as_of == {}
    log.gone = 0
    store.refresh(log, TABLE)
    assert held(store) == held(filled(None, log, fakes.FakeStore)) and len(store.runs("exp-1")) == 12


def test_the_old_generation_is_still_there_after_a_file_could_not_be_read(tmp_path):
    log = flaky(small_log())
    store = filled(tmp_path, log, LogStore)
    was, name = held(store), generation(tmp_path).name
    log.append([a_row("another")])
    log.gone = 10**9
    with pytest.raises(OSError):
        store.refresh(log, TABLE)
    assert held(store) == was and generation(tmp_path).name == name


# A rebuild.


def uncached(app):
    """The answer of `next`, worked out from what the store holds."""
    seen = pipeline.look(app, "exp-1")
    return json.dumps(app.policy.next(seen.experiment, seen.engine, seen.state))


def rebuilt_answers(tmp_path, capsys):
    """The answer before and after `self rebuild`, worked out both times."""
    app = application_of(small_log(), tmp_path)
    pipeline.refresh(app)
    before = uncached(app)
    assert main(["self", "rebuild"], app) == 0
    capsys.readouterr()
    return before, uncached(app)


def test_a_rebuild_gives_the_same_answer_worked_out_again(tmp_path, capsys):
    before, after = rebuilt_answers(tmp_path, capsys)
    assert before == after and json.loads(after)["spent"]["runs_usd"] > 0


def test_a_rebuild_that_loses_members_of_an_experiment_is_seen(tmp_path, capsys, monkeypatch):
    """The test above can fail: with a rebuild that loses the members, the answers differ."""
    unpack = generations.unpack

    def loses(get):
        found = unpack(get)
        found.of.update({ident: [] for ident in found.of})
        return found

    app = application_of(small_log(), tmp_path)
    pipeline.refresh(app)
    before = uncached(app)
    monkeypatch.setattr("loopmath.logstore.store.unpack", loses)
    assert main(["self", "rebuild"], app) == 0
    capsys.readouterr()
    after = uncached(app)
    assert before != after and json.loads(after)["spent"]["runs_usd"] == 0
