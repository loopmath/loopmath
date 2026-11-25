"""The answers that are kept beside the generations."""

import json
import os

import pytest

from logstore_helpers import ALL_FAKE, TABLE, filled, log_of
from loopmath import app as application
from loopmath.contracts import answers, builders, fakes, pipeline
from loopmath.contracts.testing import a_row, a_truth
from loopmath.logstore import LogStore, kept


def answer(n=0, **more):
    return answers.seal({"schema": "loopmath.next/1", "experiment": "exp-1", "n": n, **more})


def test_an_answer_is_there_after_the_log_moved_for_another_process_and_after_a_rebuild(tmp_path):
    log = log_of(builders.build_log(a_truth(), builders.Plan(blocks=1), 1))
    store, one = filled(tmp_path, log, LogStore), answer()
    store.cache("key_1", one)
    log.append([a_row("another")])
    store.refresh(log, TABLE)
    other = LogStore(tmp_path)
    for each in (store, other):
        assert each.cached("key_1") == each.answer(one["id"]) == one
    store.rebuild(log, TABLE)
    assert other.cached("key_1") == other.answer(one["id"]) == one
    assert other.cached("key_2") is None and other.answer("ans_2") is None


def test_the_members_keep_their_order_and_the_numbers_their_digits(tmp_path):
    one = answer(0, z=1, a=[0.1 + 0.2, 1e-300, 12345678901234567890, None, True], name="é \x00", b={"y": 1, "x": 2})
    store = LogStore(tmp_path)
    store.cache("key_1", {**one})
    assert json.dumps(LogStore(tmp_path).cached("key_1")) == json.dumps(one)


def test_the_next_answer_under_a_key_takes_its_place_and_the_first_is_still_there(tmp_path):
    store, first, second = LogStore(tmp_path), answer(1), answer(2)
    store.cache("key_1", first)
    store.cache("key_1", second)
    store.cache("key_2", first)
    assert (store.cached("key_1"), store.cached("key_2")) == (second, first)
    assert store.answer(first["id"]) == first and store.answer(second["id"]) == second


def test_what_is_given_out_is_not_what_is_kept(tmp_path):
    for store in (LogStore(tmp_path), LogStore()):
        one = answer()
        store.cache("key_1", one)
        store.cached("key_1")["experiment"] = "changed"
        store.answer(one["id"])["experiment"] = "changed"
        assert store.cached("key_1") == answer()


def test_the_newest_are_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(kept, "KEEP", 5)
    store, made = LogStore(tmp_path), [answer(n) for n in range(8)]
    folder = tmp_path / "store" / "answers"
    for n, one in enumerate(made):
        store.cache(f"key_{n}", one)
        for path in folder.iterdir():  # so that a coarse clock cannot make two answers the same age
            os.utime(path, ns=(path.stat().st_mtime_ns - 10**9, path.stat().st_mtime_ns - 10**9))
    assert [n for n in range(8) if store.cached(f"key_{n}") is not None] == [3, 4, 5, 6, 7]
    assert [n for n in range(8) if store.answer(made[n]["id"]) is not None] == [3, 4, 5, 6, 7]
    assert len(list(folder.iterdir())) == 10
    assert kept.KEEP == 5


def test_five_hundred_is_how_many():
    assert kept.KEEP == 500


def test_the_names_of_the_files_are_hashes(tmp_path):
    store = LogStore(tmp_path)
    store.cache("../../key", answer())
    assert store.cached("../../key") == answer() and store.answer("../../ans") is None
    names = [p.name for p in (tmp_path / "store" / "answers").iterdir()]
    assert sorted(n.split("-")[0] for n in names) == ["id", "key"]
    assert all(len(n.split("-")[1]) == 64 + len(".json") for n in names)


@pytest.mark.parametrize("damage", ["", "{", "[]", '"x"', "null", '{"id": 3}', '{"id": "ans_other"}', "\udcff"])
@pytest.mark.parametrize("kind", ["id", "key"])
def test_a_damaged_answer_is_no_answer(kind, damage, tmp_path):
    store, one = LogStore(tmp_path), answer()
    store.cache("key_1", one)
    path, = (tmp_path / "store" / "answers").glob(f"{kind}-*.json")
    path.write_bytes(damage.encode("utf-8", "surrogateescape"))
    assert store.cached("key_1") is None
    assert (store.answer(one["id"]) is None) == (kind == "id")
    store.cache("key_1", one)
    assert store.cached("key_1") == one


class Counts(fakes.FakePolicy):
    asked = 0

    def next(self, *given):
        Counts.asked += 1
        return super().next(*given)


def test_next_answers_from_what_is_kept_and_makes_the_same_bytes_without_it(tmp_path, monkeypatch):
    monkeypatch.setattr(Counts, "asked", 0)
    log = log_of(builders.build_log(a_truth(), builders.Plan(blocks=1), 1))

    def app(home):
        return application.build({**ALL_FAKE, "log": lambda folders: log, "store": LogStore, "policy": Counts}, home)

    first = pipeline.next_answer(app(tmp_path / "a"), "exp-1")
    again = pipeline.next_answer(app(tmp_path / "a"), "exp-1")
    assert Counts.asked == 1 and json.dumps(again) == json.dumps(first)
    elsewhere = pipeline.next_answer(app(tmp_path / "b"), "exp-1")
    assert Counts.asked == 2 and json.dumps(elsewhere) == json.dumps(first)
    assert LogStore(tmp_path / "a").answer(first["id"]) == first
    fake = pipeline.next_answer(application.build({**ALL_FAKE, "log": lambda folders: log}), "exp-1")
    assert json.dumps(fake) == json.dumps(first)
