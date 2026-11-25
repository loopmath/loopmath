"""Dollars that were paid stay, and dollars worked out from tokens follow the price table."""

import pytest

from logstore_helpers import TABLE, filled, generation, held, run_files
from loopmath.contracts import cost, fakes
from loopmath.contracts import prices as price_tables
from loopmath.contracts.testing import a_row, dearer
from loopmath.logstore import LogStore

TOKENS = {"tokens": {"input": 1000000, "output": 1000}}


@pytest.fixture
def log():
    made = fakes.FakeLog()
    assert made.append([a_row("paid", cost={"usd": 0.0000004}), a_row("made", model="claude-opus-5-5", cost=TOKENS),
                        a_row("neither")]).ok
    return made


def dollars(store):
    return {run: cost.run_usd(store.run(run)) for run in ("paid", "made", "neither")}


def test_a_new_price_table_moves_worked_out_dollars_alone(log, tmp_path):
    store = filled(tmp_path / "home", log, LogStore)
    first, files = dollars(store), run_files(tmp_path / "home")
    assert first["paid"] == (0.0000004, "paid") and first["neither"] == (None, None)
    assert first["made"][0] > 0 and first["made"][1] == "worked_out"
    dear = price_tables.load(dearer(tmp_path / "prices", 2.0))
    was = store.as_of
    store.refresh(log, dear)
    second, now = dollars(store), store.as_of
    assert second["paid"] == first["paid"] and second["neither"] == first["neither"]
    assert second["made"] == (pytest.approx(2 * first["made"][0], rel=1e-9), "worked_out")
    assert (now["log"], now["software"], now["files"]) == (was["log"], was["software"], was["files"])
    assert now["prices"] == price_tables.digest(dear) != was["prices"]
    changed = {name for name, data in run_files(tmp_path / "home").items() if data != files[name]}
    assert "made.ocp.json" in changed

    for fresh in (tmp_path / "fresh", tmp_path / "home"):  # one made from nothing, and one that reads the warm one's files
        other = LogStore(fresh)
        other.refresh(log, dear)
        assert held(other) == held(store) and dollars(other) == second
        assert run_files(fresh) == run_files(tmp_path / "home")
    assert (generation(tmp_path / "fresh") / "state.json").read_bytes() == (
        generation(tmp_path / "home") / "state.json").read_bytes()
    store.refresh(log, TABLE)
    assert dollars(store) == first and run_files(tmp_path / "home") == files


def test_a_warm_store_and_one_made_again_give_the_same_bytes(log, tmp_path):
    store = filled(tmp_path, log, LogStore)
    dear = price_tables.load(dearer(tmp_path / "prices"))
    store.refresh(log, dear)
    warm = {p.name: p.read_bytes() for p in generation(tmp_path).rglob("*.json")}
    store.rebuild(log, dear)
    assert {p.name: p.read_bytes() for p in generation(tmp_path).rglob("*.json")} == warm
