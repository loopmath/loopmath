"""Dollars no float holds (an attempt's `cost.usd` an integer `float()` cannot convert): a run to be finished with
them is refused by name before anything is written, by `Store.import_run`, `Store.finish`, `run finish` and
`run import --finish` alike, so no run file, index row, pending signal or receipt changes. `run import` without
`--finish` stores such a run open, as before; the rest of a batch goes on as before."""

from __future__ import annotations

import hashlib
import json

import pytest
from store_helpers import finished_doc

from loopmath.store import Store, fitjob
from loopmath.store import runs as R
from loopmath.store.home import DollarsPastFloat
from loopmath.types import Signal

BIG = 10 ** 400
WHERE = "attempts[0].cost.usd"
BEFORE = {"config": "cfg_aaaaaaaaaaaa", "p_success": {"mean": 0.7, "lo": 0.6, "hi": 0.8, "level": 0.8},
          "cost": {"usd": {"mean": 1.0, "lo": 0.5, "hi": 1.5, "level": 0.8},
                   "tokens": {"mean": 1, "lo": 0, "hi": 2, "level": 0.8}},
          "ell": {"usd": {"mean": 1.2, "lo": 0.6, "hi": 1.8, "level": 0.8},
                  "tokens": {"mean": 1, "lo": 0, "hi": 2, "level": 0.8}},
          "rounds": {"mean": 1, "lo": 1, "hi": 1, "level": 0.8}, "per_piece": {}, "support": 3}


@pytest.fixture(autouse=True)
def fits(monkeypatch):
    """The refits started, one entry each."""
    started: list[str] = []

    def spawn(home, **kw):
        started.append(str(home))
        return {"started": True, "pid": 0}

    monkeypatch.setattr(fitjob, "spawn_fit", spawn)
    return started


def _refusal(run: str, where: str = WHERE) -> str:
    return f"run {run}: {where} is past what a float holds, so the run cannot be finished; nothing was written"


def _big(run: str) -> dict:
    doc = finished_doc(run, usd=0.1)
    doc["attempts"][0]["cost"]["usd"] = BIG
    return doc


def _write(path, doc) -> str:
    path.write_text(json.dumps(doc), encoding="utf-8")
    return str(path)


def _tree(home) -> dict[str, str]:
    return {str(p.relative_to(home)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(home.rglob("*")) if p.is_file()} if home.exists() else {}


def _rows(home, run: str) -> list[dict]:
    store = Store(home)
    if not store.index_path.exists():
        return []
    return [json.loads(line) for line in store.index_path.read_text(encoding="utf-8").splitlines()
            if json.loads(line).get("run") == run]


def _open_with_signal_and_receipt(home, run: str) -> Store:
    """The run stored open, with a pending signal and the receipt `run start --rec` writes."""
    store = Store(home)
    store.import_run(_big(run), finished=False)
    assert store.add_signal(run, Signal(id="sig_pending1", run=run, kind="verdict", name="tests", value="pass",
                                        tier="verified", source={"kind": "ci"},
                                        observed_at="2026-09-20T11:00:00-07:00")) == "pending"
    store.write_receipt({"id": f"rct_{run}", "rec": None, "run": run, "fit": "fit_1", "before": BEFORE})
    return store


# ------------------------------------------------------------------ the check


@pytest.mark.parametrize(("attempts", "where"), [
    ([], None), ([{"cost": {"usd": 1e308}}], None), ([{"cost": {"usd": 10 ** 308}}], None),
    ([{"cost": {"usd": True}}], None), ([{"cost": "x"}, {"cost": {}}], None),
    ([{"cost": {"usd": 0.1}}, {"cost": {"usd": 10 ** 309}}, {"cost": {"usd": BIG}}], "attempts[1].cost.usd"),
    (["not an attempt", {"cost": {"usd": -BIG}}], "attempts[1].cost.usd")],
    ids=["none", "float", "int-a-float-holds", "bool", "no-dollars", "first-named", "index-counts-every-item"])
def test_the_check_names_the_first_attempt_whose_dollars_no_float_holds(attempts, where):
    assert R.dollars_past_float({"attempts": attempts}) == where


# ------------------------------------------------------------------ the store


@pytest.mark.parametrize("how", ["finished", "store-ext-finished"])
def test_store_import_run_refuses_a_run_to_be_finished_and_writes_nothing(how, tmp_path):
    """Finished by the argument, or by the document's own store ext with `finished=False`: either way finished."""
    home, doc = tmp_path / "lm", _big("run-big")
    if how == "store-ext-finished":
        R.set_store_ext(doc, state=R.FINISHED)
    with pytest.raises(DollarsPastFloat) as caught:
        Store(home).import_run(doc, finished=how == "finished")
    assert (str(caught.value), caught.value.run, caught.value.path) == (_refusal("run-big"), "run-big", WHERE)
    assert _tree(home) == {}


def test_store_import_run_stores_it_open_as_before(tmp_path):
    home = tmp_path / "lm"
    Store(home).import_run(_big("run-big"), finished=False)
    assert Store(home).run_doc("run-big")["attempts"][0]["cost"]["usd"] == BIG
    assert [r["state"] for r in _rows(home, "run-big")] == ["open"]


def test_store_finish_refuses_and_leaves_the_run_open(tmp_path):
    home = tmp_path / "lm"
    store = _open_with_signal_and_receipt(home, "run-big")
    before = _tree(home)
    with pytest.raises(DollarsPastFloat, match=_refusal("run-big").replace("[", r"\[").replace("]", r"\]")):
        store.finish("run-big", store.run_doc("run-big"))
    assert _tree(home) == before and not R.is_finished(store.run_doc("run-big"))
