"""`loopmath outcome --rule review RUN...`, the runs view's listing of runs it could help, and the import mark (0.2.7).

A finished run with a review or accepted verdict, no tests verdict, and an outcome its rule cannot read is
listed by `runs`, with the command. The command moves the named runs to the review rule, saves the rule they
had, rescores their receipts and refits once. `outcome --undo-rule RUN...` restores the saved rule exactly, even
one of the user's own named `review`; naming the previous rule does too when its name differs. It refuses a run
with a tests verdict and any other rule name, and writes nothing unless every named run can move. From 0.2.7
`run import` marks what it stored, so the resolver reads those runs by the review rule with no command.
Synthetic runs only.
"""

from __future__ import annotations


import pytest

from loopmath.store import fitjob
from loopmath.store.home import Store
from tests.store.store_helpers import finished_doc

AT = "2026-09-20T11:30:00-07:00"


@pytest.fixture(autouse=True)
def refits(monkeypatch):
    calls = []
    monkeypatch.setattr(fitjob, "spawn_fit", lambda home, **kw: calls.append(str(home)) or {"started": True, "pid": 0})
    return calls


def _verdict(name, value, i=0):
    return {"id": f"sig_{name}_{i}", "kind": "verdict", "name": name, "value": value, "observed_at": AT,
            "tier": "reported"}


def _store(home, *docs):
    for doc in docs:
        Store(home).import_run(doc, finished=True, check=False)
    return home


def _rule(home, run_id):
    run = Store(home).run_doc(run_id)["run"]
    return run.get("acceptance_rule"), (run.get("ext") or {}).get("dev.loopmath.rule_change")


def test_store_import_run_itself_does_not_mark(tmp_path):
    home = _store(tmp_path / "h", finished_doc("run_plain"))
    assert "dev.loopmath.import" not in (Store(home).run_doc("run_plain")["run"].get("ext") or {})
