"""The made up customer's shop for the integration test (plans/02-thin-path.md section 6.2).

Every test here runs once for each mix of fake and real modules: all fake, each merged module real alone, and all
merged modules real. The mixes are read from `loopmath.app.REAL`, so nothing here changes at a merge.

Every test runs under a watch: a write outside its scratch folder, a try at the network or a process that
was started fails it (assertion 14). So does a report of `record add` or `score add` that does not name a good
line of the customer as written. A command that is not built yet may be missing only while the lane it comes
with is not merged.
"""

from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

import pytest
import stage_done

from loopmath import app as application
from loopmath.kit.thin.customer import Customer
from loopmath.kit.thin.frame import Frame, frame
from loopmath.kit.thin.guard import watch
from loopmath.kit.thin.matrix import Scenario
from loopmath.kit.thin.seam import Seam, build, owed


def pytest_configure(config):
    stage_done.register(config)


def pytest_collection_modifyitems(items):
    stage_done.expect_failures(items)  # a test that joins lanes of a later stage waits for them (`tests/stage_done.py`)


def mixes() -> dict[str, dict[str, str]]:
    """All fake; each merged module real alone; all merged modules real."""
    fake = dict.fromkeys(application.INTERFACES, "fake")
    real = [name for name in application.INTERFACES if name in application.REAL]
    out = {"all fake": fake}
    out.update({f"{name} real": {**fake, name: "real"} for name in real})
    if len(real) > 1:
        out["merged real"] = {**fake, **dict.fromkeys(real, "real")}
    return out


class Shop:
    """Makes customers, each with an application in a scratch folder of its own."""

    def __init__(self, root: Path, make_app: Callable[[Path], Any]) -> None:
        self.root, self.make_app, self.seams, self.customers = root, make_app, [], []

    def customer(self, scenario: Scenario | None = None, *, beside: Customer | None = None,
                 change: Callable[[dict], dict] | None = None, planted: Frame | None = None,
                 **more: Any) -> Customer:
        """A customer who has defined the experiment of `scenario`, or the one of a frame that a test planted
        itself. `change` edits the input file first. `beside` puts the experiment in another customer's log."""
        fr = planted or frame(scenario or Scenario())
        if change is not None:
            given = change(copy.deepcopy(fr.experiment))
            fr = replace(fr, experiment=given, plan=replace(fr.plan, id=given["id"]))
        if beside is None:
            scratch = self.root / f"shop-{len(self.seams) + 1}"
            scratch.mkdir()
            self.seams.append(Seam(self.make_app(scratch), scratch))
        seam = self.seams[-1] if beside is None else beside.seam
        new = Customer(seam, fr, **more)
        self.customers.append(new)
        defined = new.define()
        assert defined.code == 0, defined.said
        return new

    def again(self, old: Customer) -> Customer:
        """The same customer started again: a new process, so a new application on the same folders, that finds
        the old one's result files."""
        old.seam.restart()
        self.customers.append(Customer(old.seam, old.frame))
        return self.customers[-1]

    def receipts(self) -> list[str]:
        """What the reports of the customers' own writes said that a good line's report does not say."""
        return [text for customer in self.customers for text in customer.receipts]

    def unbuilt(self) -> set[str]:
        return set().union(*(seam.unbuilt for seam in self.seams))


@pytest.fixture(params=list(mixes()))
def shop(request: pytest.FixtureRequest, tmp_path: Path) -> Any:
    use = mixes()[request.param]
    made = Shop(tmp_path, lambda scratch: build(use, scratch))
    with watch(tmp_path) as seen:
        yield made
    assert seen.problems() == []
    assert made.receipts() == []
    assert made.unbuilt() <= owed()
