"""The rows of these tests come from the fakes of the other stations: the tolerances were sized on them. So here an
application that names no implementation has no real one to take, as in the tests of the contracts."""

import pytest


@pytest.fixture(autouse=True)
def only_fakes(monkeypatch):
    monkeypatch.setattr("loopmath.app.REAL", {})
