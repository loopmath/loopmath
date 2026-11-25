"""The tests of this folder put an application together with fakes wherever they do not say otherwise."""

import pytest


@pytest.fixture(autouse=True)
def only_fakes(monkeypatch):
    """`build()` gives fakes, as it does for a lane on its own."""
    monkeypatch.setattr("loopmath.app.REAL", {})
