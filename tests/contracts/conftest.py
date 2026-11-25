"""The tests of the contracts run on the fakes. A station that is merged becomes the default of `build`, and these tests
were written for an application whose every station is the fake one, to the last bit of a number. So here an application
that names no implementation has no real one to take. A test that wants a real one puts it into `REAL` itself."""

import pytest


@pytest.fixture(autouse=True)
def only_fakes(monkeypatch):
    monkeypatch.setattr("loopmath.app.REAL", {})
