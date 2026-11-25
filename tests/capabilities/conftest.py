"""What loopmath can do, asked as a customer asks for it.

Each test is marked with the stage and the station that must make it pass, and is expected to fail until that stage is
done. Whoever merges a stage raises `DONE`. A station is tested before that by naming it:

    LOOPMATH_TEST_DONE=3 LOOPMATH_TEST_USE=policy=loopmath.decide:Policy,engine=fake pytest tests/capabilities
"""

import os

import capability_ways
import pytest

DONE = 1  # the last stage that is done


def pytest_configure(config):
    config.addinivalue_line("markers", "capability(stage, station): the stage and the station that make the test pass")


def pytest_collection_modifyitems(items):
    done = int(os.environ.get("LOOPMATH_TEST_DONE") or DONE)
    for item in items:
        mark = item.get_closest_marker("capability")
        if mark is not None and mark.kwargs["stage"] > done:
            reason = f"stage {mark.kwargs['stage']}: {mark.kwargs['station']}"
            item.add_marker(pytest.mark.xfail(reason=reason, strict=False))


@pytest.fixture
def make_app(tmp_path):
    """Make an application on a folder of its own. `use` goes before what the environment names."""
    made = []

    def make(**use):
        made.append(None)
        return capability_ways.application(tmp_path / str(len(made)), **use)

    return make
