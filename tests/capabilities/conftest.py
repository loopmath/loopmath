"""What loopmath can do, asked as a customer asks for it.

Each test is marked with the stage and the station that must make it pass, and is expected to fail until that stage is
done. Whoever merges a stage raises `DONE` in `tests/stage_done.py`. A station is tested before that by naming it:

    LOOPMATH_TEST_DONE=3 LOOPMATH_TEST_USE=policy=loopmath.decide:Policy,engine=fake pytest tests/capabilities
"""

import capability_ways
import pytest
import stage_done


def pytest_configure(config):
    stage_done.register(config)


def pytest_collection_modifyitems(items):
    stage_done.expect_failures(items)


@pytest.fixture
def make_app(tmp_path):
    """Make an application on a folder of its own. `use` goes before what the environment names."""
    made = []

    def make(**use):
        made.append(None)
        return capability_ways.application(tmp_path / str(len(made)), **use)

    return make
