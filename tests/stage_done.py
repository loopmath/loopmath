"""The last stage that is done, and the mark for a test that waits for a later one.

A test is marked with the stage and the station that must make it pass:

    @pytest.mark.capability(stage=3, station="prior, engine-parts")

Until that stage is done it is expected to fail. Whoever merges a stage raises `DONE`. A station is tested before
that by naming the stage: `LOOPMATH_TEST_DONE=3 pytest tests/capabilities tests/integration`.

The folders that use the mark call `register` and `expect_failures` from their `conftest.py`.
"""

import os

import pytest

DONE = 3  # the last stage that is done


def register(config) -> None:
    config.addinivalue_line("markers", "capability(stage, station): the stage and the station that make the test pass")


def expect_failures(items) -> None:
    """Mark each test of a stage that is not done as expected to fail, once."""
    done = int(os.environ.get("LOOPMATH_TEST_DONE") or DONE)
    for item in items:
        mark = item.get_closest_marker("capability")
        if mark is None or mark.kwargs["stage"] <= done or getattr(item, "_waits_for_a_stage", False):
            continue
        item._waits_for_a_stage = True
        reason = f"stage {mark.kwargs['stage']}: {mark.kwargs['station']}"
        item.add_marker(pytest.mark.xfail(reason=reason, strict=False))
