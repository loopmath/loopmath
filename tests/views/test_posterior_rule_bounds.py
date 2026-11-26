"""What the posterior page reads from the store and cannot use: a stored rule whose score target no float holds is
no rule, and a file holding an integer with more digits than Python reads from text is skipped as an unparseable
one is, at each loop over the store's recommendations and runs. On the synthetic store of test_results_view."""

from __future__ import annotations

import json
import os
import sys

import pytest


HUGE = 10**400  # an integer JSON can write and no float can hold
LIMIT = 4300  # CPython's default limit on the digits of an integer read from text
NEWEST = 1_790_000_000  # _write_rec's time for a recommendation of age 0
# A target no float holds ----------------------------------------------------------------------------------


# A file Python cannot read ---------------------------------------------------------------------------------

@pytest.fixture
def digit_limit():
    """The default limit for the test, whatever the environment set, put back after."""
    old = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(LIMIT)
    yield
    sys.set_int_max_str_digits(old)


def _unreadable(path, digits=LIMIT + 1):
    """A JSON object holding a `digits`-digit integer, written as text so the integer is never built here; the
    newest file of its folder."""
    path.write_text('{"rec": "rec_long", "n": 1' + "0" * (digits - 1) + "}", encoding="utf-8")
    os.utime(path, (NEWEST + 10, NEWEST + 10))
    return path


def test_the_files_sit_on_either_side_of_the_limit(digit_limit, tmp_path):
    with pytest.raises(ValueError) as caught:
        json.loads(_unreadable(tmp_path / "long.json").read_text(encoding="utf-8"))
    assert not isinstance(caught.value, json.JSONDecodeError)
    assert json.loads(_unreadable(tmp_path / "at.json", LIMIT).read_text(encoding="utf-8"))["n"] == 10 ** (LIMIT - 1)
