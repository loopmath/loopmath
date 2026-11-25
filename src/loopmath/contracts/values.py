"""Small checks of a value, shared by the checks of the lines, the input and the answers."""

from __future__ import annotations

import difflib
import math
from typing import Any, Iterable, Mapping

MAX_AMOUNT = 1e15  # the largest number of dollars or minutes
MAX_ID = 200  # the longest id and name the formats take, as OCP's
WIDEST = 2 ** 53  # the widest bound of a score's range, as OCP's


def is_number(value: Any) -> bool:
    """A finite number a float can hold. True and False are not numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def is_amount(value: Any) -> bool:
    """A number that is not below 0, and not so large that a sum of some is no number."""
    return is_number(value) and 0 <= value <= MAX_AMOUNT


def is_name(value: Any, size: int = MAX_ID) -> bool:
    """A string of one line that says something, of at most `size` characters."""
    return (isinstance(value, str) and bool(value.strip()) and len(value) <= size
            and not any(c in value for c in "\n\r\t\x00"))


def is_sha256(value: Any) -> bool:
    """64 lower case hex characters."""
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def range_problem(value: Any) -> str | None:
    """Why a value is not the range of a linear score: a list of two numbers, the lower first."""
    if not isinstance(value, list) or len(value) != 2 or not all(is_number(v) for v in value):
        return "a list of two numbers"
    if any(abs(v) > WIDEST for v in value):
        return "two numbers no larger than 2**53"
    return None if value[0] < value[1] else "the lower bound first"


def near(word: str, known: Iterable[str]) -> str:
    """` (did you mean 'x'?)` when a known word is close, else nothing."""
    found = difflib.get_close_matches(str(word), sorted(known), n=1, cutoff=0.6)
    return f" (did you mean {found[0]!r}?)" if found else ""


def unknown(members: Iterable[str], known: Iterable[str]) -> list[str]:
    """The members that are not known, sorted."""
    return sorted(set(members) - set(known))


def same_json(a: Any, b: Any) -> bool:
    """Whether two JSON values are the same. `true` is not 1; 1 and 1.0 are one number."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return a.keys() == b.keys() and all(same_json(v, b[k]) for k, v in a.items())
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(map(same_json, a, b))
    return bool(a == b)
