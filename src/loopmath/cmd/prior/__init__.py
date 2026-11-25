"""The commands of `loopmath prior`."""

from __future__ import annotations

from typing import Any, Callable

TRIES = 10  # how often lines are made again when the log moved while they were made


def put(app: Any, make: Callable[[], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Append the lines that `make` gives on a store that was refreshed. They rest on what the log says, so they are made
    again when the log moved in between. Gives the lines that were written; none when there is nothing to write."""
    from ...contracts import pipeline
    from ...output import EXIT_LOCKED
    from ..common import Stop

    for _ in range(TRIES):
        pipeline.refresh(app)
        lines = make()
        if not lines:
            return []
        report = app.log.append(lines, expect=app.store.as_of["log"])
        if report.moved:
            continue
        if not report.ok:
            raise Stop("; ".join(i.reason for i in report.items if i.reason))
        return lines
    raise Stop(f"the log moved {TRIES} times while the lines were made, so nothing was written", EXIT_LOCKED, "try again")


def number(option: str, text: str) -> int | float:
    """The number an option gives."""
    from ...contracts.values import is_number
    from ...ocp import finite
    from ..common import Stop

    try:
        value = finite.loads(text)
    except (ValueError, RecursionError):
        value = None
    if not is_number(value):
        raise Stop(f"{option}: {text!r} is not a number")
    return value


def words(option: str, text: str | None) -> str | None:
    """The text an option gives, of one line and of characters that a file can hold."""
    from ...contracts.values import is_name
    from ..common import Stop

    if text is not None and (not is_name(text, 1000) or any("\ud800" <= c <= "\udfff" for c in text)):
        raise Stop(f"{option}: a text of one line is required")
    return text
