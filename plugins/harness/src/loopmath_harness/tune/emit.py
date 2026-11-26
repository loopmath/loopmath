"""The result object a harness command prints under --json: one object, with `ok` (review round 1)."""

from __future__ import annotations

from loopmath.output import emit_json as _emit_json


def emit_json(schema: str, payload: dict, ok: bool = True) -> None:
    """Print one object. `ok` is the payload's own when it has one, else `ok`: a verb whose outcome is an exit code
    passes whether it is 0."""
    _emit_json(schema, payload if "ok" in payload else {"ok": ok, **payload})
