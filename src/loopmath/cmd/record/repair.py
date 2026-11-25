"""`record repair`: cut a torn last line of this machine's file, and say what was cut."""

from __future__ import annotations

from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    group.command("repair", run, "cut a torn last line of this machine's file, and say what was cut")


def run(args: Any, app: Any) -> int:
    """Repair this machine's file. A file of another writer is left to its writer."""
    from ..common import Stop, emit

    try:
        names = app.log.repair()
    except OSError as exc:
        raise Stop(f"the log cannot be repaired: {exc}") from None
    cuts = getattr(app.log, "cuts", {})  # what was cut off, from a log that says it
    cut = [{"file": name, "text": cuts[name].decode("utf-8", "backslashreplace") if name in cuts else None}
           for name in names]
    left = [w["file"] for w in app.log.diagnostics() if w["code"] == "torn_line"]
    text = [f"cut   {c['file']}" + (f": {c['text']}" if c["text"] is not None else "") for c in cut]
    text += [f"left  {name}: its last line is torn too, and it is another writer's file" for name in left]
    emit(args, {"schema": "loopmath.record_repair/1", "cut": cut, "left": left},
         "\n".join(text) or "nothing to cut")
    return 0
