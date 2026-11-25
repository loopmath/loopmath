"""`record check`: what is wrong in the log, and what waits. It changes nothing."""

from __future__ import annotations

from typing import Any, Mapping


def add(group: Any) -> None:
    """Add the command."""
    group.command("check", run, "say what is wrong in the log and what waits, and change nothing")


def run(args: Any, app: Any) -> int:
    """Check the log. Exit 1 when anything was found."""
    from ...log.check import check
    from ...output import EXIT_OK, EXIT_USER
    from ..common import emit

    found = check(app.log)
    emit(args, found, _text(found))
    return EXIT_OK if found["ok"] else EXIT_USER


def _text(found: Mapping[str, Any]) -> str:
    out = [f"lines     {', '.join(f'{kind} {n}' for kind, n in found['lines'].items() if n) or 'none'}"]
    out += [f"file      {file['name']}: {file['lines']}" for file in found["files"]]
    out += [f"{says}{found[name]}" for name, says in (("duplicates", "repeated  "), ("unknown_members", "unknown   "))
            if found[name]]
    out.append(f"problems  {len(found['problems']) or 'none'}")
    for problem in found["problems"]:
        out += [f"  {problem['code']}: {problem['text']}", f"    {problem['hint']}"]
    return "\n".join(out)
