"""What `self skill` says of what `skill.install` did."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from ..skill import install

PAYLOAD = "loopmath.skill/3"
WOULD = {"created": "to write", "updated": "to update", "replaced": "to replace", "appended": "to add",
         "removed": "to remove", "unchanged": "unchanged", "kept": "kept"}  # what a dry run says of an action


def apply(verb: str, target: str, scope: str, folder: str | None, dry_run: bool = False) -> dict[str, Any]:
    """Install or take away the skill. Raises ValueError and OSError."""
    if folder and scope != "project":
        raise ValueError("--dir is the project folder for --scope project")
    cwd = Path(folder).expanduser().resolve() if folder else None
    more = {"dry_run": dry_run} if verb == "install" else {}
    return {"schema": PAYLOAD, "verb": verb, "results": getattr(install, verb)(target, scope, cwd=cwd, **more)}


def text(done: Mapping[str, Any]) -> str:
    """What was done, for people."""
    results: Sequence[Mapping[str, Any]] = done["results"]
    out = []
    if any(r.get("dry_run") for r in results):
        out.append("dry run: nothing written. loopmath self skill install (same options, without --dry-run) would do "
                   "this:")
    for result in results:
        out += _one(done["verb"], result)
    return "\n".join(out)


def _one(verb: str, r: Mapping[str, Any]) -> list[str]:
    def said(action: str) -> str:
        return WOULD.get(action, action) if r.get("dry_run") else action

    head = f"{r['target']} {r['scope']}{' (AGENTS.md block)' if r['method'] == 'agents_block' else ''}"
    [skill] = r["skills"]
    if verb == "uninstall" and skill["action"] == "absent" and not r["removed"]:
        return [f"{head}: not installed in {r['root']}, nothing to remove"]
    out = [f"{head}:"]
    if skill["action"] != "absent":
        out.append(f"  {said(skill['action'])} {skill['path']}, the loopmath skill")
    if r.get("dry_run") and r.get("manifest_action"):
        out.append(f"  {said(r['manifest_action'])} {r['manifest']}, the list of the files install wrote")
    out += [f"  {said('removed')} {e['path']}" for e in r["removed"]]
    block, where = r.get("block"), r.get("block_file") or r.get("agents_md")
    if block == "removed":
        out.append(f"  {said('removed')} the loopmath block from {where}")
    elif block and block != "absent":
        out.append(f"  AGENTS.md block {said(block)} in {where}")
    return out + [f"  note: {note}" for note in r.get("notes") or []]
