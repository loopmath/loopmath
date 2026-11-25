"""Shared priors: a file of another organization's runs comes in by a line and goes out by a line, and our own runs go
into such a file. What a file may hold, and what of a run may leave, is today's `loopmath.share`."""

from __future__ import annotations

import datetime as dt
import functools
from pathlib import Path
from typing import Any, Iterable

from ..contracts import LOG_SCHEMA
from ..contracts.lines import Line, line_order, new_id
from ..share import export, import_ as share
from .source import in_force, setup, share_of

ORG = share.ORG_PREFIX


class BadShare(ValueError):
    """A file that is no shared prior. `problems` says why, and never quotes the file: it may hold private text."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = problems


class Later(ValueError):
    """The line to remove has a time after now, so a removal of now would not reach it."""


def read(data: bytes) -> dict[str, Any]:
    """The share a file holds, checked. Raises BadShare."""
    held = share_of(data)
    if isinstance(held, str):
        raise BadShare([held])
    return held


def import_line(log: Any, sha: str, at: str) -> tuple[Line, bool]:
    """The line that imports an attached file for every experiment, and whether it is new."""
    for line in in_force(log).values():
        if line["event"] == "prior_import" and line.get("experiment") is None and line["document"]["sha256"] == sha:
            return line, False
    line = {"schema": LOG_SCHEMA, "kind": "experiment", "event": "prior_import", "experiment": None,
            "document": {"sha256": sha}, "at": at}
    return {**line, "id": new_id("p_", line)}, True


def named(log: Any, name: str) -> tuple[list[Line], list[Line]]:
    """The prior lines a name stands for: a line's id, or `shared:` and an organization, with or without `shared:`. Those
    that hold, and those that were removed."""
    held, every = in_force(log), [x for x in setup(log) if x["event"] in ("prior", "prior_import")]
    meant = [x for x in every if x["id"] == name]
    if not meant:
        org = share.org_node(name.removeprefix(ORG))
        meant = [x for x in every if x["event"] == "prior_import" and source(log, x) == org]
    return [x for x in meant if x["id"] in held], [x for x in meant if x["id"] not in held]


def source(log: Any, line: Line) -> str | None:
    """The organization of an import line, as `shared:` and its hash. None when its file is no share."""
    data = log.attached(line["document"]["sha256"])
    held = share_of(data) if data is not None else ""
    return None if isinstance(held, str) else share.org_node(held["org_hash"])


def remove_line(target: Line, at: str) -> Line:
    """The line that removes a prior. It names the experiment the prior names, or none. Raises Later."""
    line = {"schema": LOG_SCHEMA, "kind": "experiment", "event": "prior_remove", "experiment": target.get("experiment"),
            "target": target["id"], "at": at}
    line["id"] = new_id("p_", line)
    if line_order(line) < line_order(target):
        raise Later(f"line {target['id']!r} has a time after now, {target['at']}")
    return line


def ours(held: dict[str, Any], documents: Iterable[dict[str, Any]], home: Path | None) -> bool:
    """Whether a share holds runs of this root folder: it is of our organization, or one of its runs is one of these by
    the id our salt gives it. The salt stays when the organization is set or renamed. Nothing is made, and before the
    first export there is no salt and nothing is ours."""
    if home is None or not export.salt_path(home).is_file():
        return False
    try:
        salt, org = export.load_salt(home), export.store_org(home)
    except (OSError, ValueError):
        return False
    if held["org_hash"] == export.org_hash(salt, org):
        return True
    known = {export.hashed(salt, "run", doc["run"]["id"]) for doc in documents}
    return any(doc["run"]["id"] in known for doc in held["runs"])


def share_out(documents: Iterable[dict[str, Any]], home: Path, since: dt.datetime | None,
              now: dt.datetime) -> tuple[dict[str, Any], dict[str, int]]:
    """Our own runs as a share, and the runs left out, counted by why. An outcome is read with the configured
    confidence of its tier, as everywhere."""
    from ..belief import outcome, rules
    from ..store.config import Config

    config = Config.load(home / "config.toml")
    q_by_tier = {tier: config.q_for_tier(tier) for tier in outcome.TIER_Q}
    evidence = functools.partial(rules.evidence, q_by_tier=q_by_tier)
    return export.build_share(documents, salt=export.load_salt(home), org=export.store_org(home), evidence_fn=evidence,
                              since=since, now=now)
