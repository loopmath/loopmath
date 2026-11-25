"""What `self status` says: what the root folder, the log and the store hold."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..contracts import prices as price_tables
from ..contracts.lines import KINDS
from ..contracts.state import overview

PAYLOAD = "loopmath.status/1"


def report(home: Path | None, folders: Sequence[Path], log: Any, store: Any, prices: Any,
           update: Mapping[str, Any] | None) -> dict[str, Any]:
    """The state, on a store that was refreshed with the table of `prices`. `update` is what is known of a newer
    version."""
    snapshot, held = log.snapshot(), overview(store)
    table = price_tables.load(prices)
    listed = []
    for found in held.experiments:
        state = held.states[found.id]
        listed.append({"experiment": found.id, "runs": len(state.runs), "scored": len(state.scored),
                       "waiting_for_a_score": len(state.waiting()), "not_here_yet": len(state.outstanding()),
                       "decision": state.decision["act"] if state.decision is not None else None})
    return {"schema": PAYLOAD, "home": None if home is None else str(home),
            "log": {"folders": [str(f) for f in folders], "writer": log.writer, "stamp": snapshot.stamp,
                    "lines": {kind: len(snapshot.of([kind])) for kind in KINDS}, "files": list(snapshot.files),
                    "problems": len(snapshot.problems), "waiting": len(snapshot.held)},
            "store": {"as_of": dict(held.as_of), "runs": len(store.runs(None)),
                      "not_used": [dict(w) for w in store.report()]},
            "experiments": listed, "runs_of_no_experiment": len(held.others),
            "spent": {"runs_usd": held.spent.runs_usd, "judging_usd": held.spent.judging_usd,
                      "unknown": held.spent.unknown},
            "size": size(home), "prices": {"file": None if prices is None else str(prices), "as_of": table.as_of,
                                           "sha256": price_tables.digest(table)},
            "update": None if update is None else dict(update)}


def size(home: Path | None) -> dict[str, int]:
    """The bytes and the files of the root folder."""
    total = files = 0
    for folder, _, names in os.walk(home) if home is not None else ():
        for name in names:
            try:
                total += os.lstat(os.path.join(folder, name)).st_size
            except OSError:
                continue
            files += 1
    return {"bytes": total, "files": files}


def text(found: Mapping[str, Any]) -> str:
    """The state, for people."""
    log, store = found["log"], found["store"]
    lines = ", ".join(f"{n} {kind}" for kind, n in log["lines"].items() if n) or "no lines yet"
    out = [f"root folder  {found['home'] or 'none'} ({found['size']['files']} files, {found['size']['bytes']:,} bytes)",
           f"log          {lines}; this machine writes {log['writer']}.jsonl in {log['folders'][0]}"]
    out += [f"             also read: {folder}" for folder in log["folders"][1:]]
    if log["problems"]:
        out.append(f"             {log['problems']} problems, see `loopmath record check`")
    out.append(f"store        {store['runs']} runs, {len(store['not_used'])} lines not used or waiting")
    for one in found["experiments"]:
        what = [f"{one['runs']} runs", f"{one['scored']} scored"]
        what += [f"{one[m]} {said}" for m, said in (("waiting_for_a_score", "waiting for a score"),
                                                    ("not_here_yet", "handed out and not here yet")) if one[m]]
        out.append(f"experiment   {one['experiment']}: {', '.join(what)}"
                   + (f"; decided: {one['decision']}" if one["decision"] else ""))
    if found["runs_of_no_experiment"]:
        out.append(f"runs         {found['runs_of_no_experiment']} of no experiment")
    spent = found["spent"]
    out.append(f"spent        {spent['runs_usd']:g} USD on runs, {spent['judging_usd']:g} USD on judging"
               + (f", and {spent['unknown']} runs with unknown dollars" if spent["unknown"] else ""))
    out.append(f"prices       {found['prices']['file'] or 'the packaged table'}, as of {found['prices']['as_of']}")
    update = found["update"]
    if update is not None and update["available"]:
        out.append(f"update       loopmath {update['latest']} is out (you have {update['installed']}): "
                   f"{update['command']}")
    return "\n".join(out)
