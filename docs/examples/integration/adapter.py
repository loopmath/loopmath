"""The adapter: one row for each run of the made-up runner (docs/integration.md).

    python adapter.py RESULTS_DIR

It prints the rows as JSON lines, for `loopmath record add -`. Yours is this file with your runner's field names.
Recording the same rows again changes nothing, so it can run as often as you like.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def to_row(result: dict) -> dict:
    """The row of one result file. The members that say which run it was are copied from the ticket."""
    ticket, finished = result["ticket"], result["state"] == "finished"
    row = {"schema": "loopmath.harness-runs/0.1", "id": ticket["id"]}
    row.update({key: ticket[key] for key in ("experiment", "task_id", "arm", "pair", "chosen")})
    if ticket["replaces"] is not None:  # this run takes the place of one that failed
        row["replaces"] = ticket["replaces"]
    row["status"] = "done" if finished else "failed"  # a crash gave no result
    if finished:  # the score: the share of the task's tests that pass
        tests = result["tests"]
        row["outcome"] = {"score": round(tests["passed"] / tests["total"], 4), "scale": "fraction"}
    row["cost"] = {"usd": result["spend_usd"]}  # null when the dollars are not known, never 0
    row["started_at"], row["ended_at"] = result["began"], result["ended"]
    return row


def main(results: str) -> None:
    for path in sorted(Path(results).glob("*.json")):
        print(json.dumps(to_row(json.loads(path.read_text(encoding="utf-8")))))


if __name__ == "__main__":
    main(sys.argv[1])
