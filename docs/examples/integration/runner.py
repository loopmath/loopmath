"""A made-up agent runner that stands in for yours (docs/integration.md).

    python runner.py TICKET RESULTS_DIR

It runs no agent and calls no model. A run is a result file whose tests, cost and failures come from a hash of
the seed and the run's id, so the example gives the same files on every machine. The ticket is one run that
`loopmath next` handed out, as JSON; the runner keeps it in the result, untouched, so that the adapter can say
which run this was. The file is in this runner's own words (job, state, tests, spend), not loopmath's:
adapter.py turns it into a row.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

# One made-up world. In this one the example holds a crash, which loopmath hands out again, and a run whose usage
# record was lost, so its dollars are not known. Another seed gives other runs.
SEED = 11
SKILL = {"plain": 0.55, "plan-first": 0.72}  # the share of tests each prompt passes on a task of middling difficulty
PRICE = {"plain": 0.12, "plan-first": 0.15}  # its typical dollars per run
DAY = datetime(2026, 11, 2, 9, 0, tzinfo=timezone.utc)
TASKS = Path(__file__).with_name("tasks.jsonl")


def _draw(*key: object) -> float:
    """A made-up number in [0, 1), fixed by the seed and the key."""
    digest = hashlib.sha256("/".join(map(str, (SEED, *key))).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2 ** 64


def tests_of(task: str) -> int:
    """How many tests the task has, from this runner's own task file."""
    lines = TASKS.read_text(encoding="utf-8").splitlines()
    return next(json.loads(line)["tests"] for line in lines if line.strip() and json.loads(line)["id"] == task)


def launch(ticket: dict, results: Path) -> Path:
    """Make one run and wait until it has ended: the one call a loop needs from a runner. Returns the result file."""
    job, task, prompt = ticket["id"], ticket["task_id"], ticket["parts"]["prompt"]
    state = "crashed" if _draw("crash", job) < 0.05 else "finished"
    total = tests_of(task)
    level = SKILL[prompt] + 0.3 * (0.5 - _draw("hard", task))  # a task is as hard for both prompts
    passed = round(total * min(1.0, max(0.0, level + 0.25 * (_draw("luck", job) - 0.5))))
    began = DAY + timedelta(seconds=int(_draw("when", job) * 8 * 3600))
    ended = began + timedelta(seconds=60 + int(_draw("long", job) * 240))
    lost = _draw("usage", job) < 0.04  # the usage record of this run was lost
    result = {
        "job": job, "ticket": ticket, "task": task, "settings": ticket["parts"], "state": state,
        "tests": {"passed": passed if state == "finished" else None, "total": total},
        "spend_usd": None if lost else round(PRICE[prompt] * (0.7 + 0.6 * _draw("cost", job)), 4),
        "began": began.isoformat(), "ended": ended.isoformat(),
    }
    path = Path(results) / f"{job}.json"
    part = path.with_suffix(".part")  # written whole, then renamed, so a saved result is never half a file
    part.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return part.replace(path)


if __name__ == "__main__":
    Path(sys.argv[2]).mkdir(parents=True, exist_ok=True)
    print(launch(json.loads(sys.argv[1]), Path(sys.argv[2])))
