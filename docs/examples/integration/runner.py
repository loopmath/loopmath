"""A made-up agent runner that stands in for yours (docs/integration.md).

    python runner.py CONFIG tasks.jsonl RESULTS_DIR [--repeats N]

It runs no agent and calls no model. A "run" is a result file whose scores, cost and failures come from a
hash of the seed, the batch, the task, the config and the repeat, so the example gives the same files on every
machine.
The file is in this runner's own words (job, state, spend), not loopmath's: adapter.py turns it into a row.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

# One made-up world. In this one the example's 16 runs hold one of each kind an adapter must get right: a crash,
# a run out of turns, a lost usage record and a judge that gave no score. Another seed gives other runs.
SEED = 143
# Config as data: everything that changes what a run does. The adapter's digest covers all of it.
CONFIGS = {
    "base": {"name": "base", "model": "example-model-1", "prompt": "plain", "tools": ["search"],
             "max_turns": 12, "build": "r41"},
    "cand": {"name": "cand", "model": "example-model-1", "prompt": "plan-first", "tools": ["search", "calculator"],
             "max_turns": 12, "build": "r41"},
}
SKILL = {"base": 0.55, "cand": 0.72}  # how well each made-up config does on a task of middling difficulty
PRICE = {"base": 0.12, "cand": 0.15}  # its typical dollars per run
JUDGES = ("judge_a", "judge_b")
DAY = datetime(2026, 1, 15, 9, 0, tzinfo=timezone.utc)


def _draw(*key: object) -> float:
    """A made-up number in [0, 1), fixed by the seed and the key."""
    digest = hashlib.sha256("/".join(map(str, (SEED, *key))).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2 ** 64


def run_id(batch: str, job: str, config: str, repeat: int) -> str:
    """One id for one run: a hash of the batch and the run's place in it. The same run launched again keeps its
    id, two batches never share one, and the id is safe as a file name whatever a job is called."""
    key = json.dumps([batch, job, config, repeat])
    return "run-" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def launch(job: str, config: str, repeat: int, results: Path, batch: str = "example-1") -> Path:
    """Run one job under one config and wait until it has ended: the one call a loop needs from a runner.
    Returns the result file, written once, at the end."""
    run = run_id(batch, job, config, repeat)
    state = ("crashed" if _draw("crash", run) < 0.06 else           # an outage: nothing the config did
             "out_of_turns" if _draw("turns", run) < 0.08 else      # the config used up its allowance
             "finished")
    scores: dict[str, float | None] = {}
    if state == "finished":
        level = SKILL[config] + 0.3 * (0.5 - _draw("hard", job))    # a task is as hard for both configs
        scores = {judge: round(min(1.0, max(0.0, level + 0.2 * (_draw(judge, run) - 0.5))), 2) for judge in JUDGES}
        if _draw("silent", run) < 0.06:
            scores["judge_b"] = None                                # this judge gave no score
    slot = int(_draw("when", batch, job, repeat) * 8 * 3600)   # one time slot for a job's repeat: the two configs'
    began = DAY + timedelta(seconds=slot + int(_draw("lag", run) * 300))  # runs of it start within five minutes
    ended = began + timedelta(seconds=60 + int(_draw("long", run) * 240))
    spend = round(PRICE[config] * (0.7 + 0.6 * _draw("cost", run)), 4)
    result = {
        "run": run, "batch": batch, "job": job, "repeat": repeat, "config": CONFIGS[config], "state": state,
        "began": began.isoformat(), "ended": ended.isoformat(),
        # a crash, or a resume that lost a usage record, leaves a part of the spend, not its total
        "spend": {"usd": spend, "complete": state != "crashed" and _draw("usage", run) >= 0.06},
        "judges": scores, "judges_usd": round(0.01 * len(scores), 4),
    }
    path = Path(results) / f"{run}.json"
    path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run every task under one config, N times each.")
    parser.add_argument("config", choices=sorted(CONFIGS))
    parser.add_argument("tasks", help="JSON lines, each an object with an id")
    parser.add_argument("results", help="the folder the result files go to")
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args(argv)
    Path(args.results).mkdir(parents=True, exist_ok=True)
    lines = Path(args.tasks).read_text(encoding="utf-8").splitlines()
    jobs = [json.loads(line)["id"] for line in lines if line.strip()]
    for repeat in range(1, args.repeats + 1):
        for job in jobs:
            print(launch(job, args.config, repeat, Path(args.results)))


if __name__ == "__main__":
    main()
