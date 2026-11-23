"""The loop round the made-up runner (docs/integration.md): ask what to run, run it, log it, ask again.

    python loop.py tasks.jsonl RESULTS_DIR LOG

It compares the configs base and cand until loopmath says adopt, reject or hold. Stop it at any point and start
it again: a run whose row is in the log is not launched a second time.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import adapter
import runner
from loopmath import harness_runs
from loopmath.integrations.runner import ask, read_tasks


def main(tasks: str, results: str, log: str, experiment: str = "example-2") -> dict:
    Path(results).mkdir(parents=True, exist_ok=True)
    Path(log).touch()
    while True:
        answer = ask(harness_runs.read(log), read_tasks(tasks), "base", "cand", experiment=experiment,
                     veto=adapter.JUDGES)
        if answer["action"] != "run":
            print(f"{answer['action']}, after {answer['pairs']['complete']} pairs")
            return answer
        print("run:", ", ".join(f"{run['arm']} on {run['pair']}" for run in answer["runs"]))
        for run in answer["runs"]:
            repeat = int(run["pair"].rsplit("#", 1)[1])  # this runner counts repeats, and the adapter writes the key
            result = runner.launch(run["task_id"], run["arm"], repeat, Path(results), batch=experiment)
            harness_runs.append(log, adapter.to_row(json.loads(result.read_text(encoding="utf-8"))))


if __name__ == "__main__":
    main(*sys.argv[1:])
