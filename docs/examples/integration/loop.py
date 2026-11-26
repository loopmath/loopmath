"""The loop round the made-up runner (docs/integration.md): ask what to run, run it, record it, ask again.

    python loop.py EXPERIMENT RESULTS_DIR

It goes on until loopmath answers stop or wait. Stop it at any point and start it again: what it needs is in the
log, a run that is recorded is not handed out again, and a run that ended but was not recorded yet is read from
its saved result, not made again. It runs `loopmath` from your PATH; set LOOPMATH to run
another, such as "python -m loopmath.cmd".
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import adapter
import runner

LOOPMATH = shlex.split(os.environ.get("LOOPMATH", "loopmath"))


def loopmath(*args: str, lines: str | None = None) -> str:
    """One loopmath command, with lines on its standard input. Any exit but 0 stops the loop."""
    done = subprocess.run([*LOOPMATH, *args], input=lines, capture_output=True, text=True)
    if done.returncode != 0:
        sys.exit(f"loopmath {' '.join(args)}: exit {done.returncode}\n{done.stderr}")
    return done.stdout


def result_of(run: dict, results: Path) -> dict:
    """The result of a handed out run: the one saved before a restart, else a new run."""
    saved = results / f"{run['id']}.json"
    return json.loads((saved if saved.exists() else runner.launch(run, results)).read_text(encoding="utf-8"))


def main(experiment: str, results: str) -> dict:
    while True:
        answer = json.loads(loopmath("next", "--experiment", experiment, "--json"))
        if answer["action"] != "run":
            stop = answer["stop"] or {}
            said = f"{stop['verdict']} {stop['candidate'] or ''}".strip() if stop else answer["wait"]["reason"]
            print(f"{answer['action']}: {said}")
            return answer
        rows = [adapter.to_row(result_of(run, Path(results))) for run in answer["runs"]]
        lines = "".join(json.dumps(row) + "\n" for row in rows)
        print(f"ran {len(rows)}: {loopmath('record', 'add', '-', lines=lines).splitlines()[0]}")


if __name__ == "__main__":
    Path(sys.argv[2]).mkdir(parents=True, exist_ok=True)
    main(sys.argv[1], sys.argv[2])
