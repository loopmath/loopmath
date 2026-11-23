"""The adapter: one row of the run log for each finished run of the made-up runner (docs/integration.md).

    python adapter.py RESULTS_DIR runs.jsonl

Yours is this file with your runner's field names. Run it as often as you like: a run that is already in the
log is skipped, so each run is one row. The rule numbers are the guide's.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from loopmath import harness_runs

NS = "org.example.runner"  # your own reverse-domain name: where fields loopmath does not read are kept
JUDGES = ("judge_a", "judge_b")  # the judges every scored run needs


def to_row(result: dict) -> dict:
    config, state, spend = result["config"], result["state"], result["spend"]
    # rule 6: a failure the config caused scores the floor from every judge
    judges = dict.fromkeys(JUDGES, 0.0) if state == "out_of_turns" else result["judges"]
    outcome = None  # rule 6: an outage stays unscored
    if judges:  # rule 4: one score, each judge's beside it, and no score until every judge has scored
        scores = {judge: judges.get(judge) for judge in JUDGES}  # a judge that sent nothing gave no score
        scored = None not in scores.values()
        outcome = {"name": "judge", "score": round(sum(scores.values()) / len(JUDGES), 4) if scored else None,
                   "judge": "mean of judge_a and judge_b", "scale": "fraction", "scores": scores}
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()  # rule 5: all of it
    return harness_runs.row(
        result["job"], id=result["run"], experiment=result["batch"], arm=config["name"],
        pair=f"{result['job']}#{result['repeat']}", status="done" if state == "finished" else "failed",
        harness={"schema": "loopmath.harness/0.1", "digest": f"sha256:{digest}", "source": "example-runner",
                 "factors": []},
        agent="example-runner", model=config["model"], outcome=outcome,
        cost={"usd": spend["usd"]} if spend["complete"] else {"complete": False, "partial_usd": spend["usd"]},  # rule 2
        started_at=result["began"], ended_at=result["ended"], tool={"name": "example-runner", "run_id": result["run"]},
        ext={NS: {"state": state, "judges_usd": result["judges_usd"]}})  # rule 3: the judges are test equipment


def main(results: str, log: str) -> None:
    with harness_runs.locked(log) as rows:  # rule 1: a run is one row, written once
        seen = {harness_runs.row_id(row) for row in rows.read()}
        for path in sorted(Path(results).glob("*.json")):
            row = to_row(json.loads(path.read_text(encoding="utf-8")))
            if harness_runs.row_id(row) not in seen:
                seen.add(harness_runs.row_id(row))
                rows.append(row)


if __name__ == "__main__":
    main(*sys.argv[1:])
