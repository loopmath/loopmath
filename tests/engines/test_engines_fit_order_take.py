"""The same evidence hands out the same work, whatever its runs are called (plan 02, section 6.3, check 9).

`data/take7` is a play of the kit as it stood before its seventh take: cost per accepted, four candidates with shared
parts, a stated prior, every score late, 24 scored runs. The same play killed and started again held the same runs under
other ids (`restart-ids.json`, from the run of each candidate, task and pair). There the search's two best tasks were
1e-12 apart in gain per dollar, and a fit in the order of the ids handed out t8 with the first ids and t1 with the
second. Here the log, and so the state the policy reads, stays the same, and only the ids of the runs the engine is
given change: the take must not."""

import json
import shutil
from dataclasses import replace
from pathlib import Path

from loopmath import app
from loopmath.contracts import pipeline

DATA = Path(__file__).parent / "data" / "take7"
REAL = dict(app.REAL)  # the real stations, as this module is read: this folder's tests run with none by default


def taken(application, experiment, names):
    """The candidate, task and pair of each run the policy hands out, with the engine given the runs under `names`."""
    table = pipeline.refresh(application)
    seen = pipeline.look_at(application, application.store.experiment(experiment), table)
    engine = application.engine(seen.experiment, seen.design, pipeline.stated(application, seen.experiment), table)
    engine.add([replace(row, run=names.get(row.run, row.run)) for row in seen.state.rows])
    answer = application.policy.next(seen.experiment, engine, seen.state)
    return len(seen.state.rows), [(run["arm"], run["task_id"], run.get("pair")) for run in answer["runs"]]


def test_the_runs_before_take_7_under_the_ids_of_a_restart_get_the_same_take(tmp_path):
    shutil.copytree(DATA / "log", tmp_path / "log")
    lines = [json.loads(line) for line in (tmp_path / "log" / "machine-a.jsonl").read_text().splitlines()]
    experiment = next(line["experiment"] for line in lines if line.get("kind") == "experiment")
    restart = json.loads((DATA / "restart-ids.json").read_text())
    application = app.build(use=REAL, home=tmp_path / "home", logs=[tmp_path / "log"])
    first, again = (taken(application, experiment, names) for names in ({}, restart))
    assert first[0] == again[0] == len(restart) == 24
    assert first[1] and {pair for *_, pair in first[1]} == {first[1][0][2]}
    assert again[1] == first[1]
