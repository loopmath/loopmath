"""Made up logs for the tests of the main belief."""

import gzip
import json
from datetime import datetime, timezone

from loopmath.app import build
from loopmath.belief import rules
from loopmath.contracts import builders, lines, pipeline
from loopmath.contracts.canon import canonical
from loopmath.contracts.state import run_rows
from loopmath.contracts.testing import a_truth
from loopmath.engines.main import MainEngine
from loopmath.log import FolderLog
from loopmath.logstore import LogStore
from loopmath.share import export, import_

AT = "2026-11-20T00:00:00+00:00"


class Imported:
    """A `PriorSource` that gives the runs of the shared priors whose lines hold, each with its source."""

    def __init__(self, log, home=None):  # the application gives a prior source the log and the root folder
        self.log = log

    def statements(self, experiment):
        return []

    def documents(self, experiment=None):
        held = {}
        for line in lines.resolve(self.log.read(("experiment",))).setup:
            if line["event"] == "prior_import":
                held[line["id"]] = line
            elif line["event"] == "prior_remove":
                held.pop(line["target"], None)
        out = []
        for line in held.values():
            given = json.loads(gzip.decompress(self.log.attached(line["document"]["sha256"])))
            assert import_.check_share(given) == []
            org = import_.org_node(given["org_hash"])
            for doc in given["runs"]:
                doc["run"]["task"]["org"] = doc["run"]["ext"][import_.EXT_KEY]["source"] = org
                out.append((org, doc))
        return out


def a_home(folder, home="home", logs=(), **use):
    """An application on a folder, with the real log and store."""
    return build({"log": FolderLog, "store": LogStore, **use}, home=folder / home, logs=logs)


def put(app, truth=None, seed=0, late=True, **plan):
    """Put a made up experiment in the log of an application, and refresh it."""
    made = builders.build_log(truth or a_truth(), builders.Plan(**plan), seed)
    report = made.put(app.log)
    assert report.ok, report.to_dict()
    pipeline.refresh(app)
    return made


def rows_of(truth=None, seed=0, **plan):
    """The experiment, the design and the rows of a truth, by the fakes of the other stations."""
    app = build()
    put(app, truth, seed, **plan)
    seen = pipeline.look(app, "exp-1")
    return seen.experiment, seen.design, run_rows(seen.state, seen.scores, seen.design, seen.experiment)


def engine_of(truth=None, seed=0, **plan):
    """The engine of a truth, with its rows."""
    experiment, design, rows = rows_of(truth, seed, **plan)
    engine = MainEngine(experiment, design)
    engine.add(rows)
    return engine


def a_run(n, task="x1", accepted=True, model="made-up-1", usd=0.5, **more):
    """A run of no experiment."""
    return {"schema": "loopmath.harness-runs/0.1", "id": f"run_own{n}", "task_id": task, "agent": "a-tool",
            "model": model, "effort": "high", "started_at": f"2026-10-{n + 1:02d}T00:00:00+00:00",
            "ended_at": f"2026-10-{n + 1:02d}T00:10:00+00:00", "cost": {"usd": usd}, "outcome": {"accepted": accepted},
            **more}


def attached_run(app, doc):
    """The line of a run whose document is attached to the log."""
    run = doc["run"]
    run = {**run, "ext": {k: v for k, v in run["ext"].items() if not k.startswith("dev.loopmath.")}}
    return {"schema": "loopmath.harness-runs/0.1", "id": run["id"], "task_id": run["task"]["id"],
            "started_at": run["started_at"], "ended_at": run["ended_at"],
            "document": {"sha256": app.log.attach(canonical({**doc, "run": run}).encode())}}


def add(app, *rows):
    """Put lines in the log and refresh."""
    report = app.log.append(list(rows))
    assert report.ok, report.to_dict()
    pipeline.refresh(app)


def is_run(line):
    return "arm" in line and "task_id" in line


def in_the_log(lines, files, change=lambda app, line: line):
    """An application whose log holds some lines of what was built, each changed."""
    app = build()
    for _, data in sorted(files.items()):
        app.log.attach(data)
    add(app, *(made for line in lines if (made := change(app, line)) is not None))
    return app


def a_share(rows, salt=b"s" * 32):
    """The bytes of a file in which some other organization shares its runs."""
    app = build()
    add(app, *rows)
    held, left = export.build_share(app.store.runs(None), salt=salt, org=None, evidence_fn=rules.evidence, since=None,
                                    now=datetime(2026, 11, 1, tzinfo=timezone.utc))
    assert not left
    return gzip.compress(json.dumps(held).encode(), mtime=0)


def import_line(sha, ident="imp-1", at=AT):
    return {"schema": "loopmath.log/0.1", "kind": "experiment", "event": "prior_import", "id": ident, "at": at,
            "experiment": None, "document": {"sha256": sha, "name": "share.json.gz"}}


def remove_line(target="imp-1", ident="rem-1", at="2026-11-21T00:00:00+00:00"):
    return {"schema": "loopmath.log/0.1", "kind": "experiment", "event": "prior_remove", "id": ident, "at": at,
            "experiment": None, "target": target}
