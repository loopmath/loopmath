"""What the tests of `route` share: a shell over `cmd.main`, an application on a temp home, and the designed runs of the
benchmark journey put into its log as run lines with their documents.

The designed runs are the ones `tests/scenarios/test_designed_import.py` builds (that file pins the old commands and
leaves in wave C): gpt-5.6-sol and gpt-5.6-luna through codex at efforts low to max, solo runs, a planner with 3
workers and 3 workers with no selector, 8 configurations on two tasks of one (type, repo), made-up numbers.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from loopmath import cmd
from loopmath.workflows.ids import config_id_ocp

REPO = "example/bench"
TARGET = "heldout_perf>=2400"
SHIPPED_SOURCE = "rq1"
SOL, LUNA = "gpt-5.6-sol", "gpt-5.6-luna"
EFFORTS = ("low", "medium", "high", "xhigh", "max")
TASKS = (("bench/t1", "t1"), ("bench/t2", "t2"))
# (arm, shape, {piece: (model, effort)}, heldout_perf on each task, dollars per attempt)
ARMS = [(f"sol-{e}", "solo", {"implement": (SOL, e)}, (2150 + 90 * i, 2050 + 100 * i), 2.0 + 2.5 * i)
        for i, e in enumerate(EFFORTS)]
ARMS += [("luna-high", "solo", {"implement": (LUNA, "high")}, (2000, 1900), 0.8),
         ("plan-3", "plan_3", {"plan": (SOL, "max"), "work": (LUNA, "high")}, (2600, 2450), 1.2),
         ("best-of-3", "best_of_3", {"implement": (SOL, "xhigh")}, (2550, 2500), 6.0)]
ROW_SCHEMA = "loopmath.harness-runs/0.1"


class Shell:
    """Runs commands in this process on one application and reads what they print."""

    def __init__(self, app: Any, capsys: Any):
        self.app, self.capsys = app, capsys
        self.err = ""

    def __call__(self, *argv: Any, code: int = 0) -> str:
        self.capsys.readouterr()
        try:
            got = cmd.main([str(a) for a in argv], self.app)
        except SystemExit as exc:
            got = exc.code
        out = self.capsys.readouterr()
        assert got == code, (argv, got, out.out, out.err)
        self.err = out.err
        return out.out

    def json(self, *argv: Any, code: int = 0) -> dict[str, Any]:
        return json.loads(self(*argv, "--json", code=code))


def lines(app: Any, kind: str | None = None) -> list[dict[str, Any]]:
    """The lines of the log, of one kind or all."""
    return [dict(x) for x in app.log.read(None if kind is None else [kind])]


def put_docs(app: Any, docs: list[dict[str, Any]]) -> None:
    """Each document attached to the log, with its run line."""
    rows = []
    for doc in docs:
        sha = app.log.attach(json.dumps(doc, sort_keys=True).encode("utf-8"))
        run = doc["run"]
        rows.append({"schema": ROW_SCHEMA, "id": run["id"], "task_id": run["task"]["id"], "status": "done",
                     "started_at": run["started_at"], "ended_at": run["ended_at"], "document": {"sha256": sha}})
    report = app.log.append(rows)
    assert report.ok, [(i.id, i.reason) for i in report.items]


def _piece(pid: str, role: str, width: int = 1) -> dict:
    return {"id": pid, "role": role, "width": width}


def _workflow(shape: str) -> dict:
    control = {"gates": [], "repair": {}, "budget": 1, "rescue": {"kind": "none"}}
    issue_diff = [{"id": "issue", "kind": "issue"}, {"id": "diff", "kind": "diff"}]
    if shape == "solo":
        return {"id": "solo", "version": 1, "title": "Solo", "pieces": [_piece("implement", "implementer")],
                "artifacts": issue_diff, "edges": [["issue", "implement"], ["implement", "diff"]], "control": control}
    if shape == "best_of_3":  # three workers, no selector piece
        return {"id": "best_of_n", "version": 1, "title": "Best of 3, no selector",
                "pieces": [_piece("implement", "implementer", 3)], "artifacts": issue_diff,
                "edges": [["issue", "implement"], ["implement", "diff"]], "control": control}
    return {"id": "plan_implement", "version": 1, "title": "Planner and 3 workers",
            "pieces": [_piece("plan", "planner"), _piece("work", "worker", 3)],
            "artifacts": [{"id": "issue", "kind": "issue"}, {"id": "plan_doc", "kind": "plan"},
                          {"id": "diff", "kind": "diff"}],
            "edges": [["issue", "plan"], ["plan", "plan_doc"], ["plan_doc", "work"], ["work", "diff"]],
            "control": control}


def configuration(shape: str, settings: dict) -> dict:
    workflow = _workflow(shape)
    ocp_settings = {piece: {"harness": "codex", "model": {"raw": model, "id": model}, "effort": effort,
                            "context_policy": "fresh", "options": {}} for piece, (model, effort) in settings.items()}
    return {"id": config_id_ocp(workflow, ocp_settings), "workflow": workflow, "settings": ocp_settings,
            "source": "designed"}


def designed_doc(arm: str, shape: str, settings: dict, perf: int, usd: float, task: tuple[str, str],
                 started: datetime) -> dict:
    subtype, name = task
    config = configuration(shape, settings)
    run_id = f"run_scenario-{name}-{arm}"
    start, end = started.isoformat(timespec="seconds"), (started + timedelta(minutes=50)).isoformat(timespec="seconds")
    attempts = [{"id": f"{p['id']}-{k + 1}.a1", "node": p["id"], "n": k + 1, "harness": "codex",
                 "model": {"raw": settings[p["id"]][0], "id": settings[p["id"]][0], "provider": "openai"},
                 "effort": settings[p["id"]][1], "status": "done", "started_at": start, "ended_at": end,
                 "vertex": p["id"], "round": 1, "outcome": {"result": "done", "evidence": "verified"},
                 "cost": {"input_tokens": 100000, "cached_input_tokens": 900000, "output_tokens": 40000,
                          "reasoning_tokens": 15000, "usd": usd, "basis": "measured"}}
                for p in config["workflow"]["pieces"] for k in range(p["width"])]
    judge = {"kind": "judge", "ref": "bench"}
    signals = [{"id": f"sig_{run_id}_perf", "kind": "score", "name": "heldout_perf", "value": perf, "observed_at": end,
                "source": judge, "tier": "verified", "unit": "perf", "better": "higher", "target": 2400.0,
                "scale": "linear"},
               {"id": f"sig_{run_id}_accepted", "kind": "verdict", "name": "accepted",
                "value": "pass" if perf >= 2400 else "fail", "observed_at": end, "source": judge, "tier": "verified"}]
    return {
        "ocp": "0.3",
        "producer": {"name": "scenario-bench", "version": "1", "emitted_at": end,
                     "capabilities": {"task": True, "configuration": True, "signals": True, "slate": False,
                                      "receipt": False}},
        "privacy": {"profile": "metadata_only"},
        "run": {"id": run_id, "started_at": start, "ended_at": end,
                "task": {"id": f"{REPO}/{name}", "type": "feature", "subtype": subtype, "repo": REPO,
                         "features": {"lang": "cpp"}, "source": {"kind": SHIPPED_SOURCE, "ref": "synthetic scenario"},
                         "labeled_by": {"how": "orchestrator", "tier": "verified"}},
                "configuration": config,
                "provenance": {"kind": "designed", "chooser": "planner"},
                "acceptance_rule": {"name": TARGET, "definition": "held-out performance is at least 2400",
                                    "requires": [], "score": {"name": "heldout_perf", "target": 2400.0,
                                                              "better": "higher", "scale": "linear"}},
                "signals": signals},
        "nodes": [{"id": p["id"], "kind": "plan" if p["role"] == "planner" else "impl", "state": "done",
                   "vertex": p["id"]} for p in config["workflow"]["pieces"]],
        "edges": [], "attempts": attempts, "artifacts": [], "events": [],
    }


def designed_docs() -> list[dict]:
    """The 16 designed run documents, ended in the last two days."""
    now = datetime.now().astimezone()
    return [designed_doc(arm, shape, settings, perfs[t], usd, task, now - timedelta(hours=40 - 2 * i - 20 * t))
            for t, task in enumerate(TASKS) for i, (arm, shape, settings, perfs, usd) in enumerate(ARMS)]


def designed_app(home: Path, use: dict | None = None) -> Any:
    """An application on `home` whose log holds the designed runs."""
    from loopmath.app import build

    app = build(use or {}, home=home)
    put_docs(app, designed_docs())
    return app
