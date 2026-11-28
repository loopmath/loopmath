"""A fresh route pick on the 140 evidence lines from the kit's f21 repeat-call scenario."""

import json
from pathlib import Path

from route_helpers import Shell

from loopmath.app import build
from loopmath.contracts.lines import new_id


def test_route_pick_is_the_same_after_renaming_runs_with_simultaneous_calls(tmp_path, capsys):
    fixture = Path(__file__).parent / "fixtures" / "repeated_calls"
    lines = [json.loads(line) for line in (fixture / "evidence.jsonl").read_text().splitlines()]
    runs = sorted(line["id"] for line in lines if "kind" not in line and "document" not in line)
    renamed = {run: f"run_{len(runs) - i:012x}" for i, run in enumerate(runs)}

    def pick(home, names):
        app = build(home=home)
        for attachment in ("experiment.json", "live_run.json"):
            app.log.attach((fixture / attachment).read_bytes())
        rows = []
        for original in lines:
            line = original.copy()
            for field in ("id", "run", "replaces"):
                if line.get(field) in names:
                    line[field] = names[line[field]]
            if line.get("kind") == "score":
                line["id"] = new_id("s_", line)
            rows.append(line)
        report = app.log.append(rows)
        assert report.ok, report.to_dict()
        reply = Shell(app, capsys).json("route", "pick", "--type", "feature", "--repo", "example/shop")
        return reply["default_pick"]

    assert pick(tmp_path / "original", {}) == pick(tmp_path / "renamed", renamed)
