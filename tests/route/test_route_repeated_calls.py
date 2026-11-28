"""Route picks on fresh copies of the kit's f21 repeat-call scenario."""

import json
from pathlib import Path

import pytest
from route_helpers import Shell

from loopmath.app import build
from loopmath.contracts.builders import define_line
from loopmath.contracts.lines import new_id


FIXTURE = Path(__file__).parent / "fixtures" / "repeated_calls"
TWO_RUNS = {"run_b19205f4c9f8", "run_e17e4df57118"}


def evidence():
    return [json.loads(line) for line in (FIXTURE / "evidence.jsonl").read_text().splitlines()]


def application(home, lines, *, rename=False, auxiliary=False):
    app = build(home=home)
    data = (FIXTURE / "experiment.json").read_bytes()
    if auxiliary:
        given = json.loads(data)["flow"]["ext"]["dev.loopmath.experiment"]["input"]
        given["scoring"].append({"name": "aux", "scale": "fraction", "better": "higher"})
        given["judges"].append({"id": "j2", "by": "model", "score": "aux"})
        define, data = define_line(given, at=lines[0]["at"])
        lines = [define, *lines[1:]]
    app.log.attach(data)
    app.log.attach((FIXTURE / "live_run.json").read_bytes())
    runs = sorted(line["id"] for line in lines if "kind" not in line and "document" not in line)
    names = {run: f"run_{len(runs) - i:012x}" for i, run in enumerate(runs)} if rename else {}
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
    return app


def pick(app, capsys, *args):
    return Shell(app, capsys).json("route", "pick", "--type", "feature", "--repo", "example/shop", *args)


@pytest.mark.parametrize("aux", ["none", "two", "all"])
def test_route_pick_is_the_same_after_renaming_runs_with_simultaneous_calls(tmp_path, capsys, aux):
    lines = evidence()
    if aux != "none":
        lines += [{**s, "judge": "j2", "name": "aux"} for s in lines if s.get("name") == "quality"
                  and (aux == "all" or s["run"] in TWO_RUNS)]
    original = application(tmp_path / "original", lines, auxiliary=aux != "none")
    renamed = application(tmp_path / "renamed", lines, rename=True, auxiliary=aux != "none")
    assert pick(original, capsys)["default_pick"] == pick(renamed, capsys)["default_pick"]
    first, second = (app.live_belief().state for app in (original, renamed))
    assert first.meta["seed_key"] == second.meta["seed_key"]
    assert ("score:aux" in first.heads) == (aux == "all")
    if aux == "two":
        assert first.meta["dropped"]["score aux below 3 runs"] == 2
        plain = application(tmp_path / "plain", evidence())
        assert first.meta["seed_key"] == plain.live_belief().state.meta["seed_key"]
    if aux == "all":
        scores = first.meta["heads"]
        assert scores["score:aux"]["n_runs"] == 32
        for field in ("center", "scale"):
            assert scores["score:aux"][field] == scores["score:quality"][field]
        assert (first.heads["score:aux"].mean == first.heads["score:quality"].mean).all()


def test_p70_route_keeps_arm_order_on_unambiguous_scores(tmp_path, capsys):
    lines = [line for line in evidence() if line.get("call", "1") == "1"]
    for line in lines:
        if line.get("run") in {"run_b19205f4c9f8", "run_081026a0ee6b"}:
            line["value"] = 0.25
    assert len(lines) == 75
    chosen = pick(application(tmp_path / "home", lines), capsys, "--goal", "p70")
    assert chosen["goal"]["config"] == "cfg_3ca639a9d689"
