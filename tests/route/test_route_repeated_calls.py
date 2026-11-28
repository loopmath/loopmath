"""Route picks on fresh copies of the kit's f21 repeat-call scenario."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from route_helpers import Shell

from loopmath.app import build
from loopmath.belief import fit
from loopmath.contracts import pipeline, prices
from loopmath.contracts.builders import define_line
from loopmath.contracts.experiment import read
from loopmath.contracts.lines import new_id
from loopmath.contracts.project import project_run
from loopmath.contracts.state import overview
from loopmath.engines import main_fit
from loopmath.harness_runs.ocp import to_ocp
from loopmath.types import ScoreTarget


FIXTURE = Path(__file__).parent / "fixtures" / "repeated_calls"
TWO_RUNS = {"run_b19205f4c9f8", "run_e17e4df57118"}
AUX = {"name": "aux", "scale": "fraction", "better": "higher"}
RUNTIME = {"name": "runtime_s", "scale": "linear", "better": "lower", "range": [0, 1000]}


def evidence():
    return [json.loads(line) for line in (FIXTURE / "evidence.jsonl").read_text().splitlines()]


def application(home, lines, *, rename=False, score=None, judge="j2", attachment=None):
    app = build(home=home)
    data = (FIXTURE / "experiment.json").read_bytes()
    if score is not None:
        given = json.loads(data)["flow"]["ext"]["dev.loopmath.experiment"]["input"]
        given["scoring"].append(score)
        given["judges"].append({"id": judge, "by": "model", "score": score["name"]})
        define, data = define_line(given, at=lines[0]["at"])
        lines = [define, *lines[1:]]
    experiment = read(json.loads(data))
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
        if attachment and "arm" in line:
            doc = attachment(line, original["id"], experiment)
            if doc is not None:
                doc["run"]["id"] = line["id"]
                line["document"] = {"sha256": app.log.attach(json.dumps(doc).encode())}
        rows.append(line)
    report = app.log.append(rows)
    assert report.ok, report.to_dict()
    return app


def pick(app, capsys, *args):
    return Shell(app, capsys).json("route", "pick", "--type", "feature", "--repo", "example/shop", *args)


def gathered(app):
    pipeline.refresh(app)
    return main_fit.gather(app, overview(app.store), {}, prices.load(app.prices))


@pytest.mark.parametrize("aux", ["none", "two", "all"])
def test_route_pick_is_the_same_after_renaming_runs_with_simultaneous_calls(tmp_path, capsys, aux):
    lines = evidence()
    if aux != "none":
        lines += [{**s, "judge": "j2", "name": "aux"} for s in lines if s.get("name") == "quality"
                  and (aux == "all" or s["run"] in TWO_RUNS)]
    score = None if aux == "none" else AUX
    original = application(tmp_path / "original", lines, score=score)
    renamed = application(tmp_path / "renamed", lines, rename=True, score=score)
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


def single_calls():
    lines = [line for line in evidence() if line.get("call", "1") == "1"]
    for line in lines:
        if line.get("run") in {"run_b19205f4c9f8", "run_081026a0ee6b"}:
            line["value"] = 0.25
    assert len(lines) == 75
    return lines


def test_p70_route_keeps_arm_order_on_unambiguous_scores(tmp_path, capsys):
    app = application(tmp_path / "home", single_calls())
    chosen = pick(app, capsys, "--goal", "p70")
    assert chosen["goal"]["config"] == "cfg_3ca639a9d689"
    assert app.live_belief().state.meta["seed_key"] == "3b8c68e3a761f615afe3f0f423e28d0163d738f502cd070e270f5f2709eea8f2"


def test_attached_auxiliary_acceptance_uses_the_pooled_calls(tmp_path, capsys):
    def attach(row, original_id, experiment):
        if original_id in TWO_RUNS:
            doc = to_ocp(row)
            doc["run"]["acceptance_rule"] = {"name": "aux_minimum", "definition": "aux at least 0.15", "requires": [],
                                            "score": {**AUX, "target": 0.15}}
            return doc

    lines = evidence()
    lines += [{**s, "name": "aux", "judge": "j2"} for s in lines if s.get("name") == "quality" and s["run"] in TWO_RUNS]
    apps = [application(tmp_path / str(rename), lines, rename=rename, score=AUX, attachment=attach)
            for rename in (False, True)]
    results = [pick(app, capsys)["default_pick"]["config"] for app in apps]
    assert results == ["cfg_fd659995a01c"] * 2
    assert apps[0].live_belief().state.meta["seed_key"] == apps[1].live_belief().state.meta["seed_key"]
    for app in apps:
        _, held = main_fit._read(app, full=False)  # recover the fit's rows from its cache
        head = fit.collect_rows(held.documents, quality=held.quality)[0]["success"]
        observed = dict(zip(head.runs, head.y))
        for _, doc in held.documents:
            run = doc["run"]
            if run["acceptance_rule"]["name"] == "aux_minimum":
                calls = [s["value"] for s in run["signals"] if s["name"] == "aux"]
                assert observed[run["id"]] == (sum(calls) / len(calls) >= 0.15)


@pytest.mark.parametrize("source", ["ci", "judge"])
def test_measured_runtime_keeps_its_native_fit_and_route(tmp_path, capsys, source):
    lines = single_calls()
    readings = {s["run"]: s for s in lines if s.get("name") == "quality"}

    def attach(row, original_id, experiment):
        if original_id in readings and source == "ci":
            doc = project_run(row, experiment, (), None)
            doc["run"]["signals"] = [{"kind": "score", "name": "runtime_s", "id": "clock", "scale": "linear",
                                      "better": "lower", "unit": "s", "tier": "verified", "observed_at": readings[original_id]["at"],
                                      "source": {"kind": "ci", "ref": "clock"}, "value": runtime(row)}]
            return doc

    def runtime(row):
        return 300 if row["arm"] == "old" else 450

    for row in list(lines):
        if row.get("id") in readings:
            row["task"] = {"type": "feature", "repo": "example/shop"}
            if source == "judge":
                lines.append({**readings[row["id"]], **RUNTIME, "judge": "clock", "value": runtime(row)})
    app = application(tmp_path / "home", lines, score=RUNTIME, judge="clock", attachment=attach)
    answer = pick(app, capsys, "--target", "runtime_s<=200")
    state = app.live_belief().state
    assert state.meta["scores"].get("runtime_s") == {"scale": "linear", "better": "lower",
                                                    "unit": "s" if source == "ci" else None}
    assert state.meta["heads"]["score:runtime_s"]["n_runs"] == 32
    assert state.meta["seed_key"] == "c11836dd1fd60abab9d77b552c983ad83e11dc3dffca12987ec98601a3011d93"
    assert answer["default_pick"]["config"] == "cfg_cd4f1202a323"
    assert answer["choices"][0]["chance"]["mean"] == 0.125028


def test_pooled_seconds_keep_required_verdicts_events_and_other_measurements(tmp_path):
    lines = single_calls()
    primary = next(s for s in lines if s.get("name") == "quality")
    lines += [{**primary, **RUNTIME, "judge": "clock", "call": call, "value": seconds}
              for call, seconds in (("1", 200), ("2", 500))]
    held = gathered(application(tmp_path / "home", lines, score=RUNTIME, judge="clock"))
    _, doc = next(d for d in held.documents if d[1]["run"]["ext"]["dev.loopmath.log"]["run"] == primary["run"])
    run = doc["run"]
    quality = held.quality[run["id"]]._replace(accepted=True)
    parsed = main_fit.parsed_of(doc, None)
    rule = replace(parsed.rule, requires=("tests",), score=ScoreTarget("runtime_s", 400, "lower"))
    parsed = replace(parsed, rule=rule)
    signal = {"observed_at": primary["at"], "tier": "verified", "source": {"kind": "ci"}}
    memory = {**signal, "kind": "score", "name": "memory", "value": 128, "unit": "MiB"}
    passed = {**signal, "kind": "verdict", "name": "tests", "value": "pass"}
    revert = {**signal, "kind": "event", "name": "revert"}
    now = main_fit.newest([doc])
    for checks, success in [([], None), ([passed], 1), ([{**passed, "value": "fail"}], 0), ([passed, revert], 0)]:
        measured = {**doc, "run": {**run, "signals": [*run["signals"], memory, *checks]}}
        read = fit.with_quality(measured, parsed, quality, now=now)
        assert read.evidence.scores["runtime_s"] == pytest.approx(350)
        assert read.evidence.scores["memory"] == 128 and read.score_meta["memory"]["unit"] == "MiB"
        assert read.evidence.z == success
