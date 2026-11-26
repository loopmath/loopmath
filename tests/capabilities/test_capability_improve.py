"""Let a loop improve a configuration: propose edits, run them, keep the ones that help, go on from there."""

import re
import socket
import subprocess

import numpy as np
import pytest
from capability_ways import SEEDS, Loop, at_most, tasks, verdict

from loopmath import cmd
from loopmath.contracts import LOG_SCHEMA, answers, builders, pipeline
from loopmath.contracts.builders import Arm, Plan, Truth

EDITS = {f"e{i}": ["on"] for i in range(1, 7)}
OFF = dict.fromkeys(EDITS, "off")
TASKS = 12


def arm(parts, helps, base=False):
    return Arm(0.4 + sum(0.15 for e in helps if parts.get(e) == "on"), 1.0, parts, base=base)


def lap(app, number, parts, helps, seed, runs=8 * TASKS):
    """One lap: define it on what was kept so far, join what is proposed, run it to its end, act, and give what is kept
    now."""
    shifts = tasks(TASKS, seed=seed)
    loop = Loop(app, Truth({"base": arm(parts, helps, True)}, shifts), Plan(id=f"lap-{number}", budget={"runs": runs}),
                seed + 1000 * number)
    seen = pipeline.look(app, loop.plan.id)
    report = app.describer.describe(seen.experiment, seen.engine, seen.state)
    for i, one in enumerate(app.generator.propose(seen.experiment, report, {"parts": EDITS, "count": 6})):
        loop.truth = builders.with_arm(loop.truth, one.name, **vars(arm(one.parts, helps)))
        loop.put([{"schema": LOG_SCHEMA, "kind": "experiment", "event": "candidate", "id": f"{loop.plan.id}-{i}",
                   "experiment": loop.plan.id, "candidate": {"name": one.name, "parts": dict(one.parts)},
                   "at": loop.at()}])
    answer = loop.go()
    assert loop.made <= runs
    if verdict(answer) != "adopt":
        return parts, answer
    loop.put([answers.act_line("adopt", answer, by="ana", at=loop.at(), now=answer["as_of"])])
    return dict(loop.truth.arms[answer["stop"]["candidate"]].parts), answer


@pytest.mark.capability(stage=3, station="generate, decide-many, engine-parts, describe-full")
def test_14_three_laps_keep_the_edits_that_help(make_app):
    both, wrong = 0, dict.fromkeys(EDITS, 0)
    for seed in range(SEEDS):
        parts = dict(OFF)
        app = make_app()
        for number in (1, 2, 3):
            # In E25, at the table line of 0.9964, 36 of 50 seeds kept both edits at 96 runs per lap and
            # 41 of 50 did so at 120. No seed kept a neutral edit at either budget.
            parts, _ = lap(app, number, parts, ("e2", "e5"), seed, runs=120)
        on = {e for e, value in parts.items() if value == "on"}
        both += on >= {"e2", "e5"}
        for edit in on - {"e2", "e5"}:
            wrong[edit] += 1
    assert both >= 0.8 * SEEDS
    assert max(wrong.values()) <= at_most(0.05, SEEDS), wrong


@pytest.mark.capability(stage=3, station="generate, decide-many, errors")
def test_15_a_lap_that_finds_nothing_ends_by_its_budget_and_keeps_the_base(make_app):
    kept = 0
    for seed in range(20):
        parts, answer = lap(make_app(), 1, dict(OFF), (), seed)
        assert answer["action"] == "stop" and answer["stop"]["grounds"]
        kept += parts == OFF
    assert kept >= 20 - at_most(0.05, 20)


def refuse(*_, **__):
    raise AssertionError("nothing may be called to write this text")


@pytest.mark.capability(stage=3, station="describe-full, engine-parts")
def test_16_the_text_for_a_proposer_holds_every_effect_and_its_range(make_app, monkeypatch, capsys):
    truth = Truth({"base": arm(OFF, ("e2", "e5"), True),
                   **{e: arm({**OFF, e: "on"}, ("e2", "e5")) for e in EDITS}}, tasks(TASKS))
    app = make_app()
    assert builders.build_log(truth, Plan(blocks=2), 5).put(app.log).ok
    report = pipeline.describe_answer(app, "exp-1")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)
    assert cmd.main(["describe", "--experiment", "exp-1", "--for", "proposer"], app=app) == 0
    said = capsys.readouterr().out.splitlines()
    assert {p["part"] for p in report["parts"]} == set(EDITS)
    for effect in report["parts"]:
        shown = [np.array([float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", line)]) for line in said
                 if effect["part"] in line and str(effect["value"]) in line]
        assert any(all(len(numbers) and np.abs(numbers - effect[m]).min() < 0.006 for m in ("effect", "lo", "hi"))
                   for numbers in shown), effect
