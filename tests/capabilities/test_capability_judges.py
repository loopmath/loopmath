"""Build judges: what a judge says of itself reaches the decision."""

import pytest
from capability_ways import Loop, tasks

from loopmath.contracts import builders, pipeline
from loopmath.contracts.builders import Arm, Plan, Truth


@pytest.mark.capability(stage=3, station="score-tools")
def test_19_a_judge_that_is_less_sure_needs_more_runs(make_app):
    made = []
    for sd in (0.1, 0.2):
        truths = [Truth({"old": Arm(0.5, 1.0, {"prompt": "v1"}, base=True), "new": Arm(0.6, 1.0, {"prompt": "v2"})},
                        tasks(24, seed=seed), judges={"j1": builders.Reader(noise=0.1, sd=sd)}) for seed in range(20)]
        loops = [Loop(make_app(), truth, Plan(budget={"runs": 192}), seed) for seed, truth in enumerate(truths)]
        for loop in loops:
            loop.go()
        made.append(sum(loop.made for loop in loops))
    assert made[1] > 1.1 * made[0]


@pytest.mark.capability(stage=3, station="score-tools")
def test_20_two_versions_of_a_rubric_are_not_pooled_in_silence(make_app):
    truth = Truth({"old": Arm(0.4, 1.0, {"prompt": "v1"}, base=True), "new": Arm(0.5, 1.0, {"prompt": "v2"})},
                  tasks(12, sd=0.05), judges={"j1": builders.Reader(noise=0.03)})
    built = builders.build_log(truth, Plan(blocks=2), 7)
    block = {line["id"]: line["pair"].rpartition("#")[2] for line in built.lines if "arm" in line}
    later = {run for run, number in block.items() if number == "2"}
    built.lines = [line if line.get("kind") != "score" else
                   {**line, "rubric": "r@2", "value": min(1.0, round(line["value"] + 0.25, 4))}
                   if line["run"] in later else {**line, "rubric": "r@1"} for line in built.lines]
    app = make_app()
    assert built.put(app.log).ok
    answer = pipeline.next_answer(app, "exp-1")
    said = [w for w in answer["warnings"] if "rubric" in w["text"]]
    assert said and "j1" in said[0]["text"]
