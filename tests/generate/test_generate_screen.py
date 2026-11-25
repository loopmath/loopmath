"""The screen: the balance of the fold over design, what it leaves out, and what it does with a small count."""

import json
from pathlib import Path

import numpy as np
import pytest

from loopmath.contracts.experiment import Candidate, Experiment, Goal
from loopmath.generate import Edits, Screen
from loopmath.ocp.canonical import flow_digest
from loopmath.screen import design

ROOT = Path(__file__).resolve().parents[2]
FLOW = json.loads((ROOT / "examples/flows/lit-brief/flow.ocp.json").read_text(encoding="utf-8"))


def an_experiment(*more, parts=None, seed=0):
    """An experiment with a base of these parts, and more candidates."""
    held = (Candidate("old", dict(parts or {}), base=True), *more)
    return Experiment(id="exp-1", digest="sha256:0", tasks=("t1",), held_back=(), candidates=held,
                      goal=Goal(kind="best_under_cost", score="quality", base="old"), scoring=(), judges=(), budget={},
                      acceptance_rule={}, seed=seed)


def switches(n):
    return {"parts": {f"e{i}": ["on"] for i in range(1, n + 1)}}


def off(n):
    return {f"e{i}": "off" for i in range(1, n + 1)}


def rows(candidates, edits):
    """A row for each candidate, with 1 for an edit that is on and -1 for one that is off."""
    return np.array([[1 if c.parts.get(f"e{i}") == "on" else -1 for i in range(1, edits + 1)] for c in candidates])


def design_of(candidates, edits):
    """The rows of the candidates, and that of the base when the candidate with every edit on is among them."""
    got = rows(candidates, edits)
    return np.vstack([got, np.full(edits, -1)]) if (got == 1).all(axis=1).any() else got


# The balance.


@pytest.mark.parametrize("seed", [0, 1, 7])
@pytest.mark.parametrize("edits", [1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 15, 16, 23, 24, 31, 33, 63])
def test_every_edit_is_on_in_half_of_the_candidates_and_leans_on_no_other(edits, seed):
    found = an_experiment(parts=off(edits), seed=seed)
    got = Screen().proposal(found, {}, switches(edits))
    assert got.warnings == [] and not any(c.parts == off(edits) for c in got.candidates)
    whole = design_of(got.candidates, edits)
    n = len(whole)
    assert (whole.sum(axis=0) == 0).all(), "an edit is not on in half"
    assert (whole.T @ whole == n * np.eye(edits, dtype=int)).all(), "an edit leans on another"
    assert len({tuple(row) for row in whole}) == n
    assert {tuple(row) for row in whole} == {tuple(-row) for row in whole}, "a candidate has no mirror"


@pytest.mark.parametrize("edits", [5, 11, 31])
def test_a_candidate_has_about_half_of_the_edits_on(edits):
    got = Screen().propose(an_experiment(parts=off(edits)), {}, switches(edits))
    share = (design_of(got, edits) > 0).mean(axis=1)
    assert share.mean() == 0.5 and np.median(np.abs(share - 0.5)) < 0.2


def test_the_rows_are_those_of_the_carried_design():
    got = Screen().propose(an_experiment(parts=off(5)), {}, {**switches(5), "seed": 3})
    carried = {tuple(sign * x) for x in design.fold_over(5, 8, 3) for sign in (1, -1)}
    assert {tuple(row) for row in rows(got, 5)} | {(-1,) * 5} == carried | {(-1,) * 5}


def test_the_seed_picks_the_design():
    def made(seed=None, of=0):
        given = {} if seed is None else {"seed": seed}
        return [c.parts for c in Screen().propose(an_experiment(parts=off(9), seed=of), {}, {**switches(9), **given})]

    assert made(1) == made(1) != made(2)
    assert made(of=5) == made(5) and made(of=-5) == made(5)
    with pytest.raises(ValueError, match="seed"):
        made(-1)
    with pytest.raises(ValueError, match="seed"):
        made(True)


def test_candidates_that_are_there_count_as_part_of_the_design():
    found = an_experiment(parts=off(3))
    whole = Screen().propose(found, {}, switches(3))
    assert len(whole) == 7  # with the base every mix of three edits
    joined = an_experiment(*(Candidate(c.name, c.parts, joined=True) for c in whole[:3]), parts=off(3))
    rest = Screen().propose(joined, {}, switches(3))
    assert {c.name for c in rest} == {c.name for c in whole[3:]}
    assert (rows([*joined.candidates, *rest], 3).sum(axis=0) == 0).all()


# A small count.


def test_a_small_count_gives_a_smaller_balanced_design_and_says_so():
    found = an_experiment(parts=off(9))
    whole = Screen().proposal(found, {}, switches(9))
    got = Screen().proposal(found, {}, {**switches(9), "count": 13})
    assert [w["code"] for w in got.warnings] == ["screen_leans"]
    assert got.warnings[0]["pairs"] == 6 and 0 < len(got.candidates) <= 12
    needed = got.warnings[0]["needed"]
    assert needed == len(whole.candidates)
    assert Screen().proposal(found, {}, {**switches(9), "count": needed}).candidates == whole.candidates
    assert Screen().proposal(found, {}, {**switches(9), "count": needed}).warnings == []
    assert (design_of(got.candidates, 9).sum(axis=0) == 0).all()


@pytest.mark.parametrize("count", [1, 2, 3])
def test_a_count_that_is_too_small_gives_nothing_and_says_so(count):
    got = Screen().proposal(an_experiment(parts=off(9)), {}, {**switches(9), "count": count})
    assert got.candidates == [] and [w["code"] for w in got.warnings] == ["screen_too_small"]


# What is left out.


def test_a_part_has_one_value_beside_that_of_the_base():
    got = Screen().proposal(an_experiment(parts={"tool": "t1"}), {},
                            {"parts": {"tool": ["t1", "t2", "t3"], "model": ["m1"]}})
    assert {c.parts["tool"] for c in got.candidates} == {"t1", "t2"}
    assert [(w["code"], w["edit"]) for w in got.warnings] == [("edit_not_screened", "tool=t3")]
    assert "tool=t2" in got.warnings[0]["why"]


def test_nothing_to_switch():
    got = Screen().proposal(an_experiment(parts={"tool": "t1"}), {}, {"parts": {"tool": ["t1"]}})
    assert got.candidates == [] and got.warnings == []


def test_more_edits_than_the_largest_design_takes():
    got = Screen().proposal(an_experiment(parts=off(65)), {}, switches(65))
    assert [w["edit"] for w in got.warnings] == ["e64=on", "e65=on"]
    assert all(c.parts["e64"] == "off" for c in got.candidates) and len(got.candidates) >= 126


def a_flow(**allow):
    """A copy of the example's flow document that allows these edits."""
    doc = json.loads(json.dumps(FLOW))
    doc["flow"]["allow"] = allow
    doc["flow"]["digest"] = flow_digest(doc["flow"])
    return doc


def test_the_allowed_edits_of_a_flow_are_switched():
    got = Screen().proposal(an_experiment(), {}, {"flow": FLOW})
    left = {w["edit"]: w["why"] for w in got.warnings}
    assert set(left) == {"extract-claude-haiku-5-5", "budget-3", "merge-extract-synthesize"}
    assert "the same part" in left["budget-3"] and "do not go together" in left["merge-extract-synthesize"]
    parts = {p for c in got.candidates for p in c.parts}
    assert parts == {"extract.model", "synthesize.effort", "critic.drop", "scout.width", "control.budget"}
    assert all(3 <= len(c.parts) <= 5 or len(c.parts) <= 2 for c in got.candidates)


@pytest.mark.parametrize("allow, left", [
    ({"pieces": {"critic": {"efforts": ["low"], "drop": True}}}, "drop-critic"),
    ({"pieces": {"critic": {"drop": True}}, "checks": {"remove": ["critic"]}}, "check-remove-critic"),
    ({"pieces": {"scout": {"efforts": ["low"]}, "critic": {"efforts": ["low"]}}}, None)])
def test_of_two_edits_that_do_not_go_together_the_first_stays(allow, left):
    flow = a_flow(**allow)
    flow["flow"]["acceptance_rule"].pop("requires")
    flow["flow"]["digest"] = flow_digest(flow["flow"])
    got = Screen().proposal(an_experiment(), {}, {"flow": flow})
    assert [w["edit"] for w in got.warnings] == ([] if left is None else [left])


def workflows(doc, candidates):
    """The workflow of each candidate, after the allowed edits that its parts name."""
    from loopmath.flows import edits as carried
    from loopmath.flows.records import Flow
    from loopmath.generate.edits import part_of

    flow = Flow.from_document(doc)
    arms, excluded = carried.candidates(flow)
    step = {json.dumps(part_of(edit)): edit for edit in [*(e.edit for e in excluded), *(arm.edits[0] for arm in arms)]}
    out = []
    for one in candidates:
        cfg = flow.configuration
        held = {json.dumps([part, value]) for part, value in one.parts.items()}
        on = [edit for key, edit in step.items() if key in held]  # in the order of the flow's list
        for s in sorted(on, key=lambda s: s.kind == "drop"):
            cfg = carried.apply(cfg, s, flow)
        assert [f for f in carried.validate(cfg) if f.level == "error"] == [], one.name
        out.append(cfg)
    return out


def test_every_mix_of_the_switched_edits_is_a_good_workflow():
    got = Screen().propose(an_experiment(), {}, {"flow": FLOW})
    assert len({cfg["id"] for cfg in workflows(FLOW, got)}) == len(got)


def on_rows(candidates, labels):
    """A row for each candidate by its name, with the base's row when the one with every edit on is among them."""
    made = [[1 if label in one.name.split("+") else -1 for label in labels] for one in candidates]
    return np.array([*made, [-1] * len(labels)] if [1] * len(labels) in made else made)


DROPS = [f"drop-{piece}" for piece in ("scout", "extract", "synthesize", "critic")]


def a_flow_that_may_drop_every_piece():
    doc = a_flow(pieces={label.removeprefix("drop-"): {"drop": True} for label in DROPS})
    doc["flow"]["acceptance_rule"]["requires"] = []
    doc["flow"]["digest"] = flow_digest(doc["flow"])
    return doc


@pytest.mark.parametrize("seed", range(6))
def test_an_edit_that_breaks_a_whole_arm_is_left_out_and_the_mirrors_stay(seed):
    """Each two of the four drops go together, and all four leave no piece. Most designs have an arm with all four on;
    that of seed 3 has only arms with one or three on, so nothing is left out of it."""
    doc = a_flow_that_may_drop_every_piece()
    got = Screen().proposal(an_experiment(), {}, {"flow": doc, "seed": seed})
    labels = DROPS[:3] if got.warnings else DROPS
    for said in got.warnings:
        assert (said["code"], said["edit"]) == ("edit_not_screened", DROPS[3])
        assert all(label in said["why"] for label in DROPS[:3]) and "E010" in said["why"]
    assert all(cfg["workflow"]["pieces"] for cfg in workflows(doc, got.candidates))
    whole = on_rows(got.candidates, labels)
    assert len(whole) == 8 and (whole.T @ whole == 8 * np.eye(len(labels), dtype=int)).all()
    assert (whole.sum(axis=0) == 0).all() and {tuple(row) for row in whole} == {tuple(-row) for row in whole}


def test_the_design_with_every_piece_dropped_is_made_again():
    got = Screen().proposal(an_experiment(), {}, {"flow": a_flow_that_may_drop_every_piece(), "seed": 0})
    assert [w["edit"] for w in got.warnings] == [DROPS[3]] and len(got.candidates) == 7


@pytest.mark.parametrize("stated", [DROPS[:1], DROPS[3:], DROPS[1:3], DROPS])
def test_a_stated_part_that_is_an_allowed_edit_is_checked_as_one(shell, stated):
    doc = a_flow_that_may_drop_every_piece()
    pieces = [label.removeprefix("drop-") for label in stated]
    shell.define(("old", {}))
    parts = [word for piece in pieces for word in ("--part", f"{piece}.drop", "true")]
    got = shell.json("generate", "screen", "--flow", shell.file(doc), "--seed", "0", *parts, "--add")
    found = shell.experiment().candidates
    assert len(found) == 8 and [c.name for c in found[1:]] == [c["name"] for c in got["candidates"]]
    assert all(cfg["workflow"]["pieces"] for cfg in workflows(doc, found))
    [said] = got["warnings"]
    kept = {part for c in found for part in c.parts}
    assert said["code"] == "edit_not_screened" and "E010" in said["why"] and len(kept) == 3
    assert {f"{piece}.drop" for piece in pieces[:3]} <= kept, "the first that is stated stays"
    assert all(sum(part in c.parts for c in found) == 4 for part in kept), "an edit is not on in half"


def test_a_stated_part_that_is_an_allowed_edit_goes_with_the_others_two_by_two():
    select = {"harness": "api", "model": {"id": "claude-haiku-5-5"}}
    doc = a_flow(pieces={"extract": {"widths": [2], "select": select, "drop": True}, "scout": {"efforts": ["low"]}})
    doc["flow"]["acceptance_rule"]["requires"] = []
    doc["flow"]["digest"] = flow_digest(doc["flow"])
    got = Screen().proposal(an_experiment(), {}, {"flow": doc, "parts": {"extract.drop": [True], "mine": ["x"]}})
    assert [w["edit"] for w in got.warnings] == ["extract-width-2"]
    assert {part for c in got.candidates for part in c.parts} == {"extract.drop", "mine", "scout.effort"}


def test_the_order_in_which_parts_are_stated_does_not_change_the_workflows():
    """Edits are applied in the order of the flow's list: a merge after a width at one of its pieces. The other way
    round there would be no such piece."""
    merges = FLOW["flow"]["allow"]["merges"]
    select = {"harness": "api", "model": {"id": "claude-haiku-5-5"}}
    doc = a_flow(pieces={"synthesize": {"widths": [2], "select": select}}, merges=merges)
    parts = {"merge.extract+synthesize": [True], "synthesize.width": [2]}
    got = [Screen().proposal(an_experiment(), {}, {"flow": doc, **more})
           for more in ({}, {"parts": parts}, {"parts": dict(reversed(parts.items()))})]
    assert [made.warnings for made in got] == [[], [], []]
    assert all({json.dumps(c.parts, sort_keys=True) for c in made.candidates}
               == {json.dumps(c.parts, sort_keys=True) for c in got[0].candidates} for made in got)
    assert len(workflows(doc, got[1].candidates)) == 3


@pytest.mark.parametrize("way", [Edits, Screen])
def test_a_stated_part_that_is_an_allowed_edit_that_cannot_be_tried_is_left_out(way):
    """The check after extract is required, and goes when the piece is dropped."""
    doc = a_flow(pieces={"extract": {"drop": True}, "critic": {"drop": True}})
    doc["flow"]["acceptance_rule"]["requires"] = ["claims-check"]
    doc["flow"]["digest"] = flow_digest(doc["flow"])
    got = way().proposal(an_experiment(), {}, {"flow": doc, "parts": {"extract.drop": [True], "mine": ["x"]}})
    assert [(w["code"], w["edit"]) for w in got.warnings] == [("edit_not_allowed", "extract.drop=true")]
    assert {part for c in got.candidates for part in c.parts} == {"critic.drop", "mine"}


def test_whole_arms_are_checked_when_the_count_is_small_too():
    doc = a_flow_that_may_drop_every_piece()
    for seed in range(20):
        got = Screen().proposal(an_experiment(), {}, {"flow": doc, "seed": seed, "count": 5})
        assert got.candidates and len(got.candidates) <= 5
        assert all(cfg["workflow"]["pieces"] for cfg in workflows(doc, got.candidates))


def test_an_edit_at_a_piece_does_not_go_with_dropping_the_piece():
    """A width puts a referee behind its piece, and the referee would stay when the piece is dropped."""
    select = {"harness": "api", "model": {"id": "claude-haiku-5-5"}}
    doc = a_flow(pieces={"extract": {"widths": [2], "select": select, "drop": True}})
    doc["flow"]["acceptance_rule"]["requires"] = []
    doc["flow"]["digest"] = flow_digest(doc["flow"])
    got = Screen().proposal(an_experiment(), {}, {"flow": doc})
    assert [w["edit"] for w in got.warnings] == ["drop-extract"] and "do not go together" in got.warnings[0]["why"]


# The candidates tell the edits apart.


def test_the_main_effects_are_the_effects_of_the_edits():
    """The mean of the candidates with an edit on, less that of those with it off, is the edit's effect, though two of
    the edits work on each other: the fold over keeps that out."""
    effect = np.array([0.3, -0.2, 0.1, 0.0, 0.05, 0.0])
    whole = design_of(Screen().propose(an_experiment(parts=off(6)), {}, switches(6)), 6)
    y = 0.5 + whole @ effect / 2 + 0.07 * whole[:, 0] * whole[:, 1]
    for i in range(6):
        assert y[whole[:, i] > 0].mean() - y[whole[:, i] < 0].mean() == pytest.approx(effect[i], abs=1e-12)
