"""The blocks that were begun are the same whatever the runs are called (plan 02, section 6.3, check 9).

The rest of a block that was begun is handed out with how the block was chosen, `by` and `p`, read from a run of it.
That was the first run in the order of the ids. A runner copies `chosen` from the answer, so the runs of one block
agree; where they do not, as after a play was killed and started again or a line was written by hand, the ids chose
whether the rest went out by plan or as a draw, and at which chance. Now what the runs say chooses (`how_chosen`)."""

import pytest
from decide_ways import Loop

from loopmath.contracts import builders
from loopmath.contracts.canon import canonical
from loopmath.decide import Policy
from loopmath.decide.strategy import PLAN, Begun, Block, Seen, how_chosen

DRAW = {"by": "draw", "p": 0.25, "predicted": 0.6}


def five():
    arms = {f"c{i}": builders.Arm(0.7 if i == 3 else 0.5, 1.0, {"prompt": f"v{i}"}, base=i == 0) for i in range(5)}
    return builders.Truth(arms, builders.task_shifts([f"t{i:02d}" for i in range(8)], 0.1, 0))


def begun_with(names, said):
    """A loop where the first two runs of the first block were written under some ids, each saying how it was chosen,
    and every `chosen` names its run. Returns the blocks that were begun and the next answer."""
    one = Loop(five(), builders.Plan(budget={"runs": 120}), policy=Policy)
    first = one.ask()["runs"]
    assert len(first) == 5 and first[0]["chosen"]["block"]["pairs"] == ["t03#1"]
    one.make([{**run, "id": name, "chosen": {**run["chosen"], **how, "origin_id": name}}
              for run, name, how in zip(first, names, said)])
    seen = one.look()
    return Seen(seen.experiment, seen.engine, seen.state).blocks, one.ask(again=False)


def plain(answer):
    """An answer less what names the state of the log it answers, whose bytes hold the ids (D9)."""
    return {k: v for k, v in answer.items() if k not in ("as_of", "id")}


@pytest.mark.parametrize("said, want", [((PLAN, DRAW), ("draw", 0.25)),
                                        (({**DRAW, "p": 0.0125}, DRAW), ("draw", 0.0125))])
def test_two_runs_of_a_block_that_say_other_things_give_one_answer_under_any_ids(said, want):
    ids = (("run_x1", "run_x2"), ("run_x2", "run_x1"))
    (blocks, answer), (again, other) = (begun_with(names, said) for names in ids)
    assert blocks == again and [(b.by, b.p) for b in blocks] == [want]
    assert canonical(plain(answer)) == canonical(plain(other))
    assert [(r["arm"], r["chosen"]["by"], r["chosen"]["p"]) for r in answer["runs"]] == \
        [(arm, *want) for arm in ("c2", "c3", "c4")]


def test_what_runs_say_is_ordered_draw_first_then_by_chance():
    block = Block(("a", "b"), ("t1#1",))
    found = [Begun(block, 0, by, p) for by, p in (("plan", None), ("draw", 0.5), ("draw", None), ("draw", 0.1),
                                                   ("person", None))]
    assert [(b.by, b.p) for b in sorted(found, key=how_chosen)] == \
        [("draw", 0.1), ("draw", 0.5), ("draw", None), ("person", None), ("plan", None)]
    assert how_chosen(Begun(block, 0, "draw", 1)) < how_chosen(Begun(block, 0, "draw", 1.0))  # one order, by the text
