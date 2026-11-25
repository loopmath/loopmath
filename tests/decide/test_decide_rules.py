"""Each rule of the thin policy, in the order it asks them."""

import math

import pytest
from decide_ways import Loop, blocks, keys

from loopmath.contracts import answers, builders, fakes, goals, testing
from loopmath.contracts import state as st
from loopmath.contracts.canon import canonical

TASKS = {f"t{i}": 0.0 for i in range(6)}
LONG = builders.Plan(budget={"runs": 120})
TIE = builders.with_arm(testing.a_truth(), "new", quality=0.5)
NEVER = {"min_runs": 1000}  # no candidate ever has enough runs for a verdict


def seen_looks(monkeypatch):
    """The looks that each call of the verdict got, without repeats."""
    got, real = [], goals.verdict

    def verdict(*given, **more):
        if more["looks"] not in got[-1:]:
            got.append(more["looks"])
        return real(*given, **more)

    monkeypatch.setattr(goals, "verdict", verdict)
    return got


# The row of blocks.


def test_a_batch_is_four_whole_blocks_of_tasks_shuffled_by_the_seed():
    truth = testing.a_truth(tasks=TASKS)
    first = {}
    for seed in range(6):
        found = Loop(truth, builders.Plan(budget={"runs": 120}, more={"seed": seed}))
        answer = found.ask()
        assert answer["action"] == "run"
        assert len(answer["runs"]) == 8
        assert all(sorted(arms) == ["new", "old"] for arms in blocks(answer["runs"]).values())
        names = [run["task_id"] for run in answer["runs"][::2]]
        assert len(set(names)) == 4 and all(run["pair"].endswith("#1") for run in answer["runs"])
        first[seed] = tuple(names)
    assert len(set(first.values())) > 1  # the seed moves it


def test_the_tasks_repeat_in_the_same_order():
    """With three tasks, the fourth block is the first task again; a batch holds whole blocks only."""
    found = Loop(plan=LONG)
    answer = found.ask()
    pairs = list(blocks(answer["runs"]))
    assert len(pairs) == 4 and pairs[0].split("#")[0] == pairs[3].split("#")[0]
    assert [p.split("#")[1] for p in pairs] == ["1", "1", "1", "2"]
    found.make(answer["runs"])
    after = list(blocks(found.ask()["runs"]))
    assert [p.split("#")[1] for p in after] == ["2", "2", "3", "3"]


def test_three_candidates_in_every_block():
    truth = testing.a_truth(arms={"old": builders.Arm(0.5, base=True), "b": builders.Arm(0.5), "c": builders.Arm(0.5)})
    answer = Loop(truth, builders.Plan(budget={"runs": 120})).ask()
    assert len(answer["runs"]) == 12 and all(sorted(a) == ["b", "c", "old"] for a in blocks(answer["runs"]).values())


# A decision in force.


def test_a_decision_is_shown_and_an_overrule_opens_the_experiment():
    found = Loop(plan=LONG)
    answer = found.ask()
    line = found.act("keep", answer)
    shown = found.ask()
    assert shown["action"] == "stop" and shown["stop"]["verdict"] == "keep" and shown["stop"]["candidate"] == "old"
    assert shown["numbers"] == {"decision": line["id"], "against": True} and "ana" in shown["stop"]["grounds"]
    found.act("overrule", None, at="2027-01-02T00:00:00+00:00", target=line["id"])
    assert keys(found.ask()["runs"]) == keys(answer["runs"])


# A batch still open.


def test_a_partly_recorded_batch_hands_out_the_missing_runs_again():
    found = Loop(plan=LONG)
    answer = found.ask()
    found.make(answer["runs"][:3])
    again = found.ask()
    assert again["action"] == "run" and again["runs"] == answer["runs"][3:]
    found.make(again["runs"][1:])
    assert found.ask()["runs"] == again["runs"][:1]


def test_the_missing_runs_come_even_when_some_wait_for_a_score():
    found = Loop(plan=LONG)
    answer = found.ask()
    found.make(answer["runs"][:3], scores=False)
    assert found.ask()["runs"] == answer["runs"][3:]


def test_a_failed_run_is_handed_out_again_with_replaces():
    found = Loop(plan=LONG)
    answer = found.ask()
    found.make(answer["runs"][1:])
    bad = answer["runs"][0]
    ids = [bad["id"]]
    for tries in range(st.TRIES - 1):
        found.fail(bad)
        again = found.ask()
        assert again["action"] == "run" and len(again["runs"]) == 1
        bad = again["runs"][0]
        assert bad["replaces"] == ids[-1] and keys([bad]) == keys([answer["runs"][0]])
        ids.append(bad["id"])
    found.fail(bad)
    assert len(set(ids)) == st.TRIES
    after = found.ask()  # the key is closed and its block counts as done, so the next batch comes
    assert len(after["runs"]) == 8 and not set(keys(after["runs"])) & set(keys(answer["runs"]))


def test_a_run_nobody_asked_for_fills_its_block():
    found = Loop(plan=LONG)
    answer = found.ask()
    first = answer["runs"][0]
    found.make([{**first, "id": "mine-1", "chosen": None}])
    again = found.ask()
    assert again["runs"] == answer["runs"][1:]
    assert any(w["code"] == "run_not_asked" for w in again["warnings"])


def test_a_taken_key_is_waited_for_and_not_handed_out():
    found = Loop(plan=LONG)
    answer = found.ask()
    line = answers.take_line(answer, by="ana", at=testing.AT, now=answer["as_of"], writer="one")
    found.put(line)
    waits = found.ask()
    assert waits["action"] == "wait" and waits["wait"]["reason"] == "runs that were taken are not here yet"
    assert len(waits["wait"]["blocking"]) == len(answer["runs"])
    found.make(line["runs"][:4])
    assert len(found.ask()["wait"]["blocking"]) == len(line["runs"]) - 4
    found.make(line["runs"][4:])
    assert found.ask()["action"] == "run"


def test_the_rest_of_a_batch_that_is_taken_in_part_is_handed_out():
    found = Loop(plan=LONG)
    answer = found.ask()
    line = answers.take_line(answer, by="ana", at=testing.AT, now=answer["as_of"], writer="one")
    found.put({**line, "runs": line["runs"][:2]})
    assert found.ask()["runs"] == answer["runs"][2:]


def test_a_batch_that_is_taken_is_waited_for_before_a_later_one():
    found = Loop(plan=LONG)
    answer = found.ask()
    stray = {**answer["runs"][2], "id": "mine-1", "chosen": None}
    found.put(answers.take_line(answer, by="ana", at=testing.AT, now=answer["as_of"], writer="one"))
    found.make([{**stray, "pair": stray["task_id"] + "#2"}])  # a run of the second batch that nobody asked for
    waits = found.ask()
    assert waits["action"] == "wait" and len(waits["wait"]["blocking"]) == 8


# A batch recorded but not scored.


def test_a_batch_waits_for_its_scores_and_names_the_runs():
    found = Loop(testing.a_truth(late=1.0), LONG)
    answer = found.ask()
    late = found.make(answer["runs"])
    waits = found.ask()
    assert waits["action"] == "wait" and waits["wait"]["reason"] == "runs wait for their score"
    assert waits["wait"]["blocking"] == sorted(r["id"] for r in answer["runs"])
    found.put(*late)
    assert found.ask()["action"] == "run"


def test_one_judge_of_two_is_enough_to_go_on():
    truth = testing.a_truth(judges={"j1": builders.Reader(noise=0.05), "j2": builders.Reader(noise=0.05)})
    found = Loop(truth, LONG)
    answer = found.ask()
    later = []
    for run in answer["runs"]:
        drawn = found.draw(run)
        one = [line for line in drawn.scores if line["judge"] == "j1"]
        assert one and len(drawn.scores) == 2
        found.put(drawn.row, *one)
        later += [line for line in drawn.scores if line["judge"] == "j2"]
    after = found.ask()
    assert after["action"] == "run" and not set(keys(after["runs"])) & set(keys(answer["runs"]))
    found.put(*later)
    assert keys(found.ask()["runs"]) == keys(after["runs"])


def test_a_run_every_judge_gave_null_is_not_waited_for():
    found = Loop(plan=LONG)
    answer = found.ask()
    for run in answer["runs"]:
        drawn = found.draw(run)
        found.put(drawn.row, *[{**line, "value": None} for line in drawn.scores])
    seen = found.look()
    assert len(seen.state.no_score) == len(answer["runs"])
    after = found.ask()
    assert after["action"] == "run" and not set(keys(after["runs"])) & set(keys(answer["runs"]))


def test_a_failed_run_is_not_waited_for():
    found = Loop(plan=LONG)
    answer = found.ask()
    found.make(answer["runs"][1:])
    for _ in range(st.TRIES):
        found.fail(found.ask()["runs"][0])
    assert found.ask()["action"] == "run"


# A batch complete.


def test_the_verdict_of_goals_stops_it():
    found = Loop(plan=LONG, seed=1)
    sizes, answer = found.finish()
    seen = found.look()
    said = goals.verdict(seen.engine, seen.experiment, seen.state, ended="done")
    assert answer["stop"]["verdict"] == said.verdict == "adopt" and answer["stop"]["candidate"] == "new"
    assert answer["stop"]["grounds"] == said.grounds and answer["stop"]["claim"] == said.claim
    assert set(sizes) == {8} and 2 <= len(sizes) <= 5  # four runs of each are too few for a verdict


def test_no_verdict_is_asked_for_while_a_batch_is_open(monkeypatch):
    got = seen_looks(monkeypatch)
    found = Loop(plan=LONG)
    found.make(found.ask()["runs"])
    answer = found.ask()
    del got[:]
    found.fail(answer["runs"][0])  # a batch is begun by a failed run too
    answer = found.ask()
    assert answer["action"] == "run" and len(answer["runs"]) == 8 and got == []
    for run in answer["runs"][:-1]:
        found.make([run])
        assert found.ask()["action"] == "run" and got == []
    found.make(answer["runs"][-1:], scores=False)
    assert found.ask()["action"] == "wait" and got == []


def test_the_verdict_gets_the_number_of_its_batch_and_the_number_planned(monkeypatch):
    got = seen_looks(monkeypatch)
    sizes, answer = Loop(TIE, builders.Plan(budget={"runs": 60}, more=NEVER), seed=3).finish()
    assert sizes == [8] * 7 + [4] and answer["stop"]["verdict"] == "undecided"
    assert got == [goals.Looks(n, 8) for n in range(1, 9)]


def test_a_question_asked_twice_is_one_look(monkeypatch):
    got = seen_looks(monkeypatch)
    found = Loop(plan=LONG)
    found.make(found.ask()["runs"])
    for _ in range(5):
        found.ask()
    assert got == [goals.Looks(1, 15)]


@pytest.mark.parametrize("size", [2, 3])
def test_the_planned_batches_come_from_the_budget(monkeypatch, size):
    got = seen_looks(monkeypatch)
    arms = {"old": builders.Arm(0.5, base=True), "b": builders.Arm(0.5), "c": builders.Arm(0.5)}
    truth = builders.Truth(dict(list(arms.items())[:size]), TASKS)
    sizes, _ = Loop(truth, builders.Plan(budget={"runs": 10 * size}, more=NEVER)).finish()
    assert sizes == [4 * size, 4 * size, 2 * size]
    assert got == [goals.Looks(1, 3), goals.Looks(2, 3), goals.Looks(3, 3)]  # ten blocks: two batches and a cut one


# What a batch is: a fixed group of four blocks, open while one of them can be completed with what is left.

SURE = testing.a_truth(arms={"old": builders.Arm(0.1, 1.0, base=True, cost_hint_usd=1.0),
                             "new": builders.Arm(0.9, 1.0, cost_hint_usd=1.0)},
                       tasks={"t1": 0.0}, judges={"j1": builders.Reader(noise=0.0)}, run_sd=0.0, cost_sd=0.0)


def paid(found, runs, usd, scores=True):
    """Write runs that cost some dollars each. Returns their readings."""
    drawn = [found.draw(run, cost={"usd": usd}) for run in runs]
    found.put(*[line for d in drawn for line in (d.lines if scores else [d.row])])
    return [line for d in drawn for line in d.scores]


def test_a_block_that_does_not_fit_is_passed_over():
    """The base of the second block was dear. The first block does not fit any more, and the second still does."""
    found = Loop(SURE, builders.Plan(budget={"runs": 60, "usd": 4.0}, more={"min_runs": 1}))
    first = found.ask()["runs"]
    assert [run["pair"] for run in first] == ["t1#1", "t1#1", "t1#2", "t1#2"]
    paid(found, first[2:3], 3.0)
    seen = found.look()
    assert first[2]["arm"] == "old" and not goals.fits(seen.engine, seen.experiment, seen.state, ["old", "new"])
    again = found.ask()
    assert again["action"] == "run" and again["runs"] == first[3:]
    paid(found, again["runs"], 1.0)
    answer = found.ask()
    assert answer["stop"]["verdict"] == "adopt" and answer["stop"]["candidate"] == "new"
    assert answer["spent"]["runs_usd"] == 4.0


def test_a_block_of_a_later_batch_that_was_begun_is_completed_too():
    """The first block cannot be paid for any more. What is missing in the second batch can, and no third one comes."""
    found = Loop(SURE, builders.Plan(budget={"runs": 60, "usd": 12.0}, more=NEVER))
    first = found.ask()["runs"]
    assert len(first) == 8
    paid(found, first[2:], 1.0)
    late = [{**run, "id": f"mine-{run['arm']}", "pair": "t1#5", "chosen": None} for run in first[:2]]
    paid(found, late[:1], 4.5)
    answer = found.ask()
    assert answer["action"] == "run" and keys(answer["runs"]) == keys(late[1:])
    paid(found, answer["runs"], 1.0)
    answer = found.ask()
    assert answer["action"] == "stop" and "does not hold one more block" in answer["stop"]["grounds"]
    assert answer["budget"]["usd_left"] == pytest.approx(0.5)


def row(found):
    """The blocks of the row, (task, name), from the answers of an experiment with room for them."""
    wide = Loop(found.truth, builders.Plan(budget={"runs": 400}, more=NEVER))
    out = []
    while len(out) < 40:
        runs = wide.ask()["runs"]
        out += [(run["task_id"], run["pair"]) for run in runs if run["arm"] == "old"]
        wide.make(runs)
    return out


NINE = builders.Truth(SURE.arms, {f"t{i}": 0.0 for i in range(9)}, SURE.judges, run_sd=0.0, cost_sd=0.0)


@pytest.mark.parametrize("number", [5, 9, 29])
def test_a_block_beyond_batches_with_no_run_is_completed_too(number):
    """One dear run on a block further down the row. No whole block fits any more, and what is missing there does."""
    found = Loop(NINE, builders.Plan(budget={"runs": 60, "usd": 4.0}, more={"min_runs": 1}))
    task, pair = row(found)[number - 1]
    first = {run["arm"]: {**run, "id": f"mine-{run['arm']}", "task_id": task, "pair": pair, "chosen": None}
             for run in found.ask()["runs"]}
    paid(found, [first["old"]], 3.0)
    answer = found.ask()
    assert answer["action"] == "run" and keys(answer["runs"]) == keys([first["new"]])
    seen = found.look()
    assert answer["runs"] == [st.hand_out(seen.experiment, seen.state, ("new", task, pair))]
    paid(found, answer["runs"], 1.0)
    answer = found.ask()
    assert answer["stop"]["verdict"] == "adopt" and answer["spent"]["runs_usd"] == 4.0


def test_a_block_that_is_not_of_the_row_is_passed_over(monkeypatch):
    """Names that no block of the row has, and one so far down that nobody gets there."""
    names = ["t1#0", "t1#007", "t1#-1", "t1#x", "t1#", "t1#\u0661", "t1", "mine", "mine#1", "t1#" + "9" * 30,
             "t1#" + "9" * 5000]
    got = seen_looks(monkeypatch)
    found = Loop(plan=builders.Plan(budget={"runs": 60, "usd": 9.0}, more=NEVER))
    want = found.ask()["runs"]
    stray = {**want[0], "task_id": "t1", "chosen": None}
    for n, name in enumerate(names):
        paid(found, [{**stray, "id": f"mine-{n}", "pair": name}], 0.0)
    del got[:]
    assert keys(found.ask()["runs"]) == keys(want) and len(got) == 1  # the first batch is not begun
    paid(found, [{**stray, "id": "mine-far", "pair": "t1#" + "9" * 12}], 9.0)
    assert found.ask()["stop"]["verdict"] == "undecided"


@pytest.mark.parametrize("scores", [True, False])
def test_cheaper_runs_open_the_same_batch_again(monkeypatch, scores):
    """Two blocks fit at first. Their runs cost less, so the other two of the batch come, before a wait or a verdict,
    also when the first two would already give one. It is all one look."""
    got = seen_looks(monkeypatch)
    found = Loop(SURE, builders.Plan(budget={"runs": 60, "usd": 4.0}, more={"min_runs": 2}))
    first = found.ask()["runs"]
    assert [run["pair"] for run in first] == ["t1#1", "t1#1", "t1#2", "t1#2"]
    late = paid(found, first, 0.1, scores)
    seen = found.look()
    early = goals.verdict(seen.engine, seen.experiment, seen.state, looks=goals.Looks(1, None))
    assert (early.verdict == "adopt") if scores else (early is None and len(seen.state.waiting()) == 4)
    del got[:]
    while (rest := found.ask())["action"] == "run":
        assert {run["pair"] for run in rest["runs"]} <= {"t1#3", "t1#4"} and got == []
        late += paid(found, rest["runs"], 0.1, scores)
    assert found.look().state.made() == 8
    if not scores:
        assert rest["action"] == "wait" and len(rest["wait"]["blocking"]) == 8 and got == []
        found.put(*late)
        rest = found.ask()
    assert rest["stop"]["verdict"] == "adopt" and rest["stop"]["candidate"] == "new"
    assert {looks.nth for looks in got} == {1}


def test_a_batch_that_the_budget_closed_is_a_look_of_its_own(monkeypatch):
    """The second batch has one dear run and no whole block. Its number is 2 all the same."""
    got = seen_looks(monkeypatch)
    found = Loop(SURE, builders.Plan(budget={"runs": 60, "usd": 11.0}, more=NEVER))
    paid(found, found.ask()["runs"], 1.0)
    paid(found, found.ask()["runs"][:1], 2.8)
    del got[:]
    assert found.ask()["stop"]["verdict"] == "undecided"
    assert got == [goals.Looks(2, 2)]


def test_a_batch_that_the_budget_closed_waits_for_its_scores():
    found = Loop(SURE, builders.Plan(budget={"runs": 60, "usd": 4.0}, more={"min_runs": 2}))
    first = found.ask()["runs"]
    late = paid(found, first, 1.0, scores=False)
    waits = found.ask()
    assert waits["action"] == "wait" and waits["wait"]["blocking"] == sorted(run["id"] for run in first)
    found.put(*late)
    assert found.ask()["stop"]["verdict"] == "adopt"


# Nothing left.


def test_a_batch_is_cut_to_what_the_budget_holds():
    """Eleven blocks of 2 runs: a batch, a batch, and three blocks. The run that is left over is not handed out."""
    found = Loop(TIE, builders.Plan(budget={"runs": 23}, more=NEVER), seed=5)
    sizes, answer = found.finish()
    assert sizes == [8, 8, 6] and answer["stop"]["verdict"] == "undecided"
    assert found.look().state.made() == 22 and answer["budget"]["runs_left"] == 1
    assert "does not hold one more block" in answer["stop"]["grounds"]


def test_a_budget_of_less_than_one_block_hands_out_nothing():
    sizes, answer = Loop(plan=builders.Plan(budget={"runs": 1})).finish()
    assert sizes == [] and answer["stop"]["verdict"] == "undecided"


def test_the_dollars_cut_a_batch_too():
    truth = testing.a_truth(cost_sd=0.0, arms={"old": builders.Arm(0.5, 1.0, base=True),
                                               "new": builders.Arm(0.5, 1.0, {"prompt": "v2"})})
    for usd in (9.0, 11.0, 13.0, 15.0, 20.0):
        found = Loop(truth, builders.Plan(budget={"runs": 200, "usd": usd}, more=NEVER))
        sizes, answer = found.finish()
        seen = found.look()
        assert sizes[0] == 8 and all(size % 2 == 0 for size in sizes)
        assert found.look().state.spent.runs_usd <= usd and answer["stop"]["verdict"] == "undecided"
        assert not goals.fits(seen.engine, seen.experiment, seen.state, ["old", "new"])
    assert sizes != [8] * len(sizes)  # the last of these budgets cuts a batch


def test_a_price_that_cannot_be_planned_does_not_end_it():
    """The answer names no price, says why, and goes on to the size of the budget of runs."""
    truth = testing.a_truth(arms={"old": builders.Arm(0.5, None, base=True), "new": builders.Arm(0.5, None)})
    found = Loop(truth, builders.Plan(budget={"runs": 16, "usd": 1.0}, more=NEVER))
    answer = found.ask()
    assert answer["price_usd"] == {"usd": None, "why": "no price can be planned for a run"}
    sizes, answer = found.finish()
    assert sizes == [8, 8] and answer["stop"]["verdict"] == "undecided"
    assert answer["spent"] == {"runs_usd": 0.0, "judging_usd": 0.0, "unknown": 16}


class NoPriceForNew(fakes.FakeEngine):
    """An engine that can plan no price for the new candidate."""

    def plan_price(self, keys):
        new = self.design.key_of("new")
        return [None if key == new else price for key, price in zip(keys, super().plan_price(keys))]


def test_an_open_batch_whose_missing_runs_do_not_fit_ends():
    """What is missing is a run of the base, which is too dear. A whole block has no planned price, and so would fit."""
    truth = testing.a_truth(cost_sd=0.0)
    found = Loop(truth, builders.Plan(budget={"runs": 200, "usd": 2.0}, more=NEVER), engine=NoPriceForNew)
    runs = found.ask()["runs"]
    assert len(runs) == 8
    found.make([run for run in runs if run is not runs[0]])
    assert runs[0]["arm"] == "old"
    answer = found.ask()
    assert answer["action"] == "stop" and answer["stop"]["verdict"] == "undecided"


def test_with_no_budget_the_experiment_ends_at_the_planned_size():
    """30 blocks of every listed candidate."""
    found = Loop(TIE, builders.Plan(more=NEVER), seed=5)
    sizes, answer = found.finish()
    assert found.look().experiment.budget["runs"] == 60 and found.look().state.made() == sum(sizes) == 60
    assert answer["stop"]["verdict"] == "undecided"


def test_a_failed_run_is_paid_from_the_budget():
    """Three tries of one key are three runs of the 16, so the last block does not come."""
    found = Loop(TIE, builders.Plan(budget={"runs": 16}, more=NEVER))
    first = found.ask()["runs"]
    found.make(first[1:])
    for _ in range(st.TRIES):
        found.fail(found.ask()["runs"][0])
    sizes, answer = found.finish()
    assert sizes == [6] and found.look().state.made() == 16 and answer["stop"]["verdict"] == "undecided"


def test_a_block_with_a_key_that_failed_for_good_is_complete(monkeypatch):
    """Ten runs are gone after the first batch, and five blocks are left: two more batches."""
    got = seen_looks(monkeypatch)
    found = Loop(TIE, builders.Plan(budget={"runs": 20}, more=NEVER))
    first = found.ask()["runs"]
    found.make(first[1:])
    for _ in range(st.TRIES):
        found.fail(found.ask()["runs"][0])
    del got[:]
    sizes, _ = found.finish()
    assert sizes == [8, 2] and got == [goals.Looks(1, 3), goals.Looks(2, 3), goals.Looks(3, 3)]


def test_a_retry_does_not_take_the_budget_of_runs_that_were_handed_out_before():
    """The budget holds the last batch and no more. A loop that is stopped in the middle of it, after a run of it
    failed, is asked for the rest of the batch and not for the retry, and ends where the loop that was not stopped
    ends."""
    plan = builders.Plan(budget={"runs": 8}, more=NEVER)
    straight, stopped = Loop(TIE, plan), Loop(TIE, plan)
    batch = straight.ask()["runs"]
    assert len(batch) == 8 and stopped.ask()["runs"] == batch
    straight.fail(batch[0])
    straight.make(batch[1:])
    end = straight.ask()
    assert end["action"] == "stop" and straight.look().state.made() == 8  # nothing is left for the retry
    stopped.fail(batch[0])
    stopped.make(batch[1:4])
    again = stopped.ask()
    assert again["action"] == "run" and again["runs"] == batch[4:]
    stopped.make(again["runs"])
    assert canonical(stopped.ask()) == canonical(end)


def test_the_keys_of_a_block_that_had_no_run_come_without_the_retry_of_that_block():
    """One block of three: the first run failed, and the loop is stopped before the other two are written. Two runs
    are left of the budget. The three open keys do not fit together; the two that were handed out before do."""
    truth = builders.with_arm(TIE, "alt", quality=0.5)
    plan = builders.Plan(budget={"runs": 12}, more=NEVER)
    straight, stopped = Loop(truth, plan), Loop(truth, plan)
    batch = straight.ask()["runs"]
    assert len(batch) == 12 and len({run["pair"] for run in batch[9:]}) == 1 and stopped.ask()["runs"] == batch
    for found in (straight, stopped):
        found.make(batch[:9])
        found.fail(batch[9])
    straight.make(batch[10:])
    end = straight.ask()
    assert end["action"] == "stop" and straight.look().state.made() == 12
    again = stopped.ask()
    assert again["action"] == "run" and again["runs"] == batch[10:]
    stopped.make(again["runs"])
    assert canonical(stopped.ask()) == canonical(end)


def test_a_retry_comes_with_the_rest_of_its_batch_when_both_fit():
    """With room for both, the runs that were handed out before come first and the retry after them, in one answer."""
    found = Loop(plan=LONG)
    batch = found.ask()["runs"]
    found.fail(batch[0])
    found.make(batch[1:4])
    again = found.ask()["runs"]
    assert again[:-1] == batch[4:] and again[-1]["replaces"] == batch[0]["id"] and keys(again[-1:]) == keys(batch[:1])


# Held back tasks: what this policy does not do yet, said out loud.


def test_held_back_tasks_are_not_run_and_that_is_said():
    truth = testing.a_truth(tasks={**TASKS, "t9": 0.0})
    found = Loop(truth, builders.Plan(budget={"runs": 200}, held_back=("t9",)), seed=1)
    answer = found.ask()
    while answer["action"] == "run":
        assert any(w["code"] == "held_back_not_run" for w in answer["warnings"])
        assert all(run["task_id"] != "t9" for run in answer["runs"])
        found.make(answer["runs"])
        answer = found.ask()
    assert any(w["code"] == "held_back_not_run" for w in answer["warnings"])
    assert answer["stop"]["verdict"] == "undecided" and answer["stop"]["candidate"] == "new"
    assert "held back tasks are not handed out yet" in answer["stop"]["grounds"]
    assert found.look().state.made() < 60  # it stopped when the search tasks gave a winner, not at the budget


def test_held_back_tasks_that_are_not_used_change_nothing():
    truth = testing.a_truth(tasks={**TASKS, "t9": 0.0})
    plan = builders.Plan(budget={"runs": 200}, held_back=("t9",), more={"held_back_use": "none"})
    found = Loop(truth, plan, seed=1)
    assert not any(w["code"] == "held_back_not_run" for w in found.ask()["warnings"])
    assert found.finish()[1]["stop"]["verdict"] == "adopt"


def test_no_warning_without_held_back_tasks():
    assert not any(w["code"] == "held_back_not_run" for w in Loop(plan=LONG).ask()["warnings"])


# The answer.


def test_the_answer_is_the_same_bytes_for_the_same_state():
    found = Loop(plan=LONG)
    for _ in range(3):
        answer = found.ask()
        assert canonical(answer) == canonical(found.ask())
        found.make(answer["runs"])


def test_the_order_the_runs_came_in_does_not_change_the_answer():
    found, other = Loop(plan=LONG, seed=2), Loop(plan=LONG, seed=2)
    runs = found.ask()["runs"]
    found.make(runs)
    other.make(runs[::-1])
    assert found.ask()["runs"] == other.ask()["runs"]


def test_the_price_is_the_plan_price_of_the_runs_and_the_mean_judging_cost():
    truth = testing.a_truth(cost_sd=0.0, judges={"j1": builders.Reader(noise=0.05, usd=0.25)})
    found = Loop(truth, LONG)
    found.make(found.ask()["runs"])
    after, seen = found.ask(), found.look()
    prices = seen.engine.plan_price([goals.key_of(seen.engine, run["arm"]) for run in after["runs"]])
    assert seen.state.spent.judging_usd == pytest.approx(0.25 * 8) and len(prices) == 8
    assert after["price_usd"]["usd"] == pytest.approx(math.fsum(prices) + 0.25 * 8)
