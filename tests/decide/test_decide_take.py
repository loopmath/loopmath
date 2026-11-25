"""`next --take` and `next --check`: how runners share one log, and how a script reads the answer."""

import datetime as dt
import io
import json
import multiprocessing
import os
import time
from contextlib import redirect_stderr, redirect_stdout

import pytest
from decide_ways import fake_app, keys

from loopmath import cmd
from loopmath.contracts import answers, builders, goals, pipeline, testing
from loopmath.contracts import state as st
from loopmath.decide import Policy

SPAWN = multiprocessing.get_context("spawn")
PLAN = builders.Plan(id="tone-1", budget={"runs": 400})
WORK = builders.Plan(id="tone-1", budget={"runs": 120})
FOUR = builders.Truth({"a": builders.Arm(0.5, 1.0, base=True), "b": builders.Arm(0.55, 1.0),
                       "c": builders.Arm(0.6, 0.8), "d": builders.Arm(0.45, 0.6)},
                      {f"t{i}": 0.02 * (i - 4) for i in range(8)})


class Runner:
    """A runner of its own: it runs commands on a root folder, as a customer's script does."""

    def __init__(self, home, truth=None, plan=PLAN, logs=(), policy=Policy):
        self.home, self.truth, self.plan, self.minute = home, truth or testing.a_truth(), plan, 1
        self.app = fake_app(policy, home=home, log="real", store="real")
        self.logs = [arg for folder in logs for arg in ("--log", str(folder))]

    def __call__(self, *argv, code=0):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            try:
                got = cmd.main([*map(str, argv), *self.logs], self.app)
            except SystemExit as exc:
                got = exc.code
        assert got == code, (argv, got, out.getvalue(), err.getvalue())
        self.err = err.getvalue()
        return out.getvalue()

    def json(self, *argv, code=0):
        return json.loads(self(*argv, "--json", code=code))

    def file(self, *lines):
        path = self.home / f"in-{os.getpid()}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(x) + "\n" for x in lines))
        return path

    def define(self):
        self("experiment", "define", "--file", self.file(builders.experiment_input(self.truth, self.plan)))
        return self

    def record(self, runs, seed=1):
        lines = []
        for run in runs:
            lines += builders.draw_run(self.truth, self.plan, run, seed, self.minute).lines
            self.minute += 3
        self("record", "add", self.file(*lines))

    def look(self):
        app = self.app.at(None, [a for a in self.logs if a != "--log"])
        return pipeline.look(app, self.plan.id)

    def takes(self):
        return [d for d in self.app.log.read(["decision"]) if d["did"] == "take"]


@pytest.fixture
def runner(tmp_path):
    return Runner(tmp_path / "home").define()


def work(home, name, start, told):
    """One runner: it takes, makes the runs and asks again, until the loop stops."""
    mine, said, quiet = Runner(home, FOUR, WORK), [], io.StringIO()
    start.wait()
    while True:
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(quiet):
            code = cmd.main(["next", "--take", "--by", name, "--json"], mine.app)
        if code == 4:  # the log moved five times in between
            continue
        answer = json.loads(out.getvalue())
        said.append(answer)
        if code or answer["action"] == "stop":
            break
        if answer["action"] == "wait":
            time.sleep(0.02)
        else:
            mine.record(answer["runs"])
    told.put((name, code, said))


# Taking.


def test_twenty_runners_at_once_never_get_the_same_key(tmp_path):
    home, n = tmp_path / "home", 20
    Runner(home, FOUR, WORK).define()
    start, told = SPAWN.Barrier(n), SPAWN.Queue()
    every = [SPAWN.Process(target=work, args=(home, f"runner-{i}", start, told)) for i in range(n)]
    for one in every:
        one.start()
    said = [told.get(timeout=240) for _ in every]
    for one in every:
        one.join(30)
    assert [one.exitcode for one in every] == [0] * n and {code for _, code, _ in said} == {0}
    took = {name: [a for a in got if a["action"] == "run"] for name, _, got in said}
    assert sum(bool(got) for got in took.values()) > 4
    runs = [run for got in took.values() for answer in got for run in answer["runs"]]
    assert len(set(keys(runs))) == len(runs) == len({run["id"] for run in runs}) <= WORK.budget["runs"]
    one = Runner(home, FOUR, WORK)
    assert sorted(d["id"] for d in one.takes()) == sorted(a["line"]["id"] for got in took.values() for a in got)
    state = one.look().state
    assert state.made() == len(runs) == len(state.filler) and not state.outstanding()
    assert state.count(st.EXTRA) == state.count(st.NOT_ASKED) == 0
    assert {got[-1]["stop"]["verdict"] for _, _, got in said} == {one.json("next")["stop"]["verdict"]}


@pytest.mark.parametrize("truth", [testing.a_truth(), FOUR])
def test_runners_that_go_on_for_the_whole_loop(tmp_path, truth):
    plan = builders.Plan(id="tone-1", budget={"runs": 90})
    one = Runner(tmp_path / "home", truth, plan).define()
    held, made, stopped = [], [], None
    for lap in range(400):
        answer = one.json("next", "--take", "--by", f"runner-{lap % 5}")
        if answer["action"] == "stop":
            stopped = answer
            break
        if answer["action"] == "run":
            held.append(answer["runs"])
            made += keys(answer["runs"])
        if len(held) == 3 or answer["action"] == "wait":
            one.record(held.pop(0))
    state = one.look().state
    assert stopped is not None and not held and len(set(made)) == len(made) <= 90
    assert state.made() == len(made) and state.count(st.EXTRA) == 0 and state.count(st.NOT_ASKED) == 0


def test_what_take_prints_and_writes(runner):
    before = runner.json("next")
    said = runner.json("next", "--take", "--by", "ana")
    assert said["schema"] == "loopmath.take/1" and said["experiment"] == "tone-1" and said["action"] == "run"
    assert keys(said["runs"]) == keys(before["runs"]) and said["runs"] == said["line"]["runs"]
    assert not {r["id"] for r in said["runs"]} & {r["id"] for r in before["runs"]}
    assert runner.takes() == [said["line"]] and said["line"]["by"] == "ana" and said["line"]["answer"] == before
    again = runner.json("next")
    assert again["action"] == "wait" or not set(keys(again["runs"])) & set(keys(said["runs"]))
    runner.record(said["runs"])
    assert runner.look().state.counted[said["runs"][0]["id"]].counts == (st.OWN,)


def test_take_in_text_gives_the_ids_to_use(runner):
    out = runner("next", "--take")
    line = runner.takes()[0]
    assert f"taken       {line['id']} by {line['by']}" in out and line["by"] == runner.app.log.writer
    for run in line["runs"]:
        assert f"  {run['id']}  {run['task_id']}  {run['arm']}  {run['pair']}" in out
    for run in line["answer"]["runs"]:
        assert run["id"] not in out


def test_take_with_nothing_to_run_prints_the_answer(runner):
    answer = runner.json("next", "--take")
    runner.record(answer["runs"][:1])
    while answer["action"] == "run":
        answer = runner.json("next", "--take")
    assert answer["action"] == "wait" and answer["schema"] == "loopmath.next/1" and answer == runner.json("next")
    before = len(runner.takes())
    assert "action      wait" in runner("next", "--take") and len(runner.takes()) == before


def test_a_take_that_is_overruled_hands_the_same_keys_out_again(runner):
    said = runner.json("next", "--take")
    runner("next", "act", "--did", "overrule", "--target", said["line"]["id"], "--by", "ana")
    again = runner.json("next", "--take")
    assert keys(again["runs"]) == keys(said["runs"])
    assert not {r["id"] for r in again["runs"]} & {r["id"] for r in said["runs"]}


def test_a_log_that_keeps_moving_is_left_alone(runner, monkeypatch):
    log, tried = runner.app.log, []

    def append(lines, expect=None):
        if expect is None:
            return type(log).append(log, lines)
        tried.append(expect)
        assert type(log).append(log, [testing.a_row(f"other-{len(tried)}")]).ok
        return type(log).append(log, lines, expect=expect)

    monkeypatch.setattr(log, "append", append)
    assert "moved 5 times" in runner.json("next", "--take", code=4)["error"]
    assert len(tried) == len(set(tried)) == 5 and runner.takes() == []
    monkeypatch.undo()
    assert runner.json("next", "--take")["action"] == "run"


def test_a_log_that_moved_once_is_read_again(runner, monkeypatch):
    log, tried = runner.app.log, []

    def append(lines, expect=None):
        if expect is not None and not tried:
            tried.append(expect)
            stamp = pipeline.next_answer(runner.app, "tone-1")
            other = answers.take_line(stamp, by="bo", at=testing.AT, now=stamp["as_of"], writer="other")
            assert type(log).append(log, [other]).ok
        return type(log).append(log, lines, expect=expect)

    monkeypatch.setattr(log, "append", append)
    said = runner.json("next", "--take", "--by", "ana")
    by = {d["by"]: {k for k in keys(d["runs"])} for d in runner.takes()}
    if said["action"] == "run":
        assert not by["ana"] & by["bo"] and keys(said["runs"]) == keys(runner.takes()[-1]["runs"])
    else:
        assert said["action"] == "wait" and set(by) == {"bo"}


def test_two_logs_with_the_same_key_taken_are_joined(tmp_path):
    """Each machine has a log of its own, and both take the same keys. Joined, the earlier take holds."""
    one, two = (Runner(tmp_path / name).define() for name in ("one", "two"))
    two.app.log.append([x for x in one.app.log.read() if x["kind"] == "experiment"])
    first, second = one.json("next", "--take", "--by", "ana"), two.json("next", "--take", "--by", "bo")
    assert keys(first["runs"]) == keys(second["runs"])
    assert not {r["id"] for r in first["runs"]} & {r["id"] for r in second["runs"]}
    one.record(first["runs"], 1)
    two.record(second["runs"], 2)
    folders = [tmp_path / name / "log" for name in ("one", "two")]
    both = Runner(tmp_path / "both", logs=[tmp_path / "both" / "log", *folders])
    state = both.look().state
    early, late = sorted((first["line"], second["line"]), key=lambda d: dt.datetime.fromisoformat(d["at"]))
    for run in early["runs"]:
        assert state.counted[run["id"]].counts == (st.OWN,)
        assert state.filler[(run["arm"], run["task_id"], run["pair"])] == run["id"]
    for run in late["runs"]:
        assert st.EXTRA in state.counted[run["id"]].counts
    assert state.count(st.EXTRA) == len(late["runs"])
    after = both.json("next")
    assert after["action"] != "run" or not set(keys(after["runs"])) & set(keys(first["runs"]))


def test_by_and_take_go_together(runner):
    assert "--by is for --take" in runner.json("next", "--by", "ana", code=1)["error"]
    assert "not allowed with" in runner.json("next", "--take", "--check", code=2)["error"]


# The dollars left.


@pytest.mark.parametrize("truth,dollars", [(testing.a_truth(), 5.5), (FOUR, 2.5)])
def test_runs_that_are_taken_count_in_the_dollars_left(tmp_path, truth, dollars):
    """Keys that are taken are planned on as if they were recorded: with what was spent, their price and that of the runs
    handed out are within the dollars. `goals.left` alone does not say so: there a take leaves the dollars as they are."""
    truth = builders.replace(truth, cost_sd=0.0)
    plan = builders.Plan(id="tone-1", budget={"runs": 400, "usd": dollars * sum(a.usd for a in truth.arms.values())})
    one = Runner(tmp_path / "home", truth, plan).define()
    one.record(one.json("next", "--take")["runs"])  # no price is known before these
    takes = 0
    while (said := one.json("next", "--take"))["action"] == "run":
        takes += 1
        seen = one.look()
        taken = [key[0] for key in seen.state.takes.held if seen.state.status(key) == "taken"]
        assert len(taken) > len(said["runs"]) or takes == 1
        planned = goals.price_of(seen.engine, seen.experiment, seen.state, taken)
        assert seen.state.spent.usd + planned <= plan.budget["usd"] + 1e-9
        left = goals.left(seen.experiment, seen.state)
        assert left["usd_left"] == pytest.approx(plan.budget["usd"] - seen.state.spent.usd)
    assert takes and (said["action"], said["stop"]) == ("wait", None)
    rest = plan.budget["usd"] - seen.state.spent.usd - planned
    smallest = list(truth.arms) if len(truth.arms) == 2 else ["d"]  # whole pairs, or single runs
    assert 0 <= rest < goals.price_of(seen.engine, seen.experiment, seen.state, smallest)


# The exit status of `next --check`.


class Says:
    """A policy that says what it was told to."""

    said = {}

    def next(self, experiment, engine, state):
        return answers.next_answer(experiment, engine, state, **Says.said)


def stop(verdict, candidate):
    return goals.Verdict(verdict, candidate, None, 0.95, "these tasks", "said so")


@pytest.mark.parametrize("said,names,code", [
    (stop("adopt", "new"), {None: 0, "new": 0, "old": 10}, 0), (stop("best", "new"), {None: 0, "new": 0, "old": 10}, 0),
    (stop("keep", "old"), {None: 10, "new": 10, "old": 10}, 10),
    (stop("undecided", "new"), {None: 11, "new": 11, "old": 11}, 11)])
def test_check_exits_by_the_verdict(tmp_path, said, names, code):
    runner = Runner(tmp_path / "home", policy=Says)
    Says.said = {"action": "stop", "stop": said}
    runner.define()
    for name, code in names.items():
        more = [] if name is None else ["--candidate", name]
        answer = runner.json("next", "--check", *more, code=code)
        assert answer == runner.json("next") and answer["schema"] == "loopmath.next/1"
        assert runner("next", "--check", *more, code=code) == runner("next")


def test_check_exits_while_there_are_runs_to_make_or_wait_for(runner):
    answer = runner.json("next", "--check", code=12)
    assert answer["action"] == "run" and runner.takes() == []
    while answer["action"] == "run":
        answer = runner.json("next", "--take")
    assert runner.json("next", "--check", code=12)["action"] == "wait"


@pytest.mark.parametrize("quality,code", [(0.8, 0), (0.2, 10), (0.5, 11)])
def test_check_on_the_real_policy(tmp_path, quality, code):
    truth = builders.with_arm(testing.a_truth(), "new", quality=quality)
    runner = Runner(tmp_path / "home", truth, builders.Plan(id="tone-1", budget={"runs": 40})).define()
    while (answer := runner.json("next"))["action"] == "run":
        runner.record(answer["runs"])
    assert runner.json("next", "--check", code=code) == answer
    runner("next", "--check", "--candidate", "new", code=code)
    runner("next", "--check", "--candidate", "old", code=code or 10)


def test_check_keeps_the_codes_of_a_command_that_failed(runner):
    assert "'nobody' is not a candidate" in runner.json("next", "--check", "--candidate", "nobody", code=2)["error"]
    assert "--candidate is for --check" in runner.json("next", "--candidate", "new", code=1)["error"]
    runner.json("next", "--check", "--experiment", "none", code=2)


def test_the_help_says_the_codes(runner):
    said = runner("next", "--help")
    assert all(f"{code}  " in said for code in (" 0", "10", "11", "12")) and "exit codes of next --check" in said
