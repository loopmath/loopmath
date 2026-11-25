"""`next` and `next act` with the thin policy, on the fakes of the other stations."""

import io
import json

import pytest

from loopmath import cmd
from loopmath.app import build
from loopmath.contracts import answers, builders, fakes, testing
from loopmath.contracts.canon import canonical
from loopmath.decide import ThinPolicy

PLAN = builders.Plan(id="tone-1", budget={"runs": 60})
TRUTH = testing.a_truth()


class Counted(ThinPolicy):
    """Counts how often it is asked."""

    asked = 0

    def next(self, *given):
        Counted.asked += 1
        return super().next(*given)


class Shell:
    """Runs commands in this process and reads what they print."""

    def __init__(self, capsys, folder, truth=TRUTH, plan=PLAN):
        use = {"log": fakes.FakeLog, "store": fakes.FakeStore, "scorer": "fake", "designer": "fake", "engine": "fake",
               "policy": Counted, "describer": "fake", "prior_source": "fake"}
        self.app, self.capsys, self.folder = build(use, home=folder / "home"), capsys, folder
        self.truth, self.plan, self.count, self.minute = truth, plan, 0, 1
        self("experiment", "define", "--file", self.file(builders.experiment_input(truth, plan)))

    def __call__(self, *argv, code=0):
        self.capsys.readouterr()
        try:
            got = cmd.main([str(a) for a in argv], self.app)
        except SystemExit as exc:
            got = exc.code
        out = self.capsys.readouterr()
        assert got == code, (argv, got, out.out, out.err)
        self.err = out.err
        return out.out

    def json(self, *argv, code=0):
        return json.loads(self(*argv, "--json", code=code))

    def file(self, *lines):
        self.count += 1
        path = self.folder / f"f{self.count}"
        path.write_text("".join(json.dumps(x) + "\n" for x in lines))
        return path

    def act(self, *argv, code=0):
        return self.json("next", "act", "--by", "ana", *argv, code=code)

    def lap(self, runs, scores=True):
        """Make runs and record them. Returns the readings."""
        drawn = []
        for run in runs:
            drawn.append(builders.draw_run(self.truth, self.plan, run, 1, self.minute))
            self.minute += 3
        self.json("record", "add", self.file(*[d.row for d in drawn]))
        said = [line for d in drawn for line in d.scores]
        if scores:
            self.json("score", "add", self.file(*said))
        return said

    def finish(self):
        """Play to the stop and give the last answer."""
        while True:
            answer = self.json("next")
            if answer["action"] != "run":
                return answer
            self.lap(answer["runs"])

    def decisions(self):
        return self.app.log.read(["decision"])


@pytest.fixture
def shell(tmp_path, capsys):
    return Shell(capsys, tmp_path)


@pytest.fixture
def made(tmp_path, capsys):
    """A loop whose new candidate equals the base, on a budget too small to say so."""
    return Shell(capsys, tmp_path, builders.with_arm(TRUTH, "new", quality=0.5),
                 builders.Plan(id="tone-1", budget={"runs": 12}))


def test_the_loop_by_commands(shell):
    answer = shell.finish()
    assert answer["stop"]["verdict"] == "adopt" and answer["stop"]["candidate"] == "new"
    done = shell.act("--did", "adopt", "--answer", shell.file(answer))
    assert done["line"]["answer"] == answer and not done["against"] and not done["moved"]
    assert done["line"]["candidate"] == "new" and done["line"]["by"] == "ana"
    assert done["line"]["as_of"] == answers.plain_as_of(answer["as_of"])
    assert shell.json("next")["numbers"] == {"decision": done["line"]["id"], "against": False}
    assert "verdict     adopt" in shell("next")


def test_next_is_worked_out_once_for_one_state(shell):
    Counted.asked = 0
    first = shell.json("next")
    asked = Counted.asked
    assert asked == 1 and canonical(shell.json("next", "--experiment", "tone-1")) == canonical(first)
    assert Counted.asked == asked
    shell.lap(first["runs"][:1])
    assert shell.json("next")["runs"] == first["runs"][1:] and Counted.asked == asked + 1


def test_take_is_not_built_yet(shell):
    shell("next", "--take", code=3)
    assert "not built yet" in shell.err
    assert "not built yet" in shell.json("next", "--take", code=3)["error"]
    assert shell.decisions() == [] and shell.json("next")["action"] == "run"


def test_a_late_score_leaves_the_decision_line_as_it_is(shell):
    answer = shell.json("next")
    done = shell.act("--did", "keep", "--id", answer["id"])
    before = canonical(shell.decisions())
    late = shell.lap(answer["runs"], scores=False)
    shell.json("score", "add", shell.file(*late))
    assert canonical(shell.decisions()) == before == canonical([done["line"]])
    assert shell.json("next")["numbers"]["decision"] == done["line"]["id"]


def test_act_on_an_answer_older_than_the_log_writes_that_answer(shell):
    answer = shell.json("next")
    shell.lap(answer["runs"][:2])
    stamp = shell.app.log.stamp()
    done = shell.act("--did", "keep", "--answer", shell.file(answer))
    assert done["moved"] and done["line"]["answer"] == answer and done["against"]
    assert done["line"]["as_of"]["log"] == stamp != answer["as_of"]["log"] == done["line"]["answer"]["as_of"]["log"]
    assert done["now"]["action"] == "stop" and done["now"]["verdict"] == "keep"  # what next says now
    said = shell("next", "act", "--by", "bo", "--did", "keep", "--answer", shell.file(answer))
    assert "changed since that answer" in said and "next says: stop, keep old" in said


def test_an_answer_from_standard_input(shell, monkeypatch):
    answer = shell.json("next")
    monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(json.dumps(answer).encode())))
    assert shell.act("--did", "keep", "--answer", "-")["line"]["answer"] == answer


def test_an_answer_with_changed_bytes_is_refused(shell):
    answer = shell.json("next")
    for changed in ({**answer, "action": "wait"}, {**answer, "spent": {**answer["spent"], "runs_usd": 9.0}},
                    {**answer, "budget": {**answer["budget"], "runs_left": 7}}, {**answer, "id": "ans_" + "0" * 24}):
        said = shell.act("--did", "keep", "--answer", shell.file(changed), code=1)["error"]
        assert "its bytes do not match" in said
    assert shell.decisions() == []


@pytest.mark.parametrize("did", ["adopt", "keep"])
def test_a_verdict_that_is_acted_on_needs_no_candidate(shell, did):
    answer = shell.finish()
    assert answer["stop"]["verdict"] == "adopt"
    done = shell.act("--did", did, "--answer", shell.file(answer))
    assert done["against"] == (did == "keep")


def test_to_adopt_against_the_answer_names_the_candidate(made):
    """An undecided answer has a leader. To adopt it is to go against the answer, so it is named."""
    answer = made.finish()
    assert answer["stop"]["verdict"] == "undecided" and answer["stop"]["candidate"] == "new"
    path = made.file(answer)
    failed = made.act("--did", "adopt", "--answer", path, code=1)
    assert "does not say to adopt new" in failed["error"] and "name one with --candidate" in failed["hint"]
    assert "old, new" in failed["hint"] and made.decisions() == []
    done = made.act("--did", "adopt", "--candidate", "new", "--answer", path)
    assert done["against"] and done["line"]["candidate"] == "new" and done["now"]["verdict"] == "adopt"


def test_to_adopt_on_a_run_answer_names_the_candidate(shell):
    answer = shell.json("next")
    assert "name one with --candidate" in shell.act("--did", "adopt", "--id", answer["id"], code=1)["hint"]
    assert shell.act("--did", "adopt", "--id", answer["id"], "--candidate", "new")["against"]


def test_to_adopt_against_a_keep_names_the_candidate(tmp_path, capsys):
    """A keep answer names the base. To adopt another candidate is to go against it."""
    truth = builders.with_arm(TRUTH, "new", quality=0.1)
    shell = Shell(capsys, tmp_path, truth, builders.Plan(id="tone-1", budget={"runs": 120}))
    answer = shell.finish()
    assert answer["stop"]["verdict"] == "keep" and answer["stop"]["candidate"] == "old"
    path = shell.file(answer)
    assert "does not say to adopt" in shell.act("--did", "adopt", "--answer", path, code=1)["error"]
    assert shell.decisions() == []
    assert shell.act("--did", "adopt", "--candidate", "new", "--answer", path)["against"]


def test_overrule_opens_the_experiment_again(shell):
    answer = shell.json("next")
    done = shell.act("--did", "keep", "--id", answer["id"])
    undone = shell.json("next", "act", "--did", "overrule", "--target", done["line"]["id"], "--by", "bo",
                        "--why", "too early")
    assert undone["now"]["action"] == "run" and undone["line"]["why"] == "too early"
    assert shell.json("next")["runs"] == answer["runs"]
