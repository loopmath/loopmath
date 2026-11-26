"""The command line: the loop on the fakes from the first command to the last, and what each command does when something is
wrong."""

import io
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from loopmath import cmd
from loopmath.app import BadConfig, NotReal, build, folders_in_config, writer_in_config
from loopmath.cmd.entry import Group
from loopmath.contracts import answers, builders, testing

PLAN = builders.Plan(id="tone-1", goal={"kind": "cheapest_within_margin", "margin": 0.1}, budget={"runs": 60})
TRUTH = testing.a_truth(late=0.2)


class Shell:
    """Runs commands in this process and reads what they print."""

    def __init__(self, app, capsys, folder):
        self.app, self.capsys, self.folder, self.count = app, capsys, folder, 0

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

    def file(self, *lines, text=None):
        self.count += 1
        path = self.folder / f"f{self.count}"
        path.write_text(text if text is not None else "".join(json.dumps(x) + "\n" for x in lines))
        return path


@pytest.fixture
def shell(tmp_path, capsys):
    from loopmath.contracts import fakes

    use = {"log": fakes.FakeLog, "store": fakes.FakeStore, "scorer": "fake", "designer": "fake", "engine": "fake",
           "policy": "fake", "describer": "fake", "prior_source": "fake"}
    return Shell(build(use, home=tmp_path / "home"), capsys, tmp_path)


@pytest.fixture
def defined(shell):
    shell("experiment", "define", "--file", shell.file(builders.experiment_input(TRUTH, PLAN)))
    return shell


def test_the_whole_loop(shell):
    defined = shell.json("experiment", "define", "--file", shell.file(builders.experiment_input(TRUTH, PLAN)))
    assert defined["schema"] == "loopmath.define/1" and defined["written"]
    assert "0 runs of its own" in shell("describe", "--experiment", "tone-1")
    held, minute, seen = [], 1, []
    for _ in range(40):
        answer = shell.json("next")
        assert not answers.next_problems(answer)
        assert f"action      {answer['action']}" in shell("next", "--experiment", "tone-1")
        seen.append(answer["action"])
        if answer["action"] == "stop":
            break
        if answer["action"] == "wait":
            assert shell.json("score", "add", shell.file(*held))["written"] == len(held)
            held = []
            continue
        drawn = []
        for run in answer["runs"]:
            drawn.append(builders.draw_run(TRUTH, PLAN, run, 1, minute))
            minute += 3
        rows, scores = [d.row for d in drawn], [s for d in drawn for s in d.scores]
        assert shell.json("record", "add", shell.file(*rows))["written"] == len(rows)
        assert shell.json("score", "add", shell.file(*scores))["written"] == len(scores)
        held += [s for d in drawn for s in d.late]
    assert seen[0] == "run" and seen[-1] == "stop" and "wait" in seen
    assert answer["stop"]["verdict"] == "adopt" and answer["stop"]["candidate"] == "new"
    done = shell.json("next", "act", "--did", "adopt", "--by", "ana", "--id", answer["id"])
    assert done["line"]["answer"] == answer and done["line"]["candidate"] == "new" and not done["against"]
    after = shell.json("next")
    assert after["stop"]["verdict"] == "adopt" and after["numbers"]["decision"] == done["line"]["id"]
    report = shell.json("describe", "--experiment", "tone-1")
    assert not answers.describe_problems(report) and [d["by"] for d in report["decisions"]] == ["ana"]
    assert "experiment tone-1" in shell("describe")


def test_defining_twice(defined):
    again = shell_define(defined, builders.experiment_input(TRUTH, PLAN))
    assert again["written"] is False
    other = builders.experiment_input(TRUTH, builders.Plan(id="tone-1"))
    failed = defined.json("experiment", "define", "--file", defined.file(other), code=1)
    assert "defined already, with another input" in failed["error"]


def shell_define(shell, given):
    return shell.json("experiment", "define", "--file", shell.file(given))


def test_a_bad_input_names_every_problem(shell):
    given = {**builders.experiment_input(TRUTH, PLAN), "gaol": 1}
    given["goal"] = {**given["goal"], "margin": -1}
    failed = shell.json("experiment", "define", "--file", shell.file(given), code=1)
    assert failed["schema"] == "loopmath.error/1" and "did you mean 'goal'" in failed["error"]
    assert "margin" in failed["error"]
    shell("experiment", "define", "--file", shell.file(text="{nope"), code=1)
    assert "is not JSON" in shell.err
    shell("experiment", "define", "--file", shell.file(text='{"id": "x", "id": "y"}'), code=1)
    shell("experiment", "define", "--file", shell.file(text="[]"), code=1)
    shell("experiment", "define", "--file", shell.folder / "nothing", code=2)


def test_add_takes_what_it_can(defined):
    good, bad = testing.a_row("r-1", experiment="tone-1", arm="old"), {"schema": "loopmath.log/0.1", "kind": "x"}
    path = defined.file(text=json.dumps(good) + "\n{torn\n\n" + json.dumps(bad) + "\n")
    report = defined.json("record", "add", path, code=1)
    assert (report["written"], report["refused"]) == (1, 2)
    text = defined("record", "add", path, code=1)
    assert "unchanged 1" in text and text.count("refused  ") == 2
    assert defined.json("record", "add", defined.file(good))["unchanged"] == 1
    waits = defined("score", "add", defined.file(testing.a_score(run="r-9")))
    assert "note" in waits and "r-9" in waits


def test_add_reads_standard_input(defined, monkeypatch):
    row = json.dumps(testing.a_row("r-7")).encode()
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(row)))
    assert defined.json("record", "add")["written"] == 1


def test_score_add_takes_scores_alone(defined):
    defined.json("record", "add", defined.file(testing.a_row("r-1")))
    failed = defined.json("score", "add", defined.file(testing.a_score(), testing.a_row("r-2")), code=1)
    assert "nothing was written" in failed["error"]
    assert defined.json("score", "add", defined.file(testing.a_score()))["written"] == 1


@pytest.mark.parametrize("flags", [(), ("--json",)])
def test_a_line_whose_id_cannot_be_printed_is_refused_by_itself(defined, flags):
    """Half a character, written as its escape, is good JSON and good UTF-8, and no id that can be said. Found by the
    review of lane `log` in `record add`; `score add` and every other command that appends had the same."""
    defined.json("record", "add", defined.file(testing.a_row("r-1")))
    odd = {**testing.a_score("s-1", "r-1"), "id": "s-\udcff"}
    path = defined.file(odd, testing.a_score("s-2", "r-1"))
    for command in ("score", "record"):
        out = defined(command, "add", path, *flags, code=1)
        assert "Traceback" not in out + defined.err and "refused" in out
    assert [line["id"] for line in defined.app.log.read() if line.get("judge")] == ["s-2"]


def test_which_experiment(shell):
    assert "define one first" in shell.json("next", code=1)["hint"]
    for ident in ("tone-1", "tone-2"):
        shell_define(shell, builders.experiment_input(TRUTH, builders.Plan(id=ident)))
    assert "tone-1, tone-2" in shell.json("next", code=1)["hint"]
    assert "did you mean 'tone-" in shell.json("next", "--experiment", "tone-", code=2)["error"]
    assert shell.json("next", "--experiment", "tone-2")["experiment"] == "tone-2"


def test_act_on_an_answer_that_is_older_than_the_log(defined):
    answer = defined.json("next")
    defined.json("record", "add", defined.file(testing.a_row("r-1", experiment="tone-1", arm="old")))
    done = defined.json("next", "act", "--did", "keep", "--by", "ana", "--answer", defined.file(answer))
    assert done["moved"] and done["against"] and done["line"]["answer"] == answer
    assert done["line"]["as_of"]["log"] != answer["as_of"]["log"]
    text = defined("next")
    assert "verdict     keep" in text and "ana decided to keep" in text


def moving(app, monkeypatch, moves):
    """Somebody else writes just before each of so many appends of a decision."""
    left, real = [moves], app.log.append

    def append(new, expect=None):
        if left[0] and new[0].get("kind") == "decision":
            left[0] -= 1
            real([testing.a_row(f"m-{left[0]}")])
        return real(new, expect)

    monkeypatch.setattr(app.log, "append", append)


@pytest.mark.parametrize("moves", [1, 3, 9])
def test_act_while_the_log_moves(defined, monkeypatch, moves):
    """The line's own stamp is that of the log it was written to, and the answer is the one that was acted on."""
    answer = defined.json("next")
    moving(defined.app, monkeypatch, moves)
    done = defined.json("next", "act", "--did", "keep", "--by", "ana", "--id", answer["id"])
    monkeypatch.undo()
    log = defined.app.log
    held = log.read(["decision"])
    assert len(held) == 1 and held[0] == done["line"] and held[0]["answer"] == answer and done["moved"]
    name = f"{log.writer}.jsonl"
    before = log.files[name]
    log.files[name] = before[:before.rindex(b"\n", 0, -1) + 1]
    assert held[0]["as_of"]["log"] == log.stamp() != answer["as_of"]["log"]


@pytest.mark.parametrize("moves", [10, 1000])
def test_act_writes_nothing_when_the_log_moves_through_every_try(defined, monkeypatch, moves):
    answer = defined.json("next")
    moving(defined.app, monkeypatch, moves)
    said = defined.json("next", "act", "--did", "keep", "--by", "ana", "--id", answer["id"], code=4)
    monkeypatch.undo()
    assert "nothing was written" in said["error"] and "try again" in str(said)
    assert defined.app.log.read(["decision"]) == [] and len(defined.app.log.read(["run"])) == 10
    assert defined.json("next", "act", "--did", "keep", "--by", "ana", "--id", answer["id"])["line"]["answer"] == answer


def test_act_on_a_report_and_keep_with_no_base(shell):
    shell("experiment", "define", "--file", shell.file(testing.an_input(candidates=[{"name": "one"}, {"name": "two"}])))
    act = ("next", "act", "--by", "ana")
    report, answer = shell.json("describe"), shell.json("next")
    for did in ("keep", "adopt"):
        assert "not an answer of next" in shell.json(*act, "--did", did, "--candidate", "two", "--answer",
                                                     shell.file(report), code=1)["error"]
    assert "no base to keep" in shell.json(*act, "--did", "keep", "--id", answer["id"], code=1)["error"]
    assert shell.app.log.read(["decision"]) == []


def test_act_refuses(defined):
    answer = defined.json("next")
    act = ("next", "act", "--by", "ana")
    changed = {**answer, "action": "wait"}
    assert "its bytes do not match" in defined.json(*act, "--did", "keep", "--answer", defined.file(changed),
                                                    code=1)["error"]
    assert "give the answer" in defined.json(*act, "--did", "keep", code=1)["error"]
    assert "name one with --candidate" in defined.json(*act, "--did", "adopt", "--id", answer["id"], code=1)["hint"]
    assert "not a candidate" in defined.json(*act, "--did", "adopt", "--id", answer["id"], "--candidate", "nwe",
                                             code=1)["error"]
    defined.json(*act, "--did", "keep", "--id", "ans_0", code=2)
    defined.json(*act, "--did", "overrule", code=1)
    defined.json(*act, "--did", "overrule", "--target", "d_0", code=2)
    defined.json(*act, "--did", "keep", "--id", answer["id"], "--experiment", "tone-9", code=1)
    defined.json(*act, "--did", "sell", "--id", answer["id"], code=2)
    assert "names no candidate" in defined.json(*act, "--did", "keep", "--candidate", "new", "--id", answer["id"],
                                                code=1)["error"]
    assert defined.json("next")["action"] == "run"


def test_overrule(defined):
    answer = defined.json("next")
    done = defined.json("next", "act", "--did", "adopt", "--candidate", "new", "--by", "ana", "--id", answer["id"])
    assert done["now"]["verdict"] == "adopt" and done["against"]
    undone = defined.json("next", "act", "--did", "overrule", "--target", done["line"]["id"], "--by", "bo",
                          "--why", "too early")
    assert undone["now"]["action"] == "run" and undone["line"]["why"] == "too early"


def test_groups(shell):
    assert cmd.GROUPS.keys() == {"experiment", "record", "score", "next", "describe", "prior", "generate", "route", "guide",
                                 "ui", "self"}
    topics = shell("guide")  # every group is built now: the last lane that brought one is merged
    assert all(topic in topics for topic in ("check", "frontier", "live", "upgrade"))
    shell("route", code=1)
    assert all(name in shell.err for name in ("budget", "finish", "pick", "plan", "start", "task-types", "workflows"))
    shell("ui", code=1)
    assert all(name in shell.err for name in ("runs", "belief", "experiment", "report", "builder"))
    shell("generate", code=1)
    assert all(name in shell.err for name in ("grid", "edits", "screen"))
    shell("prior", code=1)
    assert all(name in shell.err for name in ("state", "from-scores", "import", "remove", "export", "show"))
    shell("self", code=1)
    assert "drill" in shell.err
    shell("experiment", code=1)
    assert "define" in shell.err
    assert "--experiment" in shell("next", "--help") and "adopt" in shell("next", "act", "--help")
    assert shell("--version").strip()
    assert json.loads(shell("nxt", "--json", code=2))["schema"] == "loopmath.error/1"


def test_every_command_takes_the_common_options(tmp_path, shell):
    for argv in (("next",), ("next", "act"), ("describe",), ("record", "add"), ("score", "add"),
                 ("experiment", "define")):
        text = shell(*argv, "--help")
        assert all(option in text for option in ("--json", "--home", "--log"))


def test_home_and_log_name_folders(tmp_path, shell):
    other, one, two = tmp_path / "other", tmp_path / "one", tmp_path / "two"
    path = shell.file(testing.a_row())
    assert shell.json("record", "add", path, "--home", other)["written"] == 1
    assert shell.json("record", "add", path)["written"] == 1
    assert shell.json("record", "add", path, "--home", other)["unchanged"] == 1
    assert shell.json("record", "add", path, "--log", one)["written"] == 1
    assert shell.json("record", "add", path, "--log", two, "--log", one)["unchanged"] == 1


def test_folders_in_the_config(tmp_path, shell):
    home = tmp_path / "h"
    home.mkdir()
    assert folders_in_config(home) == () and build(home=home).folders() == (home / "log",)
    (home / "config.toml").write_text(f'[log]\nfolders = ["mine", "{tmp_path}/theirs"]\n')
    assert build(home=home).folders() == (home / "mine", tmp_path / "theirs")
    assert build(home=home, logs=[tmp_path / "x"]).folders() == (tmp_path / "x",)
    assert build().folders() == ()
    for text in ('[log]\nfolders = "mine"\n', "log = 3\n", "[log\n"):
        (home / "config.toml").write_text(text)
        with pytest.raises(BadConfig):
            folders_in_config(home)
        assert "config.toml" in shell.json("next", "--home", home, code=1)["error"]


def test_the_writer_in_the_config_holds_wherever_the_folders_are(tmp_path, shell):
    home = tmp_path / "h"
    home.mkdir()
    assert writer_in_config(home) is None and build(home=home).log.writer == "fake"
    (home / "config.toml").write_text('[log]\nwriter = "build-3"\n')
    for app in (build(home=home), build(home=home, logs=[tmp_path / "elsewhere"])):
        assert app.log.writer == "build-3"
    assert build(use={"log": lambda folders: folders}).log == ()  # with no name to give, the folders alone
    for text in ("[log]\nwriter = 3\n", '[log]\nwriter = " "\n'):
        (home / "config.toml").write_text(text)
        with pytest.raises(BadConfig):
            writer_in_config(home)
        assert "[log] writer must be a name" in shell.json("next", "--home", home, code=1)["error"]


def test_a_config_file_that_cannot_be_used_stops_every_command_but_those_that_mend_it(tmp_path, shell):
    """`[log] writer` must be a name. With a number there, a command stops and names the file; `self config` goes
    on, puts a name there, and the next command runs. The guide reads no config, so it answers whatever the file
    holds: it is what an agent turns to when something is wrong."""
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.toml").write_text("[log]\nwriter = 7\n")
    shell("next", "--experiment", "tone-1", code=1)
    assert "config.toml" in shell.err and "writer" in shell.err
    assert "check" in shell("guide") and shell.err == ""
    assert "w1" in shell("self", "config", "set", "log.writer", "w1")
    shell("next", "--experiment", "tone-1", code=2)
    assert "there is no experiment" in shell.err
    (home / "config.toml").write_text("[log\n")  # no command can mend what is not TOML; each one says where it ends
    for argv in (("self", "config", "set", "log.writer", "w1"), ("next", "--experiment", "tone-1")):
        shell(*argv, code=1)
        assert "config.toml" in shell.err and "Traceback" not in shell.err
    assert "check" in shell("guide") and "# Live work" in shell("guide", "live") and shell.err == ""


def test_the_caches_follow_the_root_folder_while_a_command_runs_and_no_longer(tmp_path, shell, monkeypatch):
    from loopmath.ingest import base

    told = []
    monkeypatch.setattr(base, "use_home", told.append)
    shell("self", "plugins", "list")
    assert told == [tmp_path / "home", None]
    told.clear()
    shell("next", "--experiment", "none", "--home", tmp_path / "other", code=2)  # a command that ends with an error
    assert told == [tmp_path / "other", None]


def test_only_the_command_line_itself_looks_for_a_newer_loopmath(tmp_path, shell, monkeypatch, capsys):
    """After a command the command line asks, at most once a day, whether a newer loopmath is out. A caller that
    brings its own application, as every test and the kit do, never asks."""
    from loopmath import update

    asked = []
    monkeypatch.setattr(update, "after_command", lambda argv, **more: asked.append((list(argv), more)))
    shell("self", "plugins", "list")
    assert asked == []
    argv = ["self", "plugins", "list", "--home", str(tmp_path / "own")]
    assert cmd.main(argv) == 0
    assert asked == [(argv, {"then": "loopmath self skill install"})]


def test_a_command_is_added_by_adding_a_file(tmp_path, capsys, monkeypatch):
    import loopmath.cmd.ui

    (tmp_path / "hello.py").write_text(
        "def add(group):\n    group.command('hello', run, 'say hello').add_argument('--to')\n\n\n"
        "def run(args, app):\n    print('hello', args.to, args.json, app is not None)\n    return 0\n")
    monkeypatch.setattr(loopmath.cmd.ui, "__path__", [str(tmp_path)])
    try:
        assert cmd.main(["ui", "hello", "--to", "ana"], build()) == 0
        assert capsys.readouterr().out == "hello ana False True\n"
        assert cmd.main(["ui"], build()) == 1
    finally:
        sys.modules.pop("loopmath.cmd.ui.hello", None)


def test_a_group_is_one_command_at_most():
    import argparse

    group = Group("x", argparse.ArgumentParser())
    group.default(print)
    with pytest.raises(ValueError):
        group.default(print)


def test_help_loads_no_station(tmp_path):
    code = ("import sys, loopmath.cmd as c\n"
            "try:\n    c.main(['--help'])\nexcept SystemExit:\n    pass\n"
            "print([m for m in sys.modules if m.startswith(('numpy', 'scipy', 'loopmath.contracts', 'loopmath.app', "
            "'loopmath.ocp', 'loopmath.harness'))])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip().splitlines()[-1] == "[]"


def test_the_module_runs(tmp_path):
    got = subprocess.run([sys.executable, "-m", "loopmath.cmd", "guide", "--home", str(tmp_path)], capture_output=True,
                         text=True)
    assert got.returncode == 0 and "check" in got.stdout and got.stderr == ""
    got = subprocess.run([sys.executable, "-m", "loopmath.cmd", "route", "--home", str(tmp_path)], capture_output=True,
                         text=True)
    assert got.returncode == 1 and "route needs a command" in got.stderr


def test_a_file_with_a_member_given_twice_is_refused(tmp_path):
    from loopmath.cmd.common import Stop, read_json

    good = tmp_path / "good.json"
    good.write_text('{"a": {"usd": 1}, "b": {"usd": 2}, "c": [{"usd": 3}, {"usd": 4}]}')
    assert read_json(str(good)) == {"a": {"usd": 1}, "b": {"usd": 2}, "c": [{"usd": 3}, {"usd": 4}]}
    for text, says in (('{"budget": {"usd": 10, "usd": 100}}', "'usd' is given twice"),
                       ('{"goal": 1, "goal": 1}', "'goal' is given twice"),
                       ('{"a": [{"b": {"x": 1, "y": 2, "x": 1}}]}', "'x' is given twice"),
                       ('{"a": ' + "[" * 400_000 + "]" * 400_000 + "}", "nested deeper than 100"),
                       ('{"a": NaN}', "NaN"), ('{"a": 1', "not JSON")):
        bad = tmp_path / "bad.json"
        bad.write_text(text)
        with pytest.raises(Stop) as stopped:
            read_json(str(bad))
        assert says in str(stopped.value) and str(bad) in str(stopped.value)


def test_the_lines_of_a_file_are_read_with_no_byte_changed(tmp_path):
    """A line with bytes that are no text is given as text, which the log refuses by itself. It is never read as a
    line that says something else."""
    from loopmath.cmd.common import read_lines

    row, score = testing.a_row("r-1"), testing.a_score("s-1", "r-1")
    data = (json.dumps(row).encode() + b"\n" + b'{"id": "s-\xff", "judge": "j"}\n\n  \n'
            + b'{"x": ' + b"[" * 400_000 + b"]" * 400_000 + b"}\n" + b"not json\n" + json.dumps(score).encode())
    path = tmp_path / "rows.jsonl"
    path.write_bytes(data)
    found = read_lines(str(path))
    assert found[0] == row and found[-1] == score and len(found) == 5
    assert all(isinstance(x, str) for x in found[1:4]) and found[3] == "not json"
    assert found[1].startswith('{"id": "s-') and "\ufffd" not in json.dumps(found[0])
    report = build({"log": "fake"}).log.append(found)
    assert [i.status for i in report.items] == ["written", "refused", "refused", "refused", "written"]


def test_a_log_that_cannot_be_written_ends_the_command_with_words(capsys):
    from loopmath.cmd.common import Stop, append
    from loopmath.contracts import fakes

    class Full(fakes.FakeLog):
        def append(self, new, expect=None):
            raise OSError(28, "No space left on device")

    with pytest.raises(Stop) as stopped:
        append(SimpleNamespace(json=True), build({"log": Full}), [testing.a_row("r-1")])
    assert "the log cannot be written: No space left on device" in str(stopped.value)
    assert stopped.value.code == 1 and "again" in stopped.value.hint and not capsys.readouterr().out


@pytest.mark.parametrize("json_mode", [False, True])
def test_a_folder_that_cannot_be_read_ends_any_command_with_words(tmp_path, capsys, json_mode):
    """A command of a lane may meet the error where no helper of `common` stands in between."""
    from loopmath.contracts import fakes

    class Shut(fakes.FakeLog):
        def snapshot(self):
            raise PermissionError(13, "Permission denied", "/somewhere/log/a.jsonl")

    app = build({"log": Shut, "store": "fake"}, home=tmp_path / "home")
    assert cmd.main(["describe", *(["--json"] if json_mode else [])], app=app) == 1
    out, err = capsys.readouterr()
    said = json.loads(out)["error"] if json_mode else err
    assert "/somewhere/log/a.jsonl: Permission denied" in said and "Traceback" not in out + err
    assert json_mode or (err.startswith("error: ") and "hint: " in err)


def test_the_application(monkeypatch):
    from loopmath import app as application
    from loopmath.contracts import fakes

    class Mine(fakes.FakePolicy):
        pass

    monkeypatch.delitem(application.REAL, "policy", raising=False)
    with pytest.raises(NotReal):
        build({"policy": "real"})
    assert type(build().policy) is fakes.FakePolicy
    monkeypatch.setitem(application.REAL, "policy", Mine)
    assert type(build().policy) is type(build({"policy": "real"}).policy) is Mine
    assert type(build({"policy": "fake"}).policy) is fakes.FakePolicy
    with pytest.raises(ValueError):
        build({"polciy": "fake"})
    with pytest.raises(ValueError):
        build({"policy": "other"})
    app = build()
    assert app.at() is app and app.log is app.log and app.at("/x").log is not app.log


def test_an_application_fits_an_unchanged_log_once(tmp_path, capsys):
    """A station that was made on the spot has one name in every command of one application."""
    from loopmath.contracts import fakes

    home, calls = tmp_path / "home", []

    class Counting(fakes.FakeScorer):
        def score(self, given):
            calls.append(1)
            return super().score(given)

    app = build({"log": fakes.FakeLog, "store": fakes.FakeStore, "scorer": lambda: Counting()})
    testing.define(app.at(home), TRUTH, PLAN)
    run = Shell(app, capsys, tmp_path)
    ids = {run.json("next", "--home", home)["id"] for _ in range(3)}
    assert len(ids) == 1 and len(calls) == 1
    other = Shell(build({**app.use, "scorer": lambda: Counting()}), capsys, tmp_path)
    assert other.json("next", "--home", home)["id"] in ids and len(calls) == 2, "another application's is another"
