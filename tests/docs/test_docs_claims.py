"""What the guides, the README and `docs/integration.md` say a command does, held to what it does.

Each test reads a page's words and runs the command line of 0.5 in this process, on a root folder of its own, to
show that the words hold: failed runs and the score's direction, the parts of a handed out run and of a candidate
with none, readings of several calls and their correction, rows the experiment does not list, what a shared file
holds, taking work, two takes at once, the forms of an outcome, a made up study's fit and the two kinds of label
plan, what a rebuild makes, the exit codes, and a finish of live work.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shlex
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from doc_texts import PLACEHOLDER, commands
from loopmath import cmd
from loopmath.app import build
from loopmath.contracts import project, testing
from loopmath.contracts import readings as rd
from loopmath.contracts.canon import canonical
from loopmath.contracts.experiment import EXPERIMENT_KEY, from_input
from loopmath.skill import guide

ROOT = Path(__file__).resolve().parents[2]
README = (ROOT / "README.md").read_text(encoding="utf-8")
INTEGRATION = (ROOT / "docs" / "integration.md").read_text(encoding="utf-8")
CHANGELOG = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
AT, END = "2026-11-25T10:00:00-08:00", "2026-11-25T10:02:00-08:00"


def flat(text: str) -> str:
    """A text with its line breaks and runs of spaces as single spaces, so that a phrase can wrap."""
    return " ".join(text.split())


def page(topic: str) -> str:
    return flat(guide.guide_text(topic))


def lm(home: Path, *argv: str) -> tuple[int, str, str]:
    """One command, on an application built afresh on `home`: (exit, standard output, standard error)."""
    outs, errs = io.StringIO(), io.StringIO()
    try:
        with contextlib.redirect_stdout(outs), contextlib.redirect_stderr(errs):
            code = cmd.main(list(argv), build(home=home))
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
    return code, outs.getvalue(), errs.getvalue()


def js(home: Path, *argv: str) -> dict:
    code, out, err = lm(home, *argv, "--json")
    assert code == 0, f"{argv}: exit {code}: {err}"
    return json.loads(out)


def write(path: Path, lines: list[dict]) -> str:
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    return str(path)


def experiment(**over) -> dict:
    given = {"id": "x1", "tasks": {"ids": [f"t{i}" for i in range(1, 7)]},
             "candidates": [{"name": "old", "base": True, "parts": {"prompt": "v1"}},
                            {"name": "new", "parts": {"prompt": "v2"}}],
             "goal": {"kind": "best_under_cost", "score": "quality"},
             "scoring": [{"name": "quality", "scale": "fraction"}], "budget": {"runs": 24}}
    return {**given, **over}


def define(home: Path, given: dict) -> list[dict]:
    """Define the experiment and return the runs `next` hands out first."""
    home.mkdir(parents=True, exist_ok=True)
    (home / "input.json").write_text(json.dumps(given), encoding="utf-8")
    assert lm(home, "experiment", "define", "--file", str(home / "input.json"))[0] == 0
    return js(home, "next", "--experiment", given["id"])["runs"]


def row(run: dict, outcome: dict | None = None, usd: float | None = 0.1, status: str = "done", **over) -> dict:
    out = {"schema": "loopmath.harness-runs/0.1", **{key: run[key] for key in ("id", "experiment", "task_id", "arm",
                                                                                "pair", "chosen")},
           "status": status, "cost": {"usd": usd}, "started_at": AT, "ended_at": END}
    if run.get("replaces"):
        out["replaces"] = run["replaces"]
    if outcome is not None:
        out["outcome"] = outcome
    return {**out, **over}


def record(home: Path, rows: list[dict]) -> tuple[int, str, str]:
    return lm(home, "record", "add", write(home / "rows.jsonl", rows))


def shown(home: Path, experiment_id: str = "x1") -> dict:
    """`score show` of the experiment, by run id."""
    return {run["id"]: run for run in js(home, "score", "show", "--experiment", experiment_id)["runs"]}


def test_failed_gives_no_quality_counts_its_dollars_and_hands_the_key_out_again(tmp_path):
    for words in (page("check"), page("files"), flat(INTEGRATION)):
        assert "gives no quality" in words and "dollars count as spent" in words and "at most 3 times" in words
    assert "This version sets no rule for a run that hits a limit of turns, time or money" in page("check")
    assert "This version sets no rule for a run that hits a limit of turns, time or money" in flat(INTEGRATION)
    assert "the run is `done`, with the lowest score" not in flat(INTEGRATION)
    home = tmp_path / "home"
    first = define(home, experiment())[0]
    assert record(home, [row(first, status="failed", usd=0.4)])[0] == 0
    answer = js(home, "next", "--experiment", "x1")
    assert answer["spent"]["runs_usd"] == pytest.approx(0.4)
    again = [run for run in answer["runs"] if run["replaces"] == first["id"]]
    assert len(again) == 1 and (again[0]["task_id"], again[0]["arm"]) == (first["task_id"], first["arm"])
    assert first["id"] not in shown(home) or shown(home)[first["id"]].get("quality") is None


def test_a_run_is_accepted_at_accept_at_or_better_in_the_score_s_direction(tmp_path):
    for words in (page("check"), page("files")):
        assert "at `accept_at` or better: at or above it when higher is better, at or below it when" in words
    assert "a run is accepted at `accept_at` or above" not in page("check")
    given = experiment(goal={"kind": "cost_per_accepted", "score": "quality", "accept_at": 2},
                       scoring=[{"name": "quality", "scale": "linear", "range": [1, 5], "better": "lower"}])
    line = from_input(given)["flow"]["ext"][EXPERIMENT_KEY]["goal"]["accept_at"]  # on 0 to 1, higher better
    home = tmp_path / "home"
    runs = define(home, given)[:4]
    values = dict(zip((run["id"] for run in runs), (1, 2, 3, 5)))
    rows = [row(run, {"score": values[run["id"]], "scale": "linear", "range": [1, 5], "better": "lower"})
            for run in runs]
    assert record(home, rows)[0] == 0
    accepted = {values[ident]: run["quality"] >= line - 1e-12 for ident, run in shown(home).items()}
    assert accepted == {1: True, 2: True, 3: False, 5: False}  # the rule of state.run_rows, on the qualities used


def test_a_handed_out_run_lists_only_the_candidate_s_own_parts(tmp_path):
    assert "and then a part it does not list is the base's" in page("check")
    assert "When a candidate lists parts, a part it does not list is the base's" in page("files")
    assert "A candidate that lists parts takes the base's for a part it does not list" in flat(INTEGRATION)
    assert "run the base's parts with" in page("check") and "run the base's parts with" in page("files")
    given = experiment(candidates=[{"name": "old", "base": True, "parts": {"model": "m-1", "prompt": "v1"}},
                                   {"name": "new", "parts": {"prompt": "v2"}}])
    runs = define(tmp_path / "home", given)
    parts = {run["arm"]: run["parts"] for run in runs}
    assert parts == {"old": {"model": "m-1", "prompt": "v1"}, "new": {"prompt": "v2"}}


def test_a_candidate_that_lists_no_parts_is_a_config_of_its_own(tmp_path):
    for words in (page("check"), page("files"), flat(INTEGRATION)):
        assert "the config named in `arm` as it is, with nothing of the base's" in words
    assert "A candidate that lists no parts is a config of its own" in page("check") and \
        "A candidate that lists no parts is a config of its own" in page("frontier")
    assert "a candidate that lists none is a config of its own" in page("files")
    given = experiment(candidates=[{"name": "std", "base": True, "parts": {"model": "m-1", "prompt": "standard"}},
                                   {"name": "boxed"}])
    runs = define(tmp_path / "home", given)
    assert {run["arm"]: run["parts"] for run in runs} == {"std": {"model": "m-1", "prompt": "standard"}, "boxed": {}}
    rests = js(tmp_path / "home", "next", "--experiment", "x1")["rests_on"]["candidates"]
    assert rests["boxed"]["pooled_with"] == [] and rests["std"]["pooled_with"] == []  # not the base under a name


def test_readings_of_different_calls_are_pooled_and_within_one_call_the_newest_is_used(tmp_path):
    assert "The readings of different calls are pooled: each counts toward the run's quality" in page("late-scores")
    assert "Within one call, rubric and criterion, a newer reading takes the place of the older" in \
        page("late-scores")
    assert "Readings of different calls of a judge are pooled" in page("files")
    assert "Both are kept; the newest is used" not in page("late-scores")
    home = tmp_path / "home"
    runs = define(home, experiment(judges=[{"id": "j1", "by": "model", "score": "quality"}]))[:2]
    assert record(home, [row(run) for run in runs])[0] == 0
    one, two = runs[0]["id"], runs[1]["id"]

    def reading(ident: str, run: str, value: float, call: str, at: str) -> dict:
        return {"schema": "loopmath.log/0.1", "kind": "score", "id": ident, "run": run, "judge": "j1",
                "name": "quality", "value": value, "scale": "fraction", "at": at, "call": call}

    lines = [reading("s1", one, 0.2, "c1", "2026-11-25T11:00:00-08:00"),
             reading("s2", one, 0.8, "c2", "2026-11-25T11:01:00-08:00"),
             reading("s3", two, 0.2, "c1", "2026-11-25T11:00:00-08:00"),
             reading("s4", two, 0.8, "c1", "2026-11-25T11:01:00-08:00")]
    assert lm(home, "score", "add", write(home / "scores.jsonl", lines))[0] == 0
    runs_shown = shown(home)
    used = {r["id"]: r["used"] for run in runs_shown.values() for r in run["readings"]}
    assert (used["s1"], used["s2"]) == (True, True)
    assert runs_shown[one]["quality"] == pytest.approx(0.5)
    assert (used["s3"], used["s4"]) == (False, True)
    assert runs_shown[two]["quality"] == pytest.approx(0.8)


def test_a_correction_copies_the_call_rubric_and_criterion_of_the_reading_it_corrects(tmp_path):
    words = page("late-scores")
    assert "with that reading's `call`, `rubric` and `criterion` when it has them" in words
    assert "drops the 0.2 too, and quality is 0.6, not 0.4" in words
    assert "Copy that reading's `call`, `rubric` and `criterion` beside it, when it has them" in page("files")
    assert "the `call`, `rubric` and `criterion` of the reading it corrects" in page("files")
    assert "reading's `call`, `rubric` and `criterion` when it has them. A score that came on the row has none of " \
        "them" in flat(INTEGRATION)
    home = tmp_path / "home"
    runs = define(home, experiment(judges=[{"id": "j1", "by": "model", "score": "quality"}]))[:2]
    assert record(home, [row(run) for run in runs])[0] == 0

    def reading(ident: str, run: str, value: float, at: str, **more) -> dict:
        return {"schema": "loopmath.log/0.1", "kind": "score", "id": ident, "run": run, "judge": "j1",
                "name": "quality", "value": value, "scale": "fraction", "at": at, **more}

    lines = []
    for n, run in enumerate((runs[0]["id"], runs[1]["id"])):
        lines += [reading(f"a{n}", run, 0.2, "2026-11-25T11:00:00-08:00"),
                  reading(f"b{n}", run, 0.8, "2026-11-25T11:01:00-08:00", call="again", rubric="r-1")]
    lines += [reading("fix0", runs[0]["id"], 0.6, "2026-11-25T12:00:00-08:00", replaces="b0", call="again",
                      rubric="r-1"),
              reading("fix1", runs[1]["id"], 0.6, "2026-11-25T12:00:00-08:00", replaces="b1")]
    assert lm(home, "score", "add", write(home / "scores.jsonl", lines))[0] == 0
    runs_shown = shown(home)
    used = {r["id"]: r["used"] for run in runs_shown.values() for r in run["readings"]}
    assert (used["a0"], used["b0"], used["fix0"]) == (True, False, True)
    assert runs_shown[runs[0]["id"]]["quality"] == pytest.approx(0.4)  # the 0.2 of the other call still counts
    assert (used["a1"], used["b1"], used["fix1"]) == (False, False, True)
    assert runs_shown[runs[1]["id"]]["quality"] == pytest.approx(0.6)  # left out, the call dropped the 0.2 too
    on_row = rd.from_outcome(testing.a_row("run_a", experiment="exp-1", outcome={"score": 0.5}),
                             testing.an_experiment())
    assert [r["id"] for r in on_row] == ["run_a#outcome/outcome/quality"]
    assert not {"call", "rubric", "criterion"} & {key for r in on_row for key in r}  # a score on a row has none


def test_three_kinds_of_row_the_experiment_does_not_list(tmp_path):
    words = flat(INTEGRATION)
    assert "**A candidate the experiment does not list:** the run counts at once" in words
    assert "`next` counts it in `rests_on.undeclared`" in words and "never handed out and can never win" in words
    assert "**A task the experiment does not list:** the run is kept and not used" in words
    assert "**An experiment the log does not hold:** the run waits" in words
    home = tmp_path / "home"
    first = define(home, experiment())[0]
    other = {**first, "pair": "own#1"}
    rows = [row({**other, "id": "run_und000000001", "arm": "ghost", "pair": "own#1"}, {"score": 0.35}),
            row({**other, "id": "run_tsk000000001", "task_id": "t99", "pair": "own#2"}, {"score": 0.4}),
            row({**other, "id": "run_exp000000001", "experiment": "nosuch", "pair": "own#3"}, {"score": 0.4})]
    code, out, _ = record(home, rows)
    assert code == 0 and "written 3" in out
    codes = {problem["code"] for problem in json.loads(lm(home, "record", "check", "--json")[1])["problems"]}
    assert {"candidate_not_listed", "task_not_listed", "waiting_experiment"} <= codes
    rests = js(home, "next", "--experiment", "x1")["rests_on"]
    assert (rests["undeclared"], rests["not used"]) == (1, 1)
    assert "ghost" not in rests["candidates"]


def test_a_shared_file_holds_short_labels_as_written_and_leaves_out_names(tmp_path):
    left = "Left out: experiment names, candidate names and parts, titles, options (which hold commands and flags)"
    for words in (flat(README), page("from-scores")):
        assert left in words and "A private model, workflow or step name that looks like an identifier travels as " \
            "written" in words
        assert "Run, task, repository and slate ids and the organization are always salted hashes" in words
        assert "node and attempt ids are renumbered" in words and "a path never goes in" not in words
        assert "whole slash label" in words and "salted" in words
        assert all(mode in words for mode in ("hash", "`guess`", "`full`"))
        assert "no text, names or paths" not in words
    home = tmp_path / "home"
    given = experiment(id="exp-zq-name", tasks={"ids": ["task-zq-1", "task-zq-2"]},
                       candidates=[{"name": "cand-zq-base", "base": True, "parts": {"prompt": "prompt-zq-a"}},
                                   {"name": "cand-zq-new", "parts": {"prompt": "prompt-zq-b"}}])
    runs = define(home, given)[:2]
    rows = [row(runs[0], {"score": 0.5}, model="model-zq-7"), row(runs[1], {"score": 0.6}, model="zq/models/8")]
    assert record(home, rows)[0] == 0
    code, out, err = lm(home, "prior", "export", "--preview", "--json")
    assert code == 0, err
    assert "model-zq-7" in out  # a short identifier travels as written; a path, as a salted hash
    assert re.search(r'"model": \{"id": "h_[0-9a-f]{16}"\}', json.dumps(json.loads(out)))
    for gone in ("zq/models/8", "models/8", "exp-zq-name", "cand-zq-base", "cand-zq-new", "prompt-zq-a", "prompt-zq-b",
                 "task-zq-1", "task-zq-2", runs[0]["id"], runs[1]["id"], AT, END):
        assert gone not in out, gone
    assert (home / "share" / "salt").is_file()  # the secret of the salted hashes is made in the root folder
    subtypes = ("configs/release.toml", "/etc/release.toml", "my configs/release.toml")
    for n, subtype in enumerate(subtypes):  # runs with an OCP document whose task has a subtype
        ident = f"run_sub00000000{n}"
        doc = project.project_run(testing.a_row(ident), None, rd.of_run(testing.a_row(ident), None, ()),
                                  testing.table())
        doc["run"]["id"], doc["run"]["task"]["subtype"] = ident, subtype
        sha = build(home=home).log.attach(canonical(doc).encode())
        assert record(home, [testing.a_row(ident, outcome={"score": 0.5}, document={"sha256": sha})])[0] == 0
    code, out, err = lm(home, "prior", "export", "--preview", "--json")
    got = set(re.findall(r'"subtype": "([^"]*)"', json.dumps(json.loads(out))))
    assert code == 0 and len(got) == 3, err
    assert all(re.fullmatch(r"h_[0-9a-f]{16}", label) for label in got), got


def test_taking_work_shares_it_only_among_runners_that_read_one_log(tmp_path):
    for words in (page("check"), page("files"), flat(INTEGRATION)):
        assert "`wait.blocking`" in words and "only among runners that write to one" in words
        assert "Runners that write to different folders can be handed the same runs, even when each reads the " \
            "others' folders" in words
        assert "the folders the others write" not in words and "do not meet" not in words
    assert "every runner puts the same writable folder first in `--log`" in page("check").lower()
    assert "every runner puts the same writable folder first in `--log`" in page("files")
    assert "every runner puts the same writable folder first, with `--log DIR`" in flat(INTEGRATION)
    assert "`--take` hands runs to one runner only, among runners that write to one log folder" in flat(CHANGELOG)
    assert "With `--take`, when it took runs, the schema is `loopmath.take/1`" in page("files")
    one, two = tmp_path / "one", tmp_path / "two"
    define(one, experiment())
    define(two, experiment())
    took = js(one, "next", "--experiment", "x1", "--take", "--by", "r1")
    assert took["schema"] == "loopmath.take/1" and took["runs"]
    def keys(runs: list[dict]) -> set[tuple[str, str, str]]:
        return {(run["task_id"], run["arm"], run["pair"]) for run in runs}

    alone = js(two, "next", "--experiment", "x1", "--take", "--by", "r2")
    assert keys(alone["runs"]) == keys(took["runs"])  # a log that does not meet the other: the same work
    joined = js(two, "next", "--experiment", "x1", "--take", "--by", "r3", "--log", str(two / "log"),
                "--log", str(one / "log"))
    assert joined["schema"] == "loopmath.next/1" and joined["action"] == "wait"
    assert set(joined["wait"]["blocking"]) >= {f"{arm}/{task}/{pair}" for task, arm, pair in keys(took["runs"])}
    again = js(one, "next", "--experiment", "x1", "--take", "--by", "r4")
    assert (again["schema"], again["action"]) == ("loopmath.next/1", "wait") and again["wait"]["blocking"]


TAKER = """
import sys, time
from pathlib import Path
from loopmath import cmd
from loopmath.app import build
from loopmath.log import folder

me, other, sync, home, *argv = sys.argv[1:]
sync, append, plan = Path(sync), folder.FolderLog.append, folder.lines.plan_append


def arrived(self, new, expect=None):
    (sync / (me + ".arrived")).touch()
    return append(self, new, expect)


def checked(before, new, once):
    (sync / (me + ".checked")).touch()
    seen, end = None, time.time() + 60
    while time.time() < end and not (sync / (other + ".checked")).exists():
        if (sync / (other + ".arrived")).exists():
            seen = seen or time.time()
            if time.time() - seen > 3:
                break
        time.sleep(0.02)
    return plan(before, new, once)


folder.FolderLog.append, folder.lines.plan_append = arrived, checked
sys.exit(cmd.main(argv, build(home=Path(home))))
"""  # one `next --take` that waits, after it checked the log and before it writes, for the other take to check too


@pytest.mark.parametrize("firsts", [("A", "B"), ("A", "A")])
def test_two_takes_at_once_keep_each_other_out_only_when_they_write_to_one_folder(tmp_path, firsts):
    folders = {"A": tmp_path / "A", "B": tmp_path / "B"}
    (tmp_path / "input.json").write_text(json.dumps(experiment()), encoding="utf-8")
    for made in (tmp_path / "h0", *folders.values()):
        made.mkdir()
    assert lm(tmp_path / "h0", "experiment", "define", "--file", str(tmp_path / "input.json"), "--log",
              str(folders["A"]))[0] == 0
    sync = tmp_path / "sync"
    sync.mkdir()
    takers = []
    for me, other, first in (("r1", "r2", firsts[0]), ("r2", "r1", firsts[1])):
        (tmp_path / me).mkdir()
        (tmp_path / me / "config.toml").write_text(f'[log]\nwriter = "{me}"\n', encoding="utf-8")
        order = sorted(folders, key=lambda name: name != first)  # its first folder, then the other
        logs = [arg for name in order for arg in ("--log", str(folders[name]))]
        takers.append(subprocess.Popen(
            [sys.executable, "-c", TAKER, me, other, str(sync), str(tmp_path / me), "next", "--experiment", "x1",
             "--take", "--by", me, *logs, "--json"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            env={**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1",
                 "LOOPMATH_NO_UPDATE_CHECK": "1"}))
    answers = []
    for taker in takers:
        out, err = taker.communicate(timeout=180)
        assert taker.returncode == 0, err
        answers.append(json.loads(out))
    keys = [{(run["task_id"], run["arm"], run["pair"]) for run in answer.get("runs") or []} for answer in answers]
    if firsts == ("A", "B"):  # each reads both folders and writes to its own: both take the same runs
        assert [a["schema"] for a in answers] == ["loopmath.take/1"] * 2 and keys[0] == keys[1] and keys[0]
    else:  # one folder, one lock: one takes, the other waits on the runs it took
        took, waits = sorted(answers, key=lambda answer: answer["action"])
        assert (took["schema"], waits["schema"], waits["action"]) == ("loopmath.take/1", "loopmath.next/1", "wait")
        held = {f"{run['arm']}/{run['task_id']}/{run['pair']}" for run in took["runs"]}
        assert held and set(waits["wait"]["blocking"]) >= held


def test_the_forms_of_an_outcome_the_files_guide_shows(tmp_path):
    words = page("files")
    assert '`{"score": 0.62, "scale": "fraction", "scores": {"speed": 0.4}}`' in words
    assert "`scores` with no `score` is refused" in words
    assert '`{"accepted": true}` or `{"accepted": false}` records a direct pass or fail.' in words
    assert 'When selected, it counts as one observed run with zero scoring error.' in words
    assert 'The experiment must list its source, which is `by` when given and `outcome` otherwise.' in words
    assert '"by": "ci"' not in words
    home = tmp_path / "home"
    runs = define(home, experiment())[:4]
    assert record(home, [row(runs[0], {"scores": {"quality": 0.62}})])[0] == 1
    rows = [row(runs[0], {"score": 0.62, "scale": "fraction", "scores": {"speed": 0.4}}),
            row(runs[1], {"accepted": True}), row(runs[2], {"accepted": True, "by": "ci"})]
    code, out, err = record(home, rows)
    assert code == 0 and "written 3" in out, err
    runs_shown = shown(home)
    assert runs_shown[runs[0]["id"]]["quality"] == pytest.approx(0.62)
    assert runs_shown[runs[1]["id"]]["quality"] == pytest.approx(1.0)
    assert all(not r["used"] for r in runs_shown.get(runs[2]["id"], {"readings": []})["readings"])


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    """A small made up study, taken in: its root folder, and what a fit without and with `--allow-simulated` gave."""
    home = tmp_path_factory.mktemp("study") / "home"
    home.mkdir()
    assert lm(home, "score", "simulate", "one-component", "--out", str(home.parent / "s1"))[0] == 0
    assert lm(home, "score", "study", "import", str(home.parent / "s1"), "--study", "j1", "--allow-simulated")[0] == 0
    refused = lm(home, "score", "fit", "j1")
    fitted = lm(home, "score", "fit", "j1", "--allow-simulated", "--draws", "500")
    return home, refused, fitted


def test_the_fit_of_a_made_up_study_needs_allow_simulated(study):
    assert "loopmath score fit judges-1 --allow-simulated\n" in guide.guide_text("judges")
    assert "loopmath score fit judges-1\n" not in guide.guide_text("judges")
    home, refused, fitted = study
    assert refused[0] == 1 and "--allow-simulated" in refused[2]
    assert fitted[0] == 0 and "converged: yes" in fitted[1]
    assert lm(home, "score", "judges", "j1")[0] == 0


def test_active_labels_rank_by_what_a_label_teaches_and_pilot_is_a_stratified_sample(study):
    words = page("judges")
    assert "loopmath score labels judges-1 --mode active --n 20 --out plan.json" in guide.guide_text("judges")
    assert "`--mode pilot`, the default, ranks nothing: it is a blind random sample, stratified by" in words
    home, _, _ = study
    plans = {}
    for mode in ("pilot", "active"):
        out = home.parent / f"{mode}.json"
        code, _, err = lm(home, "score", "labels", "j1", "--mode", mode, "--n", "12", "--out", str(out))
        assert code == 0, err
        plans[mode] = json.loads(out.read_text(encoding="utf-8"))["assignments"]
    assert all((one.get("scores") or {}).get("per_minute") is None for one in plans["pilot"])
    figures = {one["kind"]: isinstance((one.get("scores") or {}).get("per_minute"), (int, float))
               for one in plans["active"] if one["kind"] != "repeat"}
    assert figures.get("active") is True


def test_a_rebuild_makes_the_store_and_not_the_settings(tmp_path):
    words = flat(README)
    assert "The store under the root folder is made from the log, and `loopmath self rebuild` makes it again" in words
    assert "Settings in `config.toml` are not in the log, and a rebuild does not bring them back" in words
    assert "Everything else under the root folder is made from the log" not in words
    first, again = tmp_path / "first", tmp_path / "again"
    first.mkdir()
    assert lm(first, "self", "config", "set", "log.writer", "build-3")[0] == 0
    define(first, experiment())
    again.mkdir()
    assert lm(again, "self", "rebuild", "--log", str(first / "log"))[0] == 0
    assert (again / "store").is_dir() and not (again / "config.toml").exists()


def test_exit_2_is_also_a_command_line_that_does_not_parse(tmp_path):
    assert "| 2 | the command line does not parse (an unknown command or option, a missing value, two options " \
           "that exclude each other), or there is no such experiment, candidate, topic or file |" in \
           guide.guide_text("files")
    assert "| 2 | the command line does not parse, such as `--candidate` with no name, or there is no such " \
           "experiment or candidate |" in guide.guide_text("pipeline")
    assert "2 is a command line that does not parse, or a name or file that is not there" in flat(README)
    assert "Any other status is an error: 2 when the command line does not parse" in flat(INTEGRATION)
    home = tmp_path / "home"
    define(home, experiment())
    assert lm(home, "next", "--experiment", "x1", "--check", "--candidate")[0] == 2
    assert lm(home, "next", "--experiment", "missing", "--check")[0] == 2
    assert lm(home, "next", "--experiment", "x1", "--take", "--check")[0] == 2
    (home / "bad.json").write_text(json.dumps({**experiment(id="x2"), "budgett": {"runs": 4}}), encoding="utf-8")
    code, _, err = lm(home, "experiment", "define", "--file", str(home / "bad.json"))
    assert code == 1 and "budgett" in err


def test_the_size_of_an_experiment_as_the_check_guide_shows_it(tmp_path):
    """What the check topic says of `experiment size`, held to each size command it shows, run on the topic's own
    input file: what it answers, where its numbers were measured, that 5% is a target, and that a stated `sure` gets
    no measured promise."""
    text = guide.guide_text("check")
    words = flat(text)
    for said in ("the fewest blocks, one run of each candidate on one task, that found the gain in at least 80% of "
                 "simulated experiments", "For the file above that is 30 blocks, 60 runs, and `budget_runs` is 24",
                 "measured on simulated experiments, for the settings in `docs/error-rates.md`",
                 "5% is a target, not a bound", "gets that line for its verdicts and no measured promise: "
                 "`error_rate`, `blocks` and `runs` are null, and `why` says its error rate and the runs it needs "
                 "are not measured"):
        assert said in words, said
    sized = [shlex.split(command)[1:] for kind, command in commands(text)
             if kind == "sh" and command.startswith("loopmath experiment size")]
    assert len(sized) == 2 and all(argv[-1] == "--json" for argv in sized)
    given = json.loads(re.search(r"```json\n(\{\"id\": \"prompt-v2\".*?)```", text, re.S).group(1))
    home = tmp_path / "home"
    define(home, given)
    for argv in sized:
        said = js(home, *argv[:-1])
        assert (said["blocks"], said["runs"], said["error_rate"], said["sure_stated"]) == (30, 60, 0.05, False), argv
    assert said["budget_runs"] == given["budget"]["runs"] == 24 and said["runs"] > 24
    define(home, {**given, "id": "own-line", "sure": 0.9})
    own = js(home, "experiment", "size", "--experiment", "own-line")
    assert (own["blocks"], own["runs"], own["error_rate"], own["line"]) == (None, None, None, 0.9)
    assert "its error rate and the runs it needs are not measured" in own["why"]


def test_what_the_gain_of_experiment_size_is_under_each_goal(tmp_path):
    """What the check topic says `--gain` is, goal by goal, held to the command: a gain in quality, a rise in the share
    of runs accepted, and under the margin goal nothing read, as the one case measured is sized."""
    words = page("check")
    for said in ("under `best_under_cost` it is the gain in quality to find, on 0 to 1",
                 "under `cost_per_accepted` it is the rise in the share of runs accepted",
                 "under `cheapest_within_margin` it is not read: the command sizes the one case measured, a candidate "
                 "as good as the base and 30% cheaper, and `gain` is null",
                 "Under the other two goals, `gain_read` is the gain of the measured row it read",
                 "under the two goals that read a gain, of the largest gain at or below the one asked"):
        assert said in words, said
    home = tmp_path / "home"
    size = ("experiment", "size", "--candidates", "2")
    margin = [js(home, *size, "--goal", "cheapest_within_margin", "--gain", g) for g in ("0.01", "0.5")]
    assert [(m["gain"], m["blocks"], m["runs"]) for m in margin] == [(None, 30, 60)] * 2
    assert "gain_read" not in margin[0]
    assert "a candidate 30% cheaper and as good" in lm(home, *size, "--goal", "cheapest_within_margin")[1]
    quality = js(home, *size, "--goal", "best_under_cost", "--gain", "0.07")
    assert (quality["gain"], quality["gain_read"]) == (0.07, 0.05)
    accepted = js(home, *size, "--goal", "cost_per_accepted", "--gain", "0.21")
    assert accepted["gain"] == 0.21 and accepted["gain_read"] == 0.2046
    assert "a rise of 0.2046 in the share of runs accepted" in \
        lm(home, *size, "--goal", "cost_per_accepted", "--gain", "0.21")[1]


def test_a_finish_the_live_guide_shows_carries_dollars_and_an_outcome(tmp_path):
    shown = [shlex.split(command) for kind, command in commands(guide.guide_text("live")) if kind == "sh"]
    finishes = [words for words in shown if words[1:3] == ["route", "finish"]]
    assert finishes
    for words in finishes:
        assert "--usd" in words and {"--verified", "--reported", "--score"} & set(words), words
    text = page("live")
    assert "Leave it out only when the cost is not known: the run is still recorded, with its cost unknown" in text
    assert "The answer's `rule` lists in `requires` the verdicts it needs (`tests` by default)" in text
    assert "Under a rule that requires verdicts, such as the default `tests`, a run without one has an unknown " \
        "outcome, and the pick learns nothing of its success" in text
    assert "Without one the run's outcome is unknown" not in text
    assert "The choice `pair` opens two runs; finish each" in text
    home = tmp_path / "home"
    home.mkdir()

    def run(words: list[str], **values: str) -> dict:
        """One command the guide shows, its placeholders filled; the shown command asks for --json itself."""
        argv = [values.get(word, word) for word in words[1:]]
        assert "--json" in argv and not any(PLACEHOLDER.fullmatch(word) for word in argv), argv
        code, out, err = lm(home, *argv)
        assert code == 0, f"{argv}: exit {code}: {err}"
        return json.loads(out)

    def shown_as(group: str, command: str) -> list[str]:
        return next(words for words in shown if words[1:3] == [group, command])

    answer = run(shown_as("route", "pick"), TYPE="feature", REPO="acme/api", TITLE="Add a rate limit")
    assert answer["rule"]["requires"] == ["tests"] and answer["rule"]["score"] is None
    key = next(choice["key"] for choice in answer["choices"] if choice.get("recommended"))

    def started(choice: str) -> list[str]:
        return [r["run"] for r in run(shown_as("route", "start"), PICK=answer["id"], KEY=choice)["runs"]]

    assert len(started("pair")) == 2
    for words in finishes:
        done = run(words, RUN=started(key)[0], X="0.42")
        assert done["usd"] == pytest.approx(0.42) and done["outcome"] in ("accepted", "rejected"), done
        assert done["status"] == (words[words.index("--status") + 1] if "--status" in words else "done")
    bare = lm(home, "route", "finish", "--run", started(key)[0], "--json")
    assert bare[0] == 0 and (json.loads(bare[1])["usd"], json.loads(bare[1])["outcome"]) == (None, "unknown")


def test_under_a_score_target_the_score_alone_decides_a_live_run(tmp_path):
    assert "Under a rule that requires only a score target (`requires` is empty and `score` is set), the score alone " \
        "decides: at the target or better the run is accepted, else rejected, and without the score its outcome is " \
        "unknown" in page("live")
    home = tmp_path / "home"
    home.mkdir()
    answer = js(home, "route", "pick", "--type", "feature", "--repo", "acme/api", "--title", "Speed up the build",
                "--target", "heldout_perf>=2400")
    assert answer["rule"]["requires"] == [] and answer["rule"]["score"]["name"] == "heldout_perf"
    key = next(choice["key"] for choice in answer["choices"] if choice.get("recommended"))
    outcomes = {}
    for value in ("2412", "2400", "2399", None):
        ident = js(home, "route", "start", "--pick", answer["id"], "--choice", key)["runs"][0]["run"]
        score = ["--score", f"heldout_perf={value}"] if value else []
        outcomes[value] = js(home, "route", "finish", "--run", ident, "--usd", "0.42", *score)["outcome"]
    assert outcomes == {"2412": "accepted", "2400": "accepted", "2399": "rejected", None: "unknown"}


def test_the_live_budget_counts_every_run_of_the_period_experiment_runs_included(tmp_path):
    text = page("live")
    assert "It adds up the known costs of every run in the log for the period of the budget (a month by default), " \
        "experiment runs included, not live work alone" in text
    assert "It says what live work spent" not in text
    home = tmp_path / "home"
    home.mkdir()
    assert lm(home, "route", "budget", "--usd", "10")[0] == 0
    first = define(home, experiment())[0]
    now = datetime.now().astimezone().replace(microsecond=0)  # in the period whenever the test runs
    times = {"started_at": (now - timedelta(seconds=1)).isoformat(), "ended_at": now.isoformat()}
    assert record(home, [row(first, {"score": 0.5}, usd=4.0, **times)])[0] == 0
    assert js(home, "self", "status")["runs_of_no_experiment"] == 0  # no live run
    budget = js(home, "route", "budget")
    assert (budget["period"], budget["spent"]["usd"], budget["remaining_usd"]) == ("month", pytest.approx(4.0),
                                                                                  pytest.approx(6.0))
