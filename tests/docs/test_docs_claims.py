"""What the guides, the README and `docs/integration.md` say a command does, held to what it does.

Each test reads a page's words and runs the command line of 0.5 in this process, on a root folder of its own, to
show that the words hold: failed runs and the score's direction, the parts of a handed out run, readings of several
calls, rows the experiment does not list, what a shared file holds, taking work, the forms of an outcome, a made up
study's fit and the two kinds of label plan, what a rebuild makes, and the exit codes.
"""

from __future__ import annotations

import contextlib
import io
import json
import re
from pathlib import Path

import pytest

from loopmath import cmd
from loopmath.app import build
from loopmath.contracts.experiment import EXPERIMENT_KEY, from_input
from loopmath.skill import guide

ROOT = Path(__file__).resolve().parents[2]
README = (ROOT / "README.md").read_text(encoding="utf-8")
INTEGRATION = (ROOT / "docs" / "integration.md").read_text(encoding="utf-8")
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
    for words in (page("check"), page("files"), flat(INTEGRATION)):
        assert "a part the candidate does not list is the base's" in words.lower() \
            or "a part a candidate does not list is the base's" in words.lower()
    assert "run the base's parts with" in page("check") and "run the base's parts with" in page("files")
    given = experiment(candidates=[{"name": "old", "base": True, "parts": {"model": "m-1", "prompt": "v1"}},
                                   {"name": "new", "parts": {"prompt": "v2"}}])
    runs = define(tmp_path / "home", given)
    parts = {run["arm"]: run["parts"] for run in runs}
    assert parts == {"old": {"model": "m-1", "prompt": "v1"}, "new": {"prompt": "v2"}}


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
        assert "node and attempt ids are renumbered" in words and "so a path never goes in as written" in words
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


def test_taking_work_shares_it_only_among_runners_that_read_one_log(tmp_path):
    for words in (page("check"), page("files"), flat(INTEGRATION)):
        assert "`wait.blocking`" in words and "handed the same runs" in words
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


def test_the_forms_of_an_outcome_the_files_guide_shows(tmp_path):
    words = page("files")
    assert '`{"score": 0.62, "scale": "fraction", "scores": {"speed": 0.4}}`' in words
    assert "`scores` with no `score` is refused" in words
    assert '`{"accepted": true}`, a pass or fail, read as 1 or 0, by the judge `outcome`' in words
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
