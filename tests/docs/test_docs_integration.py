"""`docs/integration.md` and its example under `docs/examples/integration/`, held to the code.

- every line of every `sh` block of the guide runs, in order, in a copy of the example folder, and exits 0. A
  `loopmath` line runs the command line of 0.5 in this process, on an application from `app.build`; a `python` line
  runs this interpreter, with `LOOPMATH` set to this command line, so the loop calls the same loopmath;
- a block marked `<!-- output -->` is the standard output of the line above it. In a shown output, `...` stands for
  what differs from one machine to the next: an answer's id, a decision's id and the stamp of the log;
- the example log `runs.jsonl` is what the guide's commands write, byte for byte, and the loop ends with the verdict
  the guide says;
- a `json` block is a row of the example log, or a score line on one of its runs. The correction the guide shows,
  recorded, takes the place of the row's score, and the run and its dollars still count once;
- the loop started again after it stopped makes no run, and the adapter run again gives the same rows. Started
  again after a run ended but before it was recorded, the loop records that run's saved result first and does not
  make the run again, also when the budget was spent in between.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

import loopmath
from loopmath import cmd
from loopmath.app import build
from loopmath.contracts.lines import check_line
from loopmath.eval import contracts as C
from loopmath.eval.quality import compile_value

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "integration.md"
EX = ROOT / "docs" / "examples" / "integration"
TEXT = DOC.read_text(encoding="utf-8")
SOURCES = ("runner.py", "adapter.py", "loop.py", "tasks.jsonl", "experiment.json")
AT = "2026-11-02T08:00:00+00:00"  # the define line's time, so that the log is the same on every machine
SRC = str(Path(loopmath.__file__).parents[1])


def blocks(text: str = TEXT) -> list[tuple[str, str, str]]:
    """Each fenced block of the guide: its language, the comment line right above it (or ""), and its body."""
    found, lines, at = [], text.splitlines(), 0
    while at < len(lines):
        if lines[at].startswith("```"):
            end = next(i for i in range(at + 1, len(lines)) if lines[i].startswith("```"))
            mark = next((lines[i] for i in range(at - 1, -1, -1) if lines[i].strip()), "") if at else ""
            found.append((lines[at][3:].strip(), mark if mark.startswith("<!--") else "",
                          "\n".join(lines[at + 1:end]) + "\n"))
            at = end
        at += 1
    return found


def env(home: Path) -> dict[str, str]:
    """The environment of a `python` line: this loopmath, on the walk's root folder."""
    return {**os.environ, "PYTHONPATH": SRC, "PYTHONDONTWRITEBYTECODE": "1", "LOOPMATH_HOME": str(home),
            "LOOPMATH_NO_UPDATE_CHECK": "1", "LOOPMATH": shlex.join([sys.executable, "-m", "loopmath.cmd"])}


def run_line(line: str, work: Path, home: Path) -> tuple[int, str, str]:
    """One command line of the guide, run in `work`: (exit, standard output, standard error). A `> FILE` at its end
    writes the output there, as the shell would."""
    line, _, into = line.partition(" > ")
    words = shlex.split(line)
    if words[0] == "python":
        done = subprocess.run([sys.executable, *words[1:]], cwd=work, env=env(home), capture_output=True, text=True)
        code, out, err = done.returncode, done.stdout, done.stderr
    else:
        assert words[0] == "loopmath", line
        outs, errs = io.StringIO(), io.StringIO()
        try:
            with contextlib.redirect_stdout(outs), contextlib.redirect_stderr(errs):
                code = cmd.main(words[1:], build(home=home))
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else 1
        out, err = outs.getvalue(), errs.getvalue()
    if into:
        (work / into.strip()).write_text(out, encoding="utf-8")
        out = ""
    return code, out, err


def load(name: str) -> types.ModuleType:
    """An example script as a module, without running its command line."""
    spec = importlib.util.spec_from_file_location(f"integration_example_{name}", EX / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def walk(tmp_path_factory):
    """Every `sh` block of the guide, run once in a copy of the example folder with an empty log: `work`, `home`, and
    for each block its language, its mark, its body and what its lines gave."""
    root = tmp_path_factory.mktemp("integration")
    work, home = root / "example", root / "home"
    work.mkdir()
    home.mkdir()
    (home / "config.toml").write_text('[log]\nwriter = "example"\n', encoding="utf-8")
    for name in SOURCES:
        shutil.copy(EX / name, work / name)
    ran = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("HOME", str(root / "user-home"))
        patch.setenv("LOOPMATH_HOME", str(home))
        patch.setattr("loopmath.cmd.common.now", lambda: AT)
        patch.chdir(work)
        for language, mark, body in blocks():
            lines = [line for line in body.splitlines() if line.strip()] if language == "sh" else []
            ran.append((language, mark, body, [(line, *run_line(line, work, home)) for line in lines]))
    return types.SimpleNamespace(work=work, home=home, ran=ran, lines=[got for *_, gots in ran for got in gots])


def shown_matches(shown: str, got: str) -> bool:
    """Whether a shown output is what was printed, `...` standing for any text within a line."""
    pattern = "".join(".+?" if part == "..." else re.escape(part) for part in re.split(r"(\.\.\.)", shown))
    return re.fullmatch(pattern, got, re.S) is not None and shown.count("\n") == got.count("\n")


def test_every_command_in_the_guide_runs(walk):
    assert len(walk.lines) >= 8
    for line, code, _out, err in walk.lines:
        assert code == 0, f"{line}: exit {code}: {err[-600:]}"
    shown = " ".join(line for line, *_ in walk.lines)
    for command in ("loopmath experiment define", "python loop.py", "loopmath next", "python adapter.py",
                    "loopmath record add", "loopmath next act", "loopmath next --experiment plan-first --check"):
        assert command in shown, f"the guide runs no {command}"


def test_an_output_block_is_the_output_of_the_line_above_it(walk):
    marked = 0
    for (_, _, _, ran), (language, mark, body, _) in zip(walk.ran, walk.ran[1:]):
        if mark == "<!-- output -->":
            assert language == "text" and ran, "an output block follows a block of commands"
            assert shown_matches(body, ran[-1][2]), f"{ran[-1][0]}\nshown:\n{body}\nprinted:\n{ran[-1][2]}"
            marked += 1
    assert marked >= 5


def test_the_shown_output_check_holds_a_line_to_its_text():
    assert shown_matches("answer      ans_...\n", "answer      ans_5cfad4303731\n")
    assert not shown_matches("answer      ans_...\n", "answer      ans_5cfad4303731\nmore\n")
    assert not shown_matches("sure        0.983\n", "sure        0.984\n")


def test_the_example_log_is_what_the_commands_write_byte_for_byte(walk):
    assert (walk.work / "runs.jsonl").read_bytes() == (EX / "runs.jsonl").read_bytes()
    rows = [json.loads(line) for line in (EX / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 34 == len(list((walk.work / "out" / "results").glob("*.json")))
    assert sum(row["status"] == "failed" for row in rows) == 2 == sum("replaces" in row for row in rows)
    assert sum(row["cost"]["usd"] is None for row in rows) == 1


def test_the_loop_ends_with_the_verdict_the_guide_says(walk):
    answer = json.loads(run_line("loopmath next --experiment plan-first --json", walk.work, walk.home)[1])
    assert answer["action"] == "stop"
    assert (answer["stop"]["verdict"], answer["stop"]["candidate"]) == ("adopt", "cand")
    assert "after 34 of the 40 runs" in " ".join(TEXT.split())
    assert answer["budget"]["runs_left"] == 6


def test_the_loop_started_again_makes_no_run_and_the_adapter_gives_the_same_rows(walk):
    done = subprocess.run([sys.executable, "loop.py", "plan-first", "out/results"], cwd=walk.work, env=env(walk.home),
                          capture_output=True, text=True)
    assert (done.returncode, done.stdout) == (0, "stop: adopt cand\n"), done.stderr
    again = subprocess.run([sys.executable, "adapter.py", "out/results"], cwd=walk.work, env=env(walk.home),
                           capture_output=True, text=True)
    assert again.stdout.encode("utf-8") == (EX / "runs.jsonl").read_bytes()


def test_json_examples_match_the_files_they_describe():
    rows = {json.loads(line)["id"]: line for line in (EX / "runs.jsonl").read_text(encoding="utf-8").splitlines()}
    found = [(mark, body) for language, mark, body in blocks() if language == "json"]
    assert len(found) == 5
    for mark, body in found:
        line = json.loads(body)
        if mark == "<!-- judges.json -->":
            [script] = C.validate_judges(line)["judges"]
            assert script["kind"] == "command"
        elif mark == "<!-- value.json -->":
            rubric = C.validate_rubric({"schema": C.SCHEMA_RUBRIC, "id": "answer", "version": "1",
                                        "steps": ["draft", "final"], "components": [
                                            {"id": "coverage", "scale": {"kind": "fraction"}, "applies_to": ["draft"]},
                                            {"id": "quality", "scale": {"kind": "fraction"}}]})
            value = compile_value(C.validate_value(line), C.dimensions(rubric))
            assert value.gate_labels == ["draft/coverage"]
            assert value.value([[0.75, 0.9], [0.8, 0.9]]).tolist() == [0, 0.9]
        elif line.get("kind") == "score":
            assert line["run"] in rows and check_line(line) == [], check_line(line)
        else:
            assert body.strip() == rows[line["id"]]


def test_the_correction_the_guide_shows_replaces_the_score_and_counts_the_run_once(walk, tmp_path):
    fixes = [json.loads(body) for language, _, body in blocks() if language == "json" and '"replaces"' in body]
    assert len(fixes) == 1 and fixes[0]["kind"] == "score"
    fix = fixes[0]
    home = tmp_path / "home"
    shutil.copytree(walk.home, home)
    (tmp_path / "fix.jsonl").write_text(json.dumps(fix) + "\n", encoding="utf-8")
    before = json.loads(run_line("loopmath next --experiment plan-first --json", walk.work, home)[1])
    assert run_line(f"loopmath score add {tmp_path / 'fix.jsonl'}", walk.work, home)[0] == 0
    after = json.loads(run_line("loopmath next --experiment plan-first --json", walk.work, home)[1])
    assert after["spent"] == before["spent"]
    shown = json.loads(run_line("loopmath score show --experiment plan-first --json", walk.work, home)[1])
    run = next(r for r in shown["runs"] if r["id"] == fix["run"])
    used = {reading["id"]: reading["used"] for reading in run["readings"]}
    assert used == {fix["replaces"]: False, fix["id"]: True}
    assert run["quality"] == pytest.approx(fix["value"])
    assert f"from 0.625 to {fix['value']}" in " ".join(TEXT.split())


def test_the_loop_started_again_reads_a_saved_result_and_does_not_make_the_run_again(tmp_path):
    work, home = tmp_path / "example", tmp_path / "home"
    work.mkdir()
    home.mkdir()
    (home / "config.toml").write_text('[log]\nwriter = "example"\n', encoding="utf-8")
    for name in SOURCES:
        shutil.copy(EX / name, work / name)
    results = work / "out" / "results"
    results.mkdir(parents=True)
    assert run_line(f"loopmath experiment define --file {work / 'experiment.json'}", work, home)[0] == 0
    first = json.loads(run_line("loopmath next --experiment plan-first --json", work, home)[1])["runs"][0]
    saved = load("runner").launch(first, results)  # the run ended, and the loop stopped before it was recorded
    marked = {**json.loads(saved.read_text(encoding="utf-8")), "made": "before the restart"}
    saved.write_text(json.dumps(marked), encoding="utf-8")
    done = subprocess.run([sys.executable, "loop.py", "plan-first", "out/results"], cwd=work, env=env(home),
                          capture_output=True, text=True)
    assert (done.returncode, done.stdout.splitlines()[-1]) == (0, "stop: adopt cand"), done.stderr
    assert json.loads(saved.read_text(encoding="utf-8")) == marked
    assert not list(results.glob("*.part"))


def test_a_restart_records_the_saved_results_before_it_asks_what_to_run(tmp_path):
    assert "record the results saved before a restart, then ask `next`" in " ".join(TEXT.split())
    work, home = tmp_path / "example", tmp_path / "home"
    work.mkdir()
    home.mkdir()
    (home / "config.toml").write_text('[log]\nwriter = "example"\n', encoding="utf-8")
    for name in SOURCES:
        shutil.copy(EX / name, work / name)
    given = {**json.loads((EX / "experiment.json").read_text(encoding="utf-8")), "budget": {"usd": 10, "runs": 40}}
    (work / "experiment.json").write_text(json.dumps(given), encoding="utf-8")
    results = work / "out" / "results"
    results.mkdir(parents=True)
    assert run_line(f"loopmath experiment define --file {work / 'experiment.json'}", work, home)[0] == 0
    one, two = json.loads(run_line("loopmath next --experiment plan-first --json", work, home)[1])["runs"][:2]
    runner, adapter = load("runner"), load("adapter")
    rows = [adapter.to_row(json.loads(runner.launch(run, results).read_text(encoding="utf-8"))) for run in (one, two)]
    (work / "one.jsonl").write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
    assert run_line(f"loopmath record add {work / 'one.jsonl'}", work, home)[0] == 0  # stopped before the second
    late = {"schema": "loopmath.log/0.1", "kind": "score", "id": "late-1", "run": one["id"], "judge": "outcome",
            "name": "quality", "value": 0.5, "scale": "fraction", "at": "2026-11-03T09:00:00+00:00",
            "cost": {"usd": 10}}  # a late reading spends the budget
    (work / "late.jsonl").write_text(json.dumps(late) + "\n", encoding="utf-8")
    assert run_line(f"loopmath score add {work / 'late.jsonl'}", work, home)[0] == 0
    done = subprocess.run([sys.executable, "loop.py", "plan-first", "out/results"], cwd=work, env=env(home),
                          capture_output=True, text=True)
    assert done.returncode == 0 and done.stdout.startswith("stop: "), done.stderr
    log = "".join(path.read_text(encoding="utf-8") for path in (home / "log").glob("*.jsonl"))
    assert two["id"] in log
    spent = json.loads(run_line("loopmath next --experiment plan-first --json", work, home)[1])["spent"]
    assert spent["runs_usd"] == pytest.approx(rows[0]["cost"]["usd"] + rows[1]["cost"]["usd"])


def test_the_adapter_copies_the_ticket_and_writes_null_for_unknown_dollars(tmp_path):
    adapter, runner = load("adapter"), load("runner")
    ticket = {"id": "run_000000000001", "experiment": "plan-first", "task_id": "parse-dates", "arm": "cand",
              "parts": {"prompt": "plan-first"}, "pair": "parse-dates#1", "purpose": "search",
              "chosen": {"by": "plan", "p": None, "predicted": None}, "replaces": None, "judges": ["outcome"],
              "person": False}
    row = adapter.to_row(json.loads(runner.launch(ticket, tmp_path).read_text(encoding="utf-8")))
    assert {key: row[key] for key in ("id", "experiment", "task_id", "arm", "pair", "chosen")} == \
        {key: ticket[key] for key in ("id", "experiment", "task_id", "arm", "pair", "chosen")}
    assert "replaces" not in row and row["status"] in ("done", "failed")
    assert row["cost"]["usd"] is None or row["cost"]["usd"] > 0
