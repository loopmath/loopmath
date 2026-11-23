"""`docs/integration.md` and its example under `docs/examples/integration/`, held to the code.

The guide tells people how to connect their own agent runner. What it shows is checked here:

- the example log `runs.jsonl` is what the guide's commands write, byte for byte, from the made-up runner and
  the adapter, and running the adapter again adds nothing;
- `loopmath rows check` passes on it;
- every command in an `sh` block of the guide runs, in order, in a copy of the example folder, and exits 0.
  `python` is this interpreter, and `run import` gets `--no-fit` here so that no test starts a background fit;
- a block marked `<!-- output -->` is the standard output of the command above it, and the block marked
  `<!-- stderr: a build that changed -->` is what `rows check` prints when one base run is made on another
  build;
- what the guide says the gate prints on the example, it prints;
- a `json` block is a row of the example log, a `python` block compiles, and each run the guide describes has
  the row it describes;
- the end of every problem the guide lists is one `check_log` gives, and the guide lists every one;
- every `loopmath` command the guide names parses, and every link lands.
"""

from __future__ import annotations

import argparse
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
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

import loopmath
from loopmath import cli
from loopmath import harness_runs as HR

REPO = Path(__file__).parents[2]
DOC = REPO / "docs" / "integration.md"
EX = REPO / "docs" / "examples" / "integration"
TEXT = DOC.read_text(encoding="utf-8")
SOURCES = ("runner.py", "adapter.py", "tasks.jsonl")
GATE = "loopmath gate --runs out/runs.jsonl --base arm:base --cand arm:cand"
DIGEST_A, DIGEST_B = "sha256:" + "a" * 64, "sha256:" + "b" * 64


def lm(*argv: object) -> tuple[int, str, str]:
    """`loopmath ARGV` in this process: the exit code, stdout and stderr."""
    out, err = io.StringIO(), io.StringIO()
    try:
        with redirect_stdout(out), redirect_stderr(err):
            code = cli.main([str(word) for word in argv])
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
    return code, out.getvalue(), err.getvalue()


def blocks(text: str = TEXT) -> list[tuple[str, str, str]]:
    """Each fenced block of the guide: its language, the comment line right above it (or ""), and its body."""
    found, lines, at = [], text.splitlines(), 0
    while at < len(lines):
        if lines[at].startswith("```"):
            end = next(i for i in range(at + 1, len(lines)) if lines[i].startswith("```"))
            mark = lines[at - 1] if at and lines[at - 1].startswith("<!--") else ""
            found.append((lines[at][3:].strip(), mark, "\n".join(lines[at + 1:end]) + "\n"))
            at = end
        at += 1
    return found


def run_line(line: str, work: Path) -> tuple[int, str, str]:
    """One command line of the guide, run in `work`."""
    words = shlex.split(line)
    if words[0] == "python":
        env = {**os.environ, "PYTHONPATH": str(Path(loopmath.__file__).parents[1])}
        done = subprocess.run([sys.executable, *words[1:]], cwd=work, env=env, capture_output=True, text=True)
        return done.returncode, done.stdout, done.stderr
    assert words[0] == "loopmath", line
    if words[1:3] == ["run", "import"]:
        words.append("--no-fit")
    return lm(*words[1:])


def load(name: str) -> types.ModuleType:
    """An example script as a module, without running its command line."""
    spec = importlib.util.spec_from_file_location(f"integration_example_{name}", EX / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def walk(tmp_path_factory):
    """Every `sh` block of the guide, run once in a copy of the example folder that has no run log yet:
    `work`, and for each block its language, its mark and what its lines gave."""
    root = tmp_path_factory.mktemp("integration")
    work = root / "example"
    work.mkdir()
    for name in SOURCES:
        shutil.copy(EX / name, work / name)
    ran = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("HOME", str(root / "user-home"))
        patch.setenv("LOOPMATH_HOME", str(root / "store"))
        patch.chdir(work)
        for language, mark, body in blocks():
            lines = [line for line in body.splitlines() if line.strip()] if language == "sh" else []
            ran.append((language, mark, body, [(line, *run_line(line, work)) for line in lines]))
    return types.SimpleNamespace(work=work, ran=ran, lines=[got for *_, gots in ran for got in gots])


def output_of(walk, line: str) -> str:
    return next(out for shown, _code, out, _err in walk.lines if shown == line)


# ------------------------------------------------------------------------------------------ the example log
def test_the_example_log_is_what_the_commands_write_byte_for_byte(walk):
    built = walk.work / "out" / "runs.jsonl"
    assert built.read_bytes() == (EX / "runs.jsonl").read_bytes()
    assert len(list((walk.work / "out" / "results").glob("*.json"))) == 16 == len(HR.read(built))


def test_running_the_adapter_again_adds_nothing(walk, tmp_path):
    adapter, log = load("adapter"), tmp_path / "runs.jsonl"
    for _ in range(2):
        adapter.main(str(walk.work / "out" / "results"), str(log))
        assert log.read_bytes() == (EX / "runs.jsonl").read_bytes()


def test_rows_check_passes_on_the_example_log():
    path = EX / "runs.jsonl"
    code, out, err = lm("rows", "check", path)
    assert (code, err) == (0, "") and out.splitlines()[0] == f"{path}: 16 rows, no problem"
    report = HR.check_log(HR.read(path))
    assert report["problems"] == []
    assert [(arm["experiment"], arm["arm"], arm["runs"]) for arm in report["arms"]] == [("example-1", "base", 8),
                                                                                       ("example-1", "cand", 8)]


# ------------------------------------------------------------------------------------- the guide's commands
def test_every_command_in_the_guide_runs(walk):
    assert len(walk.lines) >= 9
    for line, code, _out, err in walk.lines:
        assert code == 0, f"{line}: exit {code}: {err[-400:]}"
    shown = " ".join(line for line, *_ in walk.lines)
    for command in ("python runner.py", "python adapter.py", "loopmath rows check", "loopmath gate",
                    "loopmath adapt harness-runs", "loopmath run import"):
        assert command in shown, f"the guide runs no {command}"


def test_an_output_block_is_the_output_of_the_command_above_it(walk):
    marked = 0
    for (_, _, _, ran), (language, mark, body, _) in zip(walk.ran, walk.ran[1:]):
        if mark == "<!-- output -->":
            assert language == "text" and ran, "an output block follows a block of commands"
            assert body == ran[-1][2], ran[-1][0]
            marked += 1
    assert marked >= 1


def test_the_json_output_is_one_object(walk):
    got = json.loads(output_of(walk, "loopmath rows check out/runs.jsonl --json"))
    assert got["schema"] == "loopmath.rows.check/1" and got["ok"] is True
    assert [name for name in got if name not in ("schema", "ok")] == ["file", "rows", "problems", "arms"]
    assert "`loopmath.rows.check/1`, with `file`,\n`rows`, `problems` and `arms`" in TEXT


def test_the_refusal_shown_is_what_a_changed_build_gives(walk, tmp_path, monkeypatch):
    results = tmp_path / "out" / "results"
    shutil.copytree(walk.work / "out" / "results", results)
    changed = results / "payroll-audit.base.2.json"
    result = json.loads(changed.read_text(encoding="utf-8"))
    assert result["config"]["build"] == "r41"
    result["config"]["build"] = "r42"
    changed.write_text(json.dumps(result), encoding="utf-8")
    load("adapter").main(str(results), str(tmp_path / "out" / "runs.jsonl"))
    monkeypatch.chdir(tmp_path)
    code, out, err = lm("rows", "check", "out/runs.jsonl")
    shown = [body for _, mark, body in blocks() if mark == "<!-- stderr: a build that changed -->"]
    assert (code, out) == (1, "") and shown == [err]


def test_the_gate_reads_the_example_as_the_guide_says(walk):
    judge, judge_a = output_of(walk, GATE), output_of(walk, f"{GATE} --rule score:judge_a")
    first, no_cost = "gate: reject the candidate, keep the base", ("2 of 16 runs have no dollar cost, so the gate "
                                                                   "decides on the outcomes alone")
    assert judge.splitlines()[0] == first and f"`{first}`" in TEXT
    assert no_cost in judge and f"`{no_cost}`" in " ".join(TEXT.split())
    assert ", 6 pairs;" in judge and "the 6 pairs left" in TEXT
    assert ", 7 pairs;" in judge_a and "That judge scored 7 pairs." in TEXT


# ---------------------------------------------------------------------------------------- the rows it shows
def test_a_json_block_is_a_row_of_the_example_log():
    rows = HR.read(EX / "runs.jsonl")
    shown = [json.loads(body) for language, _, body in blocks() if language == "json"]
    assert shown and all(row in rows for row in shown)


def test_a_python_block_compiles():
    shown = [body for language, _, body in blocks() if language == "python"]
    assert shown
    for body in shown:
        compile(body, str(DOC), "exec")


def test_each_run_the_guide_describes_has_the_row_it_describes():
    rows = {row["id"]: row for row in HR.read(EX / "runs.jsonl")}
    crash, turns = rows["refund-policy.base.1"], rows["ledger-reconcile.base.2"]
    lost, silent = rows["ledger-reconcile.base.1"], rows["payroll-audit.cand.1"]
    assert (crash["status"], crash["outcome"], crash["cost"]) == ("failed", None, {"complete": False,
                                                                                   "partial_usd": 0.0869})
    assert (turns["status"], turns["outcome"]["score"], turns["cost"]) == ("failed", 0.0, {"usd": 0.108})
    assert turns["outcome"]["scores"] == {"judge_a": 0.0, "judge_b": 0.0}
    assert (lost["status"], lost["outcome"]["score"]) == ("done", 0.6)
    assert lost["cost"] == {"complete": False, "partial_usd": 0.1274}
    assert (silent["outcome"]["score"], silent["outcome"]["scores"]) == (None, {"judge_a": 0.85, "judge_b": None})
    for said in ('`{"complete": false, "partial_usd": 0.0869}`', '`{"complete": false, "partial_usd": 0.1274}`',
                 '`{"judge_a": 0.85, "judge_b": null}`'):
        assert said in TEXT
    # one run of each kind, as the guide says, and every other run is a plain one
    plain = [row for row in rows.values() if row["status"] == "done" and "usd" in row["cost"]
             and row["outcome"]["score"] is not None]
    assert len(rows) == 16 and len(plain) == 12
    for row in plain:
        scores = row["outcome"]["scores"]
        assert row["outcome"]["score"] == round(sum(scores.values()) / 2, 4)                  # rule 4
    for row in rows.values():
        kept = row["ext"]["org.example.runner"]
        assert set(row["cost"]) <= {"usd", "complete", "partial_usd"} and "judges_usd" in kept  # rule 3
        assert row["pair"] == f"{row['task_id']}#{row['id'].rsplit('.', 1)[1]}"
    digests = {arm: {row["harness"]["digest"] for row in rows.values() if row["arm"] == arm}
               for arm in ("base", "cand")}
    assert all(len(found) == 1 for found in digests.values()) and digests["base"] != digests["cand"]  # rule 5


def test_the_digest_covers_the_whole_config():
    adapter = load("adapter")
    result = json.loads((EX / "runs.jsonl").read_text(encoding="utf-8").splitlines()[0])
    base = {"run": "t.base.1", "batch": "b", "job": "t", "repeat": 1, "state": "finished",
            "config": {"name": "base", "model": "m", "prompt": "plain", "tools": ["search"], "build": "r1"},
            "began": result["started_at"], "ended": result["ended_at"], "spend": {"usd": 0.1, "complete": True},
            "judges": {"judge_a": 0.5, "judge_b": 0.7}, "judges_usd": 0.02}
    first = adapter.to_row(base)["harness"]["digest"]
    for member, value in (("model", "m2"), ("prompt", "other"), ("tools", ["search", "calculator"]), ("build", "r2")):
        changed = {**base, "config": {**base["config"], member: value}}
        assert adapter.to_row(changed)["harness"]["digest"] != first, member
    assert adapter.to_row(json.loads(json.dumps(base)))["harness"]["digest"] == first


# ------------------------------------------------------------------------------------ the problems it lists
def _record(digest: str) -> dict:
    return {"schema": "loopmath.harness/0.1", "digest": digest, "factors": []}


def test_the_guide_lists_the_end_of_every_problem():
    logs = [
        [HR.row("t1", id="run-1"), HR.row("t1", id="run-1")],
        [HR.row("t1", id="a", arm="base", harness=_record(DIGEST_A)),
         HR.row("t2", id="b", arm="base", harness=_record(DIGEST_B))],
        [HR.row("t1", id="a", arm="base", harness=_record(DIGEST_A)), HR.row("t2", id="b", arm="base")],
        [HR.row("t1", id="a", arm="base", pair="t1#1"), HR.row("t1", id="b", arm="base", pair="t1#1")],
        [HR.row("t1", id="a", arm="base", pair="p1"), HR.row("t2", id="b", arm="cand", pair="p1")],
    ]
    given = []
    for rows in logs:
        problems = HR.check_log(rows)["problems"]
        assert len(problems) == 1, problems
        given.append(problems[0].rsplit("; ", 1)[1])
    section = TEXT.split("## What `rows check` refuses, and the fix", 1)[1].split("\n## ", 1)[0]
    listed = [line.split("`")[1] for line in section.splitlines() if line.startswith("| `")]
    assert listed == given and len(set(given)) == 5


# ------------------------------------------------------------------------------------------- the text itself
def real_parser() -> argparse.ArgumentParser:
    """The top-level parser, as `cli.main` builds it."""
    class Built(Exception):
        pass

    def grab(self, *args, **kwargs):
        raise Built(self)

    real = argparse.ArgumentParser.parse_args
    argparse.ArgumentParser.parse_args = grab
    try:
        cli.main(["--help"])
    except Built as got:
        return got.args[0]
    finally:
        argparse.ArgumentParser.parse_args = real
    raise AssertionError("cli.main did not build a parser")


def test_every_loopmath_command_named_parses(capsys):
    top = real_parser()
    named = set(re.findall(r"`(loopmath [^`]+)`", TEXT))
    named |= {line for language, _, body in blocks() if language == "sh"
              for line in body.splitlines() if line.startswith("loopmath ")}
    assert len(named) >= 12, sorted(named)
    for line in sorted(named):
        words = shlex.split(line)[1:]
        if all(re.fullmatch(r"[a-z-]+", word) for word in words):
            words.append("--help")      # a command named without its arguments: it exists
        try:
            top.parse_args(words)
        except SystemExit as exc:
            assert exc.code == 0 and words[-1] == "--help", f"does not parse: {line}: {capsys.readouterr().err[-300:]}"
        capsys.readouterr()


def _anchors(path: Path) -> set[str]:
    heads = [line.lstrip("#").strip() for line in path.read_text(encoding="utf-8").splitlines()
             if line.startswith("#")]
    return {re.sub(r"[^a-z0-9 _-]", "", head.lower()).replace(" ", "-") for head in heads}


def test_every_link_lands():
    links = re.findall(r"\]\(([^)]+)\)", TEXT)
    assert len(links) >= 15
    for link in links:
        target, _, anchor = link.partition("#")
        path = (DOC.parent / target).resolve() if target else DOC
        assert path.exists(), link
        if anchor:
            assert anchor in _anchors(path), link
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert "[Connecting your own agent runner](docs/integration.md)" in readme


def test_the_example_is_made_up_and_plain():
    for path in (DOC, *(EX / name for name in (*SOURCES, "runs.jsonl"))):
        text = path.read_text(encoding="utf-8")
        assert chr(0x2014) not in text, path.name
    runner = (EX / "runner.py").read_text(encoding="utf-8")
    assert "import random" not in runner and "datetime.now" not in runner and "time.time" not in runner
    assert all(row["model"] == "example-model-1" and row["agent"] == "example-runner"
               for row in HR.read(EX / "runs.jsonl"))
