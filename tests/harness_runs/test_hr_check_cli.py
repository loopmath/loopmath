"""`loopmath rows check FILE`: the log's rows read and checked, then `harness_runs.check_log` over them."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from loopmath import harness_runs as HR
from loopmath.cli import main

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "spec" / "examples" / "harness-runs"
DIGEST_A, DIGEST_B = "sha256:" + "a" * 64, "sha256:" + "b" * 64


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "user-home"))
    monkeypatch.setenv("LOOPMATH_HOME", str(tmp_path / "store"))


def _run(capsys, *argv: str) -> tuple[int, str, str]:
    capsys.readouterr()
    code = main(list(argv))
    out, err = capsys.readouterr()
    return code, out, err


def _record(digest: str) -> dict:
    return {"schema": "loopmath.harness/0.1", "digest": digest, "factors": [], "layouts": []}


def _log(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / "runs.jsonl"
    for row in rows:
        HR.append(path, row)
    return path


def _row(task: str, arm: str, n: int, **over) -> dict:
    fields = {"arm": arm, "pair": f"{task}#{n}", "tool": {"name": "runner", "run_id": f"{task}-{arm}-{n}"}, **over}
    return HR.row(task, **fields)


@pytest.mark.parametrize("name", ["auto-research-loop", "plugin-evals", "hand-ab"])
def test_each_worked_example_passes(capsys, name):
    path = EXAMPLES / f"{name}.jsonl"
    code, out, err = _run(capsys, "rows", "check", str(path))
    assert (code, err) == (0, "")
    rows = HR.read(path)
    assert out.splitlines()[0] == f"{path}: {len(rows)} rows, no problem"
    arms = {row["arm"] for row in rows}
    assert len(out.splitlines()) == 1 + len(arms) and all(f"  arm {arm}" in out for arm in arms)


def test_the_summary_line_of_an_arm(capsys, tmp_path):
    rows = [_row("t1", "base", 1, harness=_record(DIGEST_A), outcome={"score": 0.5}, cost={"usd": 0.25}),
            _row("t1", "base", 2, harness=_record(DIGEST_A), outcome={"score": 0.75}, cost={"usd": 0.75}),
            _row("t2", "base", 1, harness=_record(DIGEST_A), status="failed"),
            HR.row("t9", tool={"name": "runner", "run_id": "loose"})]
    for row in rows[:3]:
        row["experiment"] = "exp-1"
    code, out, err = _run(capsys, "rows", "check", str(_log(tmp_path, rows)))
    assert (code, err) == (0, "")
    assert out.splitlines()[1:] == [
        "  arm base of experiment exp-1: 3 runs, 2 scored, 1 failed (1 unscored), 2 priced (mean $0.50), "
        "spread 0.177 within 1 task scored twice or more, harness sha256:aaaaaaaaaaaa",
        "  no arm: 1 run, 0 scored, 0 failed, 0 priced, no task scored twice, no harness stated"]


def test_json_is_one_object_with_the_report(capsys, tmp_path):
    path = _log(tmp_path, [_row("t1", "base", 1, outcome={"accepted": True}, cost={"usd": 1}),
                           _row("t1", "cand", 1, outcome={"accepted": False})])
    code, out, err = _run(capsys, "rows", "check", str(path), "--json")
    assert (code, err) == (0, "")
    got = json.loads(out)
    assert list(got)[:2] == ["schema", "ok"] and got["schema"] == "loopmath.rows.check/1" and got["ok"] is True
    assert {k: got[k] for k in ("file", "rows", "problems", "arms")} == {"file": str(path), **HR.check_log(HR.read(path))}
    assert [(a["arm"], a["scored"], a["priced"], a["mean_usd"]) for a in got["arms"]] == [("base", 1, 1, 1.0),
                                                                                         ("cand", 1, 0, None)]


def test_the_ends_of_the_float_range_keep_the_summary_and_standard_json(capsys, tmp_path):
    """Scores near 1e200, costs of 1e308 and a spread no float holds: the summary is given, as standard JSON."""
    def refuse(name):
        raise AssertionError(f"not standard JSON: {name}")

    path = _log(tmp_path, [_row("t1", "base", 1, outcome={"score": 1e200}, cost={"usd": 1e308}),
                           _row("t1", "base", 2, outcome={"score": 2e200}, cost={"usd": 1e308}),
                           _row("t1", "cand", 1, outcome={"score": 1.7e308}),
                           _row("t1", "cand", 2, outcome={"score": -1.7e308}),
                           _row("t2", "tiny", 1, outcome={"score": 1e-200}),
                           _row("t2", "tiny", 2, outcome={"score": 2e-200})])
    code, out, err = _run(capsys, "rows", "check", str(path), "--json")
    assert (code, err) == (0, "")
    base, cand, tiny = json.loads(out, parse_constant=refuse)["arms"]
    assert base["mean_usd"] == 1e308 and base["spread"] == pytest.approx(1e200 * 0.5 ** 0.5)
    assert (cand["spread"], cand["repeated_tasks"]) == (None, 1)
    assert tiny["spread"] == pytest.approx(1e-200 * 0.5 ** 0.5, rel=1e-12, abs=0)
    code, out, err = _run(capsys, "rows", "check", str(path))
    assert (code, err) == (0, "") and len(out.splitlines()) == 4
    assert "spread 7.07e+199 within 1 task scored twice or more" in out.splitlines()[1]
    assert "no one spread within 1 task scored twice or more" in out.splitlines()[2]
    assert "spread 7.07e-201 within 1 task scored twice or more" in out.splitlines()[3]


def test_an_arm_with_two_digests_exits_1_and_names_the_rows(capsys, tmp_path):
    path = _log(tmp_path, [_row("t1", "base", 1, harness=_record(DIGEST_A)),
                           _row("t2", "base", 1, harness=_record(DIGEST_B))])
    code, out, err = _run(capsys, "rows", "check", str(path))
    assert (code, out) == (1, "")
    assert err.splitlines() == [
        f"error: {path}: 1 problem in 2 rows",
        f"  arm 'base': 2 harness identities, {DIGEST_A!r} (row 1), {DIGEST_B!r} (row 2); "
        "an arm is one config and keeps one harness"]


def test_problems_under_json_are_one_object_that_keeps_the_report(capsys, tmp_path):
    path = _log(tmp_path, [_row("t1", "base", 1), _row("t2", "base", 1, pair="t1#1")])
    code, out, err = _run(capsys, "rows", "check", str(path), "--json")
    got = json.loads(out)
    assert code == 1 and got["schema"] == "loopmath.rows.check/1" and got["ok"] is False and got["exit"] == 1
    assert got["error"] == f"{path}: 2 problems in 2 rows" and got["file"] == str(path) and got["rows"] == 2
    assert got["problems"] == HR.check_log(HR.read(path))["problems"] and len(got["problems"]) == 2
    assert [a["runs"] for a in got["arms"]] == [2]
    assert err.splitlines()[0] == f"error: {got['error']}" and len(err.splitlines()) == 3


def test_the_first_bad_line_is_named_and_nothing_else_is_checked(capsys, tmp_path):
    path = tmp_path / "runs.jsonl"
    good = json.dumps(HR.row("t1", arm="base"))
    path.write_text(f"{good}\n\n" + json.dumps({"schema": HR.SCHEMA, "task_id": "t2", "cost": {"usd": -1}}) + "\n",
                    encoding="utf-8")
    code, out, err = _run(capsys, "rows", "check", str(path))
    assert (code, out) == (1, "") and err.startswith(f"error: {path}:3: cost.usd")
    code, out, err = _run(capsys, "rows", "check", str(path), "--json")
    got = json.loads(out)
    assert code == 1 and got["ok"] is False and got["error"].startswith(f"{path}:3: cost.usd")
    assert got["file"] == str(path) and "arms" not in got


def test_a_file_that_is_not_there_exits_1(capsys, tmp_path):
    code, out, err = _run(capsys, "rows", "check", str(tmp_path / "none.jsonl"))
    assert (code, out) == (1, "") and err.startswith(f"error: {tmp_path / 'none.jsonl'}: cannot read")


def test_an_empty_log_has_no_problem(capsys, tmp_path):
    path = tmp_path / "runs.jsonl"
    path.write_text("", encoding="utf-8")
    assert _run(capsys, "rows", "check", str(path)) == (0, f"{path}: 0 rows, no problem\n", "")


def test_many_problems_and_many_arms_are_cut_at_twenty(capsys, tmp_path):
    arms = _log(tmp_path, [HR.row("t1", arm=f"arm-{n:02d}") for n in range(23)])
    code, out, _ = _run(capsys, "rows", "check", str(arms))
    assert code == 0 and len(out.splitlines()) == 22
    assert out.splitlines()[-1] == "  and 3 more: --json lists every arm"
    path = tmp_path / "bad.jsonl"
    path.write_text("".join(json.dumps(HR.row(f"t{n}", id=f"run-{n}")) + "\n" for n in range(21) for _ in (1, 2)),
                    encoding="utf-8")
    code, out, err = _run(capsys, "rows", "check", str(path))
    assert (code, out) == (1, "") and len(err.splitlines()) == 22
    assert err.splitlines()[0] == f"error: {path}: 21 problems in 42 rows"
    assert err.splitlines()[-1] == "  and 1 more: --json lists every problem"


def test_help_says_experimental_as_the_gate_does(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    top = " ".join(capsys.readouterr().out.split())
    assert "rows experimental: check the run log your own runner writes" in top
    for argv in (["rows", "--help"], ["rows", "check", "--help"]):
        with pytest.raises(SystemExit):
            main(argv)
        assert "Experimental:" in capsys.readouterr().out


def test_the_readme_lists_the_command_as_experimental():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "| Your own runner | `rows` (check, next) (experimental) |" in text
    listed = text.split("These are experimental: ", 1)[1].split(". ", 1)[0]
    assert "`rows`" in listed
