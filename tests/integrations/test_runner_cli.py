"""`loopmath rows next FILE --base A --cand B --tasks T`: `integrations.runner.ask` on the rows of a file."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest

from loopmath import harness_runs as HR
from loopmath.cli import main
from loopmath.integrations.runner import ask, read_tasks

TASKS = ["t1", "t2", "t3", "t4"]


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "user-home"))
    monkeypatch.setenv("LOOPMATH_HOME", str(tmp_path / "store"))


def _run(capsys, *argv: str) -> tuple[int, str, str]:
    capsys.readouterr()
    code = main(list(argv))
    out, err = capsys.readouterr()
    return code, out, err


def _row(task: str, arm: str, n: int, a: float | None = 0.5, b: float | None = None, **over) -> dict:
    """One run scored by two judges (`b` defaults to `a`); `a=None` is a run with no outcome."""
    b = a if b is None else b
    outcome = None if a is None else {"score": round((a + b) / 2, 4), "scores": {"judge_a": a, "judge_b": b}}
    return HR.row(task, **{"arm": arm, "pair": f"{task}#{n}", "outcome": outcome, "cost": {"usd": 0.1},
                           "tool": {"name": "runner", "run_id": f"{task}-{arm}-{n}"}, **over})


def _pairs(n: int, cand: tuple[float, float] = (0.8, 0.8)) -> list[dict]:
    """The first `n` planned pairs, the base at 0.5 from both judges and the candidate at `cand`."""
    keys = [(task, repeat) for repeat in (1, 2) for task in TASKS][:n]
    return [_row(task, arm, repeat, a + 0.01 * i, b + 0.01 * (i % 2))
            for i, (task, repeat) in enumerate(keys) for arm, (a, b) in (("base", (0.5, 0.5)), ("cand", cand))]


@pytest.fixture
def files(tmp_path):
    """(a function that writes rows to a log and returns the flags of one comparison on it, the log's path)."""
    log, tasks = tmp_path / "runs.jsonl", tmp_path / "tasks.jsonl"
    tasks.write_text("".join(json.dumps({"id": task}) + "\n" for task in TASKS), encoding="utf-8")

    def write(rows: list[dict]) -> list[str]:
        log.write_text("", encoding="utf-8")
        for row in rows:
            HR.append(log, row)
        return ["rows", "next", str(log), "--base", "base", "--cand", "cand", "--tasks", str(tasks)]

    return write, log


# ---------------------------------------------------------------- one test per action
def test_run_an_empty_file_asks_for_the_first_pair(capsys, files):
    write, log = files
    code, out, err = _run(capsys, *write([]))
    assert (code, err) == (0, "")
    assert out.splitlines() == ["rows next: run 2 runs, for 1 more pair",
                                "  task t1, arm base, pair t1#1",
                                "  task t1, arm cand, pair t1#1",
                                "pairs: 8 planned, 0 complete, 0 scored on both sides",
                                "why: no pair is scored on both sides under the rule score:judge yet"]
    code, out, err = _run(capsys, *write([]), "--json")
    answer = json.loads(out)
    assert (code, err) == (0, "") and answer == {"ok": True, "file": str(log), **ask([], TASKS, "base", "cand")}
    assert list(answer)[0] == "schema" and answer["schema"] == "loopmath.rows.next/1"


def test_run_the_gates_reasons_are_a_line_each(capsys, files):
    write, _ = files
    code, out, err = _run(capsys, *write(_pairs(2)))
    lines = out.splitlines()
    assert (code, err) == (0, "") and lines[0] == "rows next: run 4 runs, for 2 more pairs"
    assert lines[1:5] == ["  task t3, arm base, pair t3#1", "  task t3, arm cand, pair t3#1",
                          "  task t4, arm base, pair t4#1", "  task t4, arm cand, pair t4#1"]
    assert lines[5] == "pairs: 8 planned, 2 complete, 2 scored on both sides"
    assert lines[6].startswith("why: ") and "  replicate 2 more pairs, to 4 pairs" in lines[7:]
    assert all(line.startswith("  ") for line in lines[7:])


def test_adopt(capsys, files):
    write, _ = files
    code, out, err = _run(capsys, *write(_pairs(4)))
    assert (code, err) == (0, "") and out.splitlines()[:2] == ["rows next: adopt cand",
                                                               "pairs: 8 planned, 4 complete, 4 scored on both sides"]
    assert out.splitlines()[2].startswith("why: adopt: gain +0.300")
    code, out, err = _run(capsys, *write(_pairs(4)), "--json", "--veto", "judge_a", "--veto", "judge_b")
    answer = json.loads(out)
    assert (code, answer["action"], answer["runs"]) == (0, "adopt", [])
    assert answer["veto"] == {"judge_a": pytest.approx(0.3), "judge_b": pytest.approx(0.3)}


def test_reject(capsys, files):
    write, _ = files
    code, out, err = _run(capsys, *write(_pairs(8, cand=(0.5, 0.5))))
    assert (code, err) == (0, "") and out.splitlines()[:2] == ["rows next: reject cand, keep base",
                                                               "pairs: 8 planned, 8 complete, 8 scored on both sides"]
    code, out, err = _run(capsys, *write(_pairs(8, cand=(0.5, 0.5))), "--json")
    assert (code, json.loads(out)["action"], json.loads(out)["gate"]["action"]) == (0, "reject", "reject")


def test_hold_when_the_judges_split(capsys, files):
    write, _ = files
    rows = _pairs(4, cand=(1.0, 0.4))  # the mean gains 0.2 while judge_b loses 0.1
    code, out, err = _run(capsys, *write(rows), "--veto", "judge_a", "--veto", "judge_b")
    assert (code, err) == (0, "")
    assert out.splitlines() == ["rows next: hold: nothing is decided and no run is left to launch",
                                "pairs: 8 planned, 4 complete, 4 scored on both sides",
                                "why: the judges split: the gain is +0.5 on judge_a, -0.1 on judge_b"]
    code, out, err = _run(capsys, *write(rows))
    assert (code, out.splitlines()[0]) == (0, "rows next: adopt cand")  # the mean alone adopts


def test_hold_when_every_planned_pair_is_run_and_none_is_scored(capsys, files):
    write, _ = files
    rows = [_row(task, arm, 1, None) for task in ("t1", "t2") for arm in ("base", "cand")]  # outages, all four
    code, out, err = _run(capsys, *write(rows), "--r-max", "2", "--json")
    answer = json.loads(out)
    assert (code, err, answer["action"], answer["runs"], answer["gate"]) == (0, "", "hold", [], None)
    assert answer["pairs"] == {"planned": 2, "complete": 2, "scored": 0}


# ---------------------------------------------------------------- refusals
def test_a_refused_log_exits_1_and_names_the_rows(capsys, files):
    write, log = files
    rows = [_row("t1", "other", 1), _row("t1", "base", 1), _row("t1", "cand", 1),
            _row("t1", "base", 1, tool={"name": "runner", "run_id": "again"})]
    code, out, err = _run(capsys, *write(rows))
    assert (code, out) == (1, "")
    assert err.splitlines() == [f"error: {log}: 1 problem in the comparison's rows",
                                "  rows 2 and 4: arm 'base' 2 times on pair 't1#1'; a pair holds one run of each arm"]
    code, out, err = _run(capsys, *write(rows), "--json")
    refused = json.loads(out)
    assert code == 1 and refused["schema"] == "loopmath.rows.next/1"
    assert (refused["ok"], refused["exit"], refused["file"]) == (False, 1, str(log))
    assert refused["problems"] == ["rows 2 and 4: arm 'base' 2 times on pair 't1#1'; a pair holds one run of each arm"]


def test_a_file_that_does_not_read_exits_1(capsys, files, tmp_path):
    write, log = files
    argv = write([])
    log.write_text('{"schema": "loopmath.harness-runs/0.1"}\n', encoding="utf-8")
    code, out, err = _run(capsys, *argv)
    assert (code, out) == (1, "") and err.startswith(f"error: {log}:1: ")
    argv[2] = str(tmp_path / "missing.jsonl")
    code, out, err = _run(capsys, *argv)
    assert (code, out) == (1, "") and err.startswith(f"error: {tmp_path / 'missing.jsonl'}: cannot read: ")


def test_what_the_comparison_refuses_exits_1_in_the_flags_words(capsys, files):
    write, _ = files
    code, out, err = _run(capsys, *write([]), "--r-max", "1")
    assert (code, out) == (1, "")
    assert err == "error: --r-max must be a whole number of pairs, 2 or more: the gate adopts from 2 on (got 1)\n"
    rows = [_row("t1", "base", 1, experiment="exp-1"), _row("t1", "cand", 1, experiment="exp-2")]
    code, out, err = _run(capsys, *write(rows))
    assert code == 1 and err == ("error: arms 'base' and 'cand' have rows in 2 experiments ('exp-1', 'exp-2'): name "
                                 "the comparison's experiment\n")
    code, out, err = _run(capsys, *write(rows), "--experiment", "exp-1")
    assert (code, err) == (0, "") and out.splitlines()[1] == "  task t1, arm cand, pair t1#1"
    code, out, err = _run(capsys, *write(_pairs(1)), "--rule", "score:quality", "--json")
    assert code == 1 and json.loads(out)["error"].startswith("no selected run has a score named quality; ")
    code, out, err = _run(capsys, *write(_verdicts(8)), "--rule", "mystery-rule")  # as loopmath gate --runs refuses
    assert (code, out) == (1, "") and err.startswith("error: rule 'mystery-rule' is not a configured rule, and no "
                                                     "selected run has its verdict mystery-rule; ")


@pytest.mark.parametrize("flags, said", [
    (["--veto", ""], "--veto '': the name of a score, with no colon; it is asked as the rule score:NAME"),
    (["--veto", "review:lower"], "--veto 'review:lower': the name of a score, with no colon; it is asked as the rule "
                                 "score:NAME"),
    (["--experiment", "foo/bar"], "--experiment: 'foo/bar' is a path; give a stable name that is not one, so moving "
                                  "a folder keeps it"),
    (["--experiment", ""], "--experiment: a name, not empty, or none (got '')"),
    (["--rule", "score:quality:typo"], "rule 'score:quality:typo': score:NAME, score:NAME:lower or score:NAME:higher"),
    (["--base", ""], "base and cand: each the name of an arm, a non-empty string (got '' and 'cand')"),
    (["--margin", "0.05", "--veto", "judge_a"], "--margin with a veto: a veto is on the gate's adopt, and under a "
                                                "margin the gate is not asked; give one of them"),
    (["--margin", "0.05", "--rule", "accept"], "--margin goes with a score rule (score:NAME), and the rule is accept"),
    (["--margin", "0"], "--margin 0.0: the score loss the candidate may have, a number above 0"),
    (["--margin", "nan"], "--margin nan: the score loss the candidate may have, a number above 0"),
])
def test_what_cannot_be_asked_exits_1_and_lists_no_run(capsys, files, flags, said):
    """Each of these on an empty log would otherwise buy a first pair the comparison could never use."""
    write, _ = files
    code, out, err = _run(capsys, *write([]), *flags)  # a flag given twice: the later one counts
    assert (code, out, err) == (1, "", f"error: {said}\n")


def _verdicts(n: int, base: bool | None = False) -> list[dict]:
    """The first `n` planned pairs under the accept rule: the candidate accepted, the base rejected, or failed
    with no verdict when `base` is None."""
    keys = [(task, repeat) for repeat in (1, 2) for task in TASKS][:n]
    lost = {"outcome": None, "status": "failed"}
    return [_row(task, arm, repeat, None, **(lost if ok is None else {"outcome": {"accepted": ok}}))
            for task, repeat in keys for arm, ok in (("base", base), ("cand", True))]


def test_base_outages_are_not_rejections(capsys, files):
    write, _ = files
    code, out, err = _run(capsys, *write(_verdicts(8)), "--rule", "accept")
    assert (code, err) == (0, "") and out.splitlines()[:2] == ["rows next: adopt cand",
                                                               "pairs: 8 planned, 8 complete, 8 scored on both sides"]
    code, out, err = _run(capsys, *write(_verdicts(8, base=None)), "--rule", "accept")
    assert (code, err) == (0, "") and out.splitlines() == [
        "rows next: hold: nothing is decided and no run is left to launch",
        "pairs: 8 planned, 8 complete, 0 scored on both sides",
        "why: no pair is scored on both sides under the rule accept yet; all 8 planned pairs are run"]
    code, out, err = _run(capsys, *write(_verdicts(4, base=None)), "--rule", "accept")
    assert (code, err) == (0, "") and out.splitlines()[0] == "rows next: run 2 runs, for 1 more pair"


def _strict(text: str) -> dict:
    """`text` as strict JSON: Infinity and NaN are not JSON."""
    def refuse(name: str):
        raise AssertionError(f"{name} is not JSON")

    return json.loads(text, parse_constant=refuse)


def test_the_json_is_strict_when_a_total_is_past_the_largest_float(capsys, files):
    write, _ = files
    rows = [_row("t1", arm, 1, a, cost={"usd": 1e308}) for arm, a in (("base", 0.5), ("cand", 0.6))]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # compare's cost model overflows on these dollars
        code, out, _ = _run(capsys, *write(rows), "--json")
    answer = _strict(out)
    assert (code, answer["action"], len(answer["runs"])) == (0, "run", 2)
    assert answer["gate"]["cost"]["spent_usd"] is None and answer["arms"][0]["mean_usd"] == 1e308


# ---------------------------------------------------------------- the margin
def _priced(rows: list[dict], base: float, cand: float) -> list[dict]:
    """`rows` with made-up dollars: about `base` a run for the base arm and `cand` for the candidate."""
    usd = {"base": base, "cand": cand}
    return [dict(row, cost={"usd": round(usd[row["arm"]] + 0.01 * (i % 3), 4)}) for i, row in enumerate(rows)]


def test_a_margin_asks_whether_the_candidate_is_cheaper_and_no_worse(capsys, files):
    write, _ = files
    same = _pairs(8, cand=(0.5, 0.5))
    code, out, err = _run(capsys, *write(_priced(same, 0.2, 0.1)), "--margin", "0.05")
    assert (code, err) == (0, "") and out.splitlines() == [
        "rows next: adopt cand",
        "pairs: 8 planned, 8 complete, 8 scored on both sides",
        "why: P(the score loss is under 0.05) is 1.000 and P(cheaper) is 1.000, on 8 of 8 pairs; both are at least "
        "0.95 at the final look"]
    code, out, err = _run(capsys, *write(_priced(same, 0.2, 0.1)[:8]), "--margin", "0.05", "--json")
    answer = _strict(out)
    assert (code, err) == (0, "") and (answer["action"], answer["gate"], answer["veto"]) == ("run", None, None)
    assert [run["pair"] for run in answer["runs"][::2]] == ["t1#2", "t2#2", "t3#2", "t4#2"]  # up to the next look
    margin = answer["margin"]
    assert (margin["loss"], margin["threshold"], margin["stop"]) == (0.05, 0.95, None)
    assert margin["p_no_worse"] >= 0.95 and margin["p_cheaper"] >= 0.95  # both high, and no adopt before the cap
    code, out, err = _run(capsys, *write(_priced(same, 0.1, 0.2)[:8]), "--margin", "0.05")
    assert (code, err) == (0, "") and out.splitlines()[0] == "rows next: reject cand, keep base"
    assert out.splitlines()[-1].endswith(", on 4 of 8 pairs; one is at most 0.05, a reject at any look")


def test_a_margin_with_a_run_that_has_no_dollars_rejects_at_the_cap(capsys, files):
    write, _ = files
    rows = _priced(_pairs(8, cand=(0.5, 0.5)), 0.2, 0.1)
    rows[5] = dict(rows[5], cost={"complete": False, "partial_usd": 0.04})
    code, out, err = _run(capsys, *write(rows), "--margin", "0.05", "--json")
    answer = _strict(out)
    assert (code, err, answer["action"]) == (0, "", "reject")
    assert (answer["margin"]["p_cheaper"], answer["margin"]["stop"]) == (None, "cost unknown")
    assert answer["why"].endswith("a run has no dollar cost, so the candidate cannot be shown cheaper: keep the base")


# ---------------------------------------------------------------- the tasks file and the flags
def test_the_tasks_file_holds_ids_or_objects_with_an_id(tmp_path):
    path = tmp_path / "tasks.jsonl"
    path.write_text('"t1"\n\n{"id": "t2", "weight": 2}\n  \n"t3"\n', encoding="utf-8")
    assert read_tasks(path) == ["t1", "t2", "t3"]
    for text, where in (('"t1"\n{"name": "t2"}\n', ":2: a task is an id, or an object with an id"),
                        ('"t1"\n3\n', ":2: a task is an id, or an object with an id"),
                        ('"t1"\n{"id": \n', ":2: not JSON (")):
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError) as refused:
            read_tasks(path)
        assert str(refused.value).startswith(f"--tasks {path}{where}")
    with pytest.raises(ValueError, match="cannot read"):
        read_tasks(tmp_path / "missing.jsonl")


def test_a_task_id_may_hold_a_unicode_line_separator(capsys, files, tmp_path):
    """A tasks file is split at newlines only, as a run log is: U+2028 inside a JSON string is part of the id."""
    write, _ = files
    name = "invoice" + chr(0x2028) + "audit"
    path = tmp_path / "odd-tasks.jsonl"
    path.write_bytes((json.dumps({"id": name}, ensure_ascii=False) + "\r\n" + '"t2"\n').encode("utf-8"))
    assert json.loads(json.dumps({"id": name}, ensure_ascii=False))["id"] == name and read_tasks(path) == [name, "t2"]
    argv = write([])
    argv[argv.index("--tasks") + 1] = str(path)
    code, out, err = _run(capsys, *argv, "--json")
    assert (code, err) == (0, "") and [run["task_id"] for run in json.loads(out)["runs"]] == [name, name]


def test_a_tasks_file_that_does_not_read_exits_1(capsys, files, tmp_path):
    write, _ = files
    argv = write([])
    argv[argv.index("--tasks") + 1] = str(tmp_path / "missing.jsonl")
    code, out, err = _run(capsys, *argv)
    assert (code, out) == (1, "") and err.startswith(f"error: --tasks {tmp_path / 'missing.jsonl'}: cannot read: ")


def test_the_rule_the_cap_and_the_experiment_reach_the_gate(capsys, files):
    write, _ = files
    rows = [_row(task, arm, 1, None, outcome={"accepted": ok}, experiment="exp-1")
            for task in TASKS for arm, ok in (("base", False), ("cand", True))]
    code, out, err = _run(capsys, *write(rows), "--rule", "accept", "--r-max", "16", "--experiment", "exp-1", "--json")
    answer = json.loads(out)
    assert (code, err) == (0, "") and answer["pairs"] == {"planned": 16, "complete": 4, "scored": 4}
    assert (answer["gate"]["policy"]["rule"], answer["gate"]["policy"]["r_max"]) == ("accept", 16)


def test_the_command_is_labelled_experimental_and_needs_its_three_flags(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["rows", "next", "--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert stop.value.code == 0 and "Experimental: for your runner's own loop." in out
    for flag in ("--base ARM", "--cand ARM", "--tasks FILE", "--rule R", "--r-max N", "--experiment NAME",
                 "--veto NAME", "--margin M", "--json"):
        assert flag in out
    with pytest.raises(SystemExit) as stop:
        main(["rows", "next", "runs.jsonl"])
    assert stop.value.code == 2 and "--base, --cand, --tasks" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["rows", "--help"])
    assert "{check,next}" in capsys.readouterr().out
