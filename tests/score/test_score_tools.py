"""The judge tools as commands: what they read, what they print, and what they never say."""

import argparse
import csv
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest
from study_shell import SMALL, Shell, change_rows, quick_fit, rows_of, simulated, truth_of

from loopmath import cmd
from loopmath.app import build
from loopmath.contracts import builders, pipeline, testing
from loopmath.eval import contracts as C
from loopmath.eval import engine_pymc
from loopmath.eval import fit as eval_fit
from loopmath.eval import labels, value
from loopmath.output import EXIT_LOCKED
from loopmath.score import NOISE_UNKNOWN, sheet, tools

WORDS = re.compile(r"\b(adopt\w*|reject\w*|verdict\w*|undecided\w*|approv\w*|promot\w*|ship|ships|shipped|winner\w*|"
                   r"recommend\w*|keep|keeps|kept)\b", re.I)
COMMANDS = {p.stem for p in (Path(cmd.__file__).parent / "score").glob("*.py") if p.stem != "__init__"}


@pytest.fixture
def shell(tmp_path, capsys):
    return Shell(tmp_path / "home", capsys)


@pytest.fixture
def blind(shell, tmp_path):
    """A study whose runs do not name their arm, in the log, with a fit."""
    folder = simulated("gated", tmp_path / "study")
    shell.json("study", "import", folder, "--study", "s", "--allow-simulated")
    quick_fit(shell, "s", truth_of(folder))
    return folder


@pytest.fixture
def small(shell):
    shell.json("study", "import", SMALL, "--study", "small")
    quick_fit(shell, "small")
    return SMALL


def fill(form, rubric):
    """Fill a form: the best level, or 1."""
    with open(form, newline="") as held:
        rows = list(csv.DictReader(held))
    for row in rows:
        row["value"] = C.component(rubric, row["component"])["scale"].get("levels", [1])[-1]
    with open(form, "w", newline="") as held:
        out = csv.DictWriter(held, list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    return rows


# What they print.


def every_command(shell, folder, root):
    """Every command of the group, on one study and on one experiment, each in text and as JSON, by its words."""
    truth = testing.a_truth(judges={"j1": builders.Reader(noise=0.05)})
    testing.define(shell.app, truth, builders.Plan(blocks=1))
    drawn = [builders.draw_run(truth, builders.Plan(blocks=1), r, 0, 3 * i)
             for i, r in enumerate(builders.planned(truth, builders.Plan(blocks=1)))]
    scores = root / "scores.jsonl"
    scores.write_text("".join(json.dumps(s) + "\n" for d in drawn for s in d.scores))
    assert shell.app.log.append([d.row for d in drawn]).ok
    yield ("add",), shell("add", scores), shell("add", scores, "--json")
    plan, form = root / "plan.json", root / "form.csv"
    given = [
        ("fit", "--check-only", "--allow-simulated"), ("judges",),
        ("judges", "--target-error", "0.2", "--budget-usd", "1"), ("trust",), ("steps",), ("steps", "--pool"),
        ("rubric", "check"), ("rubric", "check", folder / "rubric.json"), ("rubric", "health"),
        ("labels", "--n", "6", "--reviewer", "reviewer", "--out", plan),
        ("labels", "--n", "6", "--mode", "active", "--reviewer", "reviewer"), ("simulate", "--list"),
        ("study", "check"), ("study", "check", folder),
        ("study", "import", folder, "--study", "s", "--allow-simulated"), ("show",)]
    for argv in given:
        yield argv, shell(*argv), shell(*argv, "--json")
    yield ("sheet", "blank"), shell("sheet", "blank", plan, "--out", form), shell(
        "sheet", "blank", plan, "--out", root / "form2.csv", "--json")
    yield ("sheet", "blank", "file"), form.read_text(), ""
    fill(form, shell.tables("s").rubric)
    yield ("sheet", "read"), shell("sheet", "read", form, "--plan", plan), shell("sheet", "read", form, "--plan", plan,
                                                                               "--json")
    yield ("trust", "labels"), shell("trust", "--labels", plan), shell("trust", "--labels", plan, "--json")
    yield ("simulate",), shell("simulate", "linear", "--out", root / "a"), shell(
        "simulate", "linear", "--out", root / "b", "--json")
    yield ("study", "export"), shell("study", "export", "--out", root / "c"), shell(
        "study", "export", "--out", root / "d", "--json")


def test_no_command_of_the_group_gives_a_verdict(shell, blind, tmp_path):
    seen = set()
    for argv, text, payload in every_command(shell, blind, tmp_path):
        seen.add(argv[0])
        assert text.strip() and not WORDS.search(text), (argv, WORDS.search(text))
        if payload:
            assert not WORDS.search(re.sub(r'"keep_draws"', "", payload)), (argv, WORDS.search(payload))
            schema = json.loads(payload).get("schema", "")
            assert schema.startswith("loopmath.score-") or argv[0] in ("add", "show"), (argv, schema)
        assert "eval " not in text and "eval " not in payload, argv
    assert seen == COMMANDS


def test_the_help_of_the_group_gives_no_verdict(shell):
    for argv in ((), ("study",), ("study", "import"), ("fit",), ("judges",), ("trust",), ("steps",), ("rubric",),
                 ("rubric", "health"), ("labels",), ("sheet",), ("sheet", "read"), ("simulate",)):
        text = shell(*argv, "--help")
        assert not WORDS.search(text.replace("--keep-draws", "")), (argv, WORDS.search(text))


def test_trust_is_the_value_report_without_its_verdict(shell, blind, capsys):
    folder = shell.home / "studies" / "s"
    said = shell.json("trust")
    assert value.run(argparse.Namespace(
        fit=str(folder / "fit.json"), value=str(folder / "value.json"), study=str(folder), reference=None, check=None,
        labels=None, seed=0, strict=False, allow_unconverged=False, json=True)) == 0
    today = json.loads(capsys.readouterr().out)
    assert any(row["verdict"] for row in today["comparisons"])
    for row in today["comparisons"]:
        for gone in ("verdict", "rule", "reason"):
            row.pop(gone)
    for gone in ("adopt_at", "reject_at"):
        today["method"].pop(gone)
    assert said["arms"] == today["arms"] and said["comparisons"] == today["comparisons"]
    assert said["method"] == today["method"] and said["gates"] == today["gates"]
    assert said["schema"] == "loopmath.score-trust/1"
    assert said["inputs"] == today["inputs"]


def test_earlier_step_is_a_predictor_or_an_acceptance_gate(shell, tmp_path):
    folder = simulated("steps-swap", tmp_path / "study", inputs=3)
    shell.json("study", "import", folder, "--study", "s", "--allow-simulated")
    quick_fit(shell, "s", truth_of(folder), n_draws=8, posterior_sd=0.0)
    path = tmp_path / "what-counts.json"
    path.write_text(json.dumps({"schema": C.SCHEMA_VALUE, "weights": {"structure": 1}}))
    for command in ("steps", "trust"):
        shell(command, "s", "--value", path, code=1)
        assert "what-counts.json: weights.structure" in shell.err
        assert "draft" in shell.err and "drop" in shell.err and "gate" in shell.err

    spec = {"schema": C.SCHEMA_VALUE, "weights": {"depth": 1}, "objective": {"kind": "best_value",
                                                                             "reference": "baseline"}}
    path.write_text(json.dumps(spec))
    final = shell.json("steps", "s", "--value", path)
    spec["gates"] = [{"step": "draft", "component": "structure", "at_least": 5}]
    path.write_text(json.dumps(spec))
    gated = shell.json("steps", "s", "--value", path)
    trust = shell.json("trust", "s", "--value", path)
    assert trust["weights"] == gated["weights"] == {"final/depth": 1}
    assert trust["gates"] == gated["gates"] == [{"dimension": "draft/structure", "threshold": 0.5}]
    for report, direct in ((final, False), (gated, True)):
        swap = next(row for row in report["measured"] if row["step"] == "draft" and row["against_reference"])
        assert abs(swap["components"][0]["reported"]["mean"]) < 1e-6
        assert (swap["value"]["mean"] > 0.01) == direct
    arms = {row["arm"]: row for row in trust["arms"]}
    assert arms["draft-strong"]["p_pass"]["mean"] > arms["baseline"]["p_pass"]["mean"]
    assert arms["draft-strong"]["value"]["mean"] > arms["baseline"]["value"]["mean"]


def test_the_names_that_a_person_gave_stay(shell, tmp_path):
    folder = tmp_path / "study"
    shutil.copytree(SMALL, folder)
    rename = {"baseline": "no verdict", "strong": "eval fit"}
    change_rows(folder, C.RUNS_FILE, lambda rows: [{**r, "arm": rename[r["arm"]]} for r in rows])
    shell.json("study", "import", folder, "--study", "small")
    quick_fit(shell, "small")
    assert {r["arm"] for r in shell.json("trust")["arms"]} == set(rename.values())
    assert "eval fit against no verdict" in shell("trust")


# What they read.


def test_the_fit_of_the_log_is_the_fit_of_the_folder(shell, tmp_path):
    folder = tmp_path / "study"
    shutil.copytree(SMALL, folder)
    shell.json("study", "import", folder, "--study", "small")
    assert not WORDS.search(shell("fit", "--components", "depth", "--out", tmp_path / "ours.json"))
    assert eval_fit.run(argparse.Namespace(
        study=str(folder), rubric=str(folder / "rubric.json"), judges=str(folder / "judges.json"), seed=0,
        structure=None, halo="factor", cuts="fixed", terms=None, draws=None, chains=None, keep_draws=1000,
        components=["depth"], check_only=False, allow_simulated=False, out=str(tmp_path / "theirs.json"),
        engine="laplace", json=True)) == 0
    ours, theirs = (np.load(tmp_path / f"{n}.draws.npz") for n in ("ours", "theirs"))
    assert set(ours.files) == set(theirs.files)
    for name in ours.files:
        assert np.array_equal(ours[name], theirs[name], equal_nan=True), name


def test_a_command_reads_the_log_as_it_is_now(shell, small):
    assert shell.json("judges")["study"] == "small"
    late = {**next(x for x in shell.app.log.read() if x.get("kind") == "score" and x["value"] is not None),
            "id": "late", "call": "late", "study": "small", "at": "2026-12-30T00:00:00+00:00"}
    late.pop("replaces", None)
    assert shell.app.log.append([late]).ok
    assert shell.json("trust")["warnings"]
    shell("trust", "--strict", code=1)
    assert len(rows_of(shell.home / "studies" / "small", C.SCORES_FILE)) == 306


def test_a_study_with_no_fit_and_a_log_with_no_study(shell):
    shell("judges", code=1)
    assert "score study import FOLDER --study ID" in shell.err
    shell.json("study", "import", SMALL, "--study", "small")
    shell("judges", code=2)
    assert "score fit small" in shell.err
    for argv in (("trust",), ("steps",), ("rubric", "health"), ("labels", "--n", "3")):
        shell(*argv, code=2)
    shell("judges", "--fit", "nowhere.json", code=2)
    for group in ("study", "rubric", "sheet"):
        shell(group, code=1)
        assert f"score {group} needs a verb" in shell.err


def test_a_tool_that_stops_without_a_word_on_its_output_is_an_error(shell, small, monkeypatch):
    monkeypatch.setattr(engine_pymc, "available", lambda: False)
    shell("fit", "--engine", "pymc", code=1)
    assert shell.err == f"error: {tools.say(engine_pymc.INSTALL)}\n" and "loopmath score fit --engine pymc needs" in shell.err
    assert shell.json("fit", "--engine", "pymc", code=1)["schema"] == "loopmath.error/1"


def test_with_no_root_folder_a_fit_is_named(tmp_path, capsys):
    app = build(home=None, logs=[tmp_path / "log"])
    shell = Shell(tmp_path, capsys, app)
    shell.json("study", "import", SMALL, "--study", "small")
    shell("fit", code=1)
    assert "--out FILE" in shell.err
    shell("fit", "--check-only")


# One judge.


def alone(judges, **more):
    return builders.Study(arms={"base": {"style": 0.4}, "next": {"style": 0.6}},
                          inputs={f"in {n}": 0.02 * n for n in range(6)}, judges=judges, **more)


@pytest.mark.parametrize("second", [0.0, 0.3])
def test_judges_says_when_the_noise_of_a_judge_cannot_be_told(shell, second):
    readers = {"ana": builders.Reader(noise=0.05, by="person")}
    if second:
        readers["m1"] = builders.Reader(noise=0.05, share=second)
    assert builders.build_study(alone(readers)).put(shell.app.log).ok
    shell("fit")
    text, payload = shell("judges", "--allow-unconverged"), shell.json("judges", "--allow-unconverged")
    assert (f"tau, the noise of a judge on a run: {NOISE_UNKNOWN}" in text) == (not second)
    assert payload["noise_why"] == (None if second else NOISE_UNKNOWN)
    if not second:  # and no number stands in its place
        assert payload["judges"][0]["dims"][0]["tau"] == {"fitting": None, "own": None, "state": "prior_only",
                                                          "measured": False}


# Sheets.


def test_a_sheet_never_names_the_candidate(shell, blind, tmp_path):
    plan, form = tmp_path / "plan.json", tmp_path / "form.csv"
    shell.json("labels", "--n", "8", "--reviewer", "reviewer", "--out", plan)
    shell("sheet", "blank", plan, "--out", form)
    text = form.read_text()
    found = shell.tables("s")
    names = {r["arm"] for r in found.runs} | {s["model"]["id"] for r in found.runs for s in r["steps"]}
    assert names and not [n for n in names if n in text]
    assert text.splitlines()[0] == ",".join(labels.SCORE_FORM)
    assert all(not row["value"] for row in csv.DictReader(text.splitlines()))
    shell("sheet", "blank", plan, "--out", form, code=1)
    assert "may be filled in" in shell.err


def test_a_plan_that_names_the_candidate_is_refused(shell, small, tmp_path):
    shell("labels", "--n", "4", "--reviewer", "reviewer", "--out", tmp_path / "plan.json", code=1)
    assert "would not be blind" in shell.err and "eval" not in shell.err
    found = shell.tables("small")
    row = found.runs[0]
    plan = {"schema": C.SCHEMA_LABELS, "mode": "pilot", "seed": 0, "assignments": [
        {"id": "a1", "ask": "score", "target": {"run": row["run"], "step": "final"}, "components": ["depth"],
         "kind": "uniform", "inclusion_probability": 0.5, "minutes": 2}], "reviewer": "reviewer"}
    C.write_document(tmp_path / "mine.json", plan)
    shell("sheet", "blank", tmp_path / "mine.json", "--out", tmp_path / "form.csv", code=1)
    assert "would not be blind" in shell.err and not (tmp_path / "form.csv").exists()


def test_a_filled_sheet_is_read_into_the_log_once(shell, blind, tmp_path):
    plan, form = tmp_path / "plan.json", tmp_path / "form.csv"
    shell.json("labels", "--n", "8", "--reviewer", "reviewer", "--out", plan)
    shell("sheet", "blank", plan, "--out", form)
    before = len(shell.tables("s").scores)
    rows = fill(form, shell.tables("s").rubric)
    got = shell.json("sheet", "read", form, "--plan", plan)
    assert got["new"]["scores"] == len(rows) and got["not_used"] == []
    after = shell.tables("s").scores
    mine = [r for r in after if r.get("assignment")]
    assert len(after) == before + len(rows) and {r["assignment"] for r in mine} == {r["assignment"] for r in rows}
    assert {r["judge"] for r in mine} == {"reviewer"}
    stamp = shell.stamp()
    assert shell.json("sheet", "read", form, "--plan", plan)["new"]["scores"] == 0 and shell.stamp() == stamp


def arm_in_items(folder):
    """Give each arm inputs of its own, and check items named after the arm. Nothing else of the study names it."""
    arms = {r["run"]: r["arm"] for r in rows_of(folder, C.RUNS_FILE)}
    number = {arm: n for n, arm in enumerate(sorted(set(arms.values())))}
    change_rows(folder, C.RUNS_FILE, lambda rows: [
        {**r, "input": f"{number[r['arm']]}{r['input']}", "simulated": False} for r in rows])
    change_rows(folder, C.ITEMS_FILE, lambda rows: [
        {**r, "id": f"{arm}-{r['id']}", "input": f"{n}{r['input']}"} for arm, n in number.items() for r in rows])
    change_rows(folder, C.SCORES_FILE, lambda rows: [
        {**r, "item": f"{arms[r['run']]}-{r['item']}"} if r.get("item") else r for r in rows])


def test_a_sheet_whose_items_name_the_candidate_is_refused(shell, tmp_path):
    folder = simulated("case-items", tmp_path / "study")
    arm_in_items(folder)
    shell.json("study", "import", folder, "--study", "s")
    quick_fit(shell, "s")
    plan, form = tmp_path / "plan.json", tmp_path / "form.csv"
    shell.json("labels", "--n", "6", "--reviewer", "reviewer", "--out", plan)
    shell("sheet", "blank", plan, "--out", form, code=1)
    assert "would not be blind" in shell.err and not form.exists()


def neutral(tmp_path, shell):
    """A study of the log whose runs are real and name no arm, and a fit of it."""
    folder = simulated("gated", tmp_path / "study")
    change_rows(folder, C.RUNS_FILE, lambda rows: [{**r, "simulated": False} for r in rows])
    shell.json("study", "import", folder, "--study", "s")
    quick_fit(shell, "s")
    return folder


def test_a_sheet_whose_reviewer_names_the_candidate_is_refused(shell, tmp_path):
    neutral(tmp_path, shell)
    arm = sorted({r["arm"] for r in shell.tables("s").runs})[-1]
    folder, plan, form = tmp_path / "study", tmp_path / "plan.json", tmp_path / "form.csv"
    judges = json.loads((folder / "judges.json").read_text())
    person = next(j for j in judges["judges"] if j["kind"] == "person")
    judges["judges"].append({**person, "id": f"reader-{arm}"})
    (folder / "judges.json").write_text(json.dumps(judges))
    shell.json("study", "import", folder, "--study", "s")
    quick_fit(shell, "s")
    shell.json("labels", "--n", "6", "--reviewer", f"reader-{arm}", "--arms", arm, "--out", plan)
    shell("sheet", "blank", plan, "--out", form, code=1)
    assert "6 of 6 assignments have an id on the form" in shell.err and not form.exists()
    shell.json("labels", "--n", "6", "--reviewer", person["id"], "--arms", arm, "--out", plan)
    shell("sheet", "blank", plan, "--out", form)
    assert arm not in form.read_text()


def test_a_sheet_whose_assignments_name_the_candidate_is_refused(shell, tmp_path):
    neutral(tmp_path, shell)
    arms = {r["run"]: r["arm"] for r in shell.tables("s").runs}
    plan, form = tmp_path / "plan.json", tmp_path / "form.csv"
    shell.json("labels", "--n", "6", "--reviewer", "reviewer", "--out", plan)
    made = json.loads(plan.read_text())
    prefix = made["assignments"][0]["id"].partition("-")[0]
    named = [f"{arms[a['target']['run']]}-{n}" for n, a in enumerate(made["assignments"])]
    numbered = [a["id"] for a in made["assignments"]]
    for idents, fine in ((named, False), (numbered, True), ([f"a{n}" for n in range(6)], True),
                         ([f"{prefix}-{i}" for i in named], False)):
        made["assignments"] = [{**a, "id": i} for a, i in zip(made["assignments"], idents)]
        C.write_document(plan, made)
        out = tmp_path / f"{idents[0]}.csv"
        shell("sheet", "blank", plan, "--out", out, code=0 if fine else 1)
        assert out.exists() == fine and ("an id on the form" in shell.err) != fine
    assert not form.exists()


@pytest.mark.parametrize("suffix, code", [("", 0), ("{arm}", 1)])
def test_a_sheet_whose_component_names_a_candidate_is_refused(shell, tmp_path, suffix, code):
    folder = simulated("gated", tmp_path / "study")
    arm = sorted({r["arm"] for r in rows_of(folder, C.RUNS_FILE)})[-1]
    change_rows(folder, C.RUNS_FILE, lambda rows: [{**r, "simulated": False} for r in rows])
    rubric = (folder / "rubric.json").read_text()
    old = json.loads(rubric)["components"][0]["id"]
    new = old + suffix.format(arm=arm)
    (folder / "rubric.json").write_text(rubric.replace(f'"{old}"', f'"{new}"'))
    change_rows(folder, C.SCORES_FILE, lambda rows: [{**r, "component": new} if r["component"] == old else r
                                                     for r in rows])
    if (folder / "value.json").exists():
        (folder / "value.json").write_text((folder / "value.json").read_text().replace(f'"{old}"', f'"{new}"'))
    shell.json("study", "import", folder, "--study", "s")
    quick_fit(shell, "s")
    plan, form = tmp_path / "plan.json", tmp_path / "form.csv"
    shell.json("labels", "--n", "6", "--reviewer", "reviewer", "--out", plan)
    shell("sheet", "blank", plan, "--out", form, code=code)
    assert form.exists() == (code == 0) and (code == 0 or "an id on the form" in shell.err)


def change_one(form, rubric, **more):
    """Change the answer of the first row of a form that has been read, and set some other cells of that row."""
    with open(form, newline="") as held:
        rows = list(csv.DictReader(held))
    row = rows[0]
    scale = C.component(rubric, row["component"])["scale"]
    row["value"] = str(scale["levels"][0] if scale["kind"] == "levels" else 0)
    row.update(more)
    with open(form, "w", newline="") as held:
        out = csv.DictWriter(held, list({k: None for r in rows for k in r}))
        out.writeheader()
        out.writerows(rows)
    return row


def test_a_changed_answer_of_a_form_is_refused_unless_it_is_a_correction(shell, blind, tmp_path):
    plan, form = tmp_path / "plan.json", tmp_path / "form.csv"
    shell.json("labels", "--n", "8", "--reviewer", "reviewer", "--out", plan)
    shell("sheet", "blank", plan, "--out", form)
    rubric = shell.tables("s").rubric
    fill(form, rubric)
    shell.json("sheet", "read", form, "--plan", plan)
    stamp = shell.stamp()
    old_row = shell.tables("s").scores
    row = change_one(form, rubric)
    held, = [r for r in old_row if r.get("assignment") == row["assignment"] and r["component"] == row["component"]]
    shell("sheet", "read", form, "--plan", plan, code=1)
    assert row["assignment"] in shell.err and held["id"] in shell.err and "nothing was written" in shell.err
    assert shell.stamp() == stamp

    change_one(form, rubric, replaces=held["id"])
    got = shell.json("sheet", "read", form, "--plan", plan)
    assert got["new"]["scores"] == 1 and got["log"]["refused"] == 0
    live, gone = C.live(shell.tables("s").scores)
    mine = [r for r in live if r.get("assignment") == row["assignment"] and r["component"] == row["component"]]
    assert len(mine) == 1 and mine[0]["value"] != held["value"] and held["id"] in {e["id"] for e in gone}
    stamp = shell.stamp()
    assert shell.json("sheet", "read", form, "--plan", plan)["new"]["scores"] == 0 and shell.stamp() == stamp
    change_one(form, rubric, replaces="", observed_at="2026-12-30T09:00:00-08:00")  # the same answer, at another time
    assert shell.json("sheet", "read", form, "--plan", plan)["new"]["scores"] == 0 and shell.stamp() == stamp
    change_one(form, rubric, replaces=held["id"], value=str(held["value"]), observed_at="2026-12-30T09:00:00-08:00")
    shell("sheet", "read", form, "--plan", plan, code=1)  # what it names is not the answer that is read
    assert mine[0]["id"] in shell.err and shell.stamp() == stamp


def read_once(shell, tmp_path):
    """A form that was filled and read: its file, its rows, and the plan."""
    plan, form = tmp_path / "plan.json", tmp_path / "form.csv"
    shell.json("labels", "--n", "8", "--reviewer", "reviewer", "--out", plan)
    shell("sheet", "blank", plan, "--out", form)
    rows = fill(form, shell.tables("s").rubric)
    shell.json("sheet", "read", form, "--plan", plan)
    return plan, form, rows


def sheet_of(form, rows):
    """Write rows as a form."""
    with open(form, "w", newline="") as held:
        out = csv.DictWriter(held, list({k: None for r in rows for k in r}))
        out.writeheader()
        out.writerows(rows)


def answer_to(shell, row):
    """The answers of the log to a row of a form that count."""
    live, _ = C.live(shell.tables("s").scores)
    return [r for r in live if (r.get("assignment"), r["component"], r.get("item") or "") == (
        row["assignment"], row["component"], row["item"])]


@pytest.mark.parametrize("asked", [True, False])
def test_a_correction_of_the_answer_to_another_question_is_refused(shell, blind, tmp_path, asked):
    """The first answer to an assignment, and an answer to none, that name the answer to another one."""
    plan, form, rows = read_once(shell, tmp_path)
    other, = answer_to(shell, rows[0])
    new = next(r for r in rows if r["run"] != rows[0]["run"])
    blank = {**new, "observed_at": "2026-12-30T09:00:00-08:00", "replaces": other["id"], "id": "new"}
    if asked:
        again = json.loads(plan.read_text())
        row = next(a for a in again["assignments"] if a["id"] == new["assignment"])
        again["assignments"] = [{**row, "id": "other"}]
        C.write_document(plan, again)
        blank["assignment"] = "other"
    else:
        blank["assignment"] = ""
    sheet_of(form, [blank])
    stamp = shell.stamp()
    shell("sheet", "read", form, *(["--plan", plan] if asked else []), code=1)
    assert '"new"' in shell.err and other["id"] in shell.err and "same question" in shell.err
    assert shell.stamp() == stamp and [r["id"] for r in answer_to(shell, rows[0])] == [other["id"]]


def test_a_correction_of_what_an_answer_cost_is_kept(shell, blind, tmp_path):
    plan, form, rows = read_once(shell, tmp_path)
    first, = answer_to(shell, rows[0])
    at = "2026-12-30T09:00:00-08:00"
    sheet_of(form, [{**rows[0], "id": "c1", "replaces": first["id"], "cost_usd": "0.10", "observed_at": at}])
    assert shell.json("sheet", "read", form, "--plan", plan)["new"]["scores"] == 1
    sheet_of(form, [{**rows[0], "id": "c2", "replaces": "c1", "cost_usd": "1.00", "observed_at": at}])
    assert shell.json("sheet", "read", form, "--plan", plan)["new"]["scores"] == 1
    held, = answer_to(shell, rows[0])
    assert (held["id"], held["cost_usd"], held["value"]) == ("c2", 1.0, first["value"])
    stamp = shell.stamp()
    assert shell.json("sheet", "read", form, "--plan", plan)["new"]["scores"] == 0 and shell.stamp() == stamp
    sheet_of(form, [{**rows[0], "id": "c3", "replaces": "", "cost_usd": "2.00", "observed_at": at}])
    shell("sheet", "read", form, "--plan", plan, code=1)  # another cost, and no word of what it corrects
    assert '"c2"' in shell.err and shell.stamp() == stamp
    sheet_of(form, [{**rows[0], "id": "c4", "replaces": "c1", "cost_usd": "2.00", "observed_at": at}])
    shell("sheet", "read", form, "--plan", plan, code=1)  # what it names does not count any more
    assert '"c2"' in shell.err and shell.stamp() == stamp


def test_an_answer_without_an_assignment_corrects_one_like_it(shell, blind, tmp_path):
    _, form, rows = read_once(shell, tmp_path)
    plain = {**rows[0], "assignment": "", "observed_at": "2026-12-30T09:00:00-08:00"}
    sheet_of(form, [{**plain, "id": "p1", "replaces": ""}])
    assert shell.json("sheet", "read", form)["new"]["scores"] == 1
    sheet_of(form, [{**plain, "id": "p2", "replaces": "p1"}])
    assert shell.json("sheet", "read", form)["new"]["scores"] == 1
    live, gone = C.live(shell.tables("s").scores)
    assert "p1" in {e["id"] for e in gone} and "p2" in {r["id"] for r in live}


def test_a_form_that_another_one_overtook_is_not_read(shell, blind, tmp_path, monkeypatch):
    """Two corrections of one answer on the same application: the second is read while the first is planned."""
    plan, form, rows = read_once(shell, tmp_path)
    first, = answer_to(shell, rows[0])
    row = {**rows[0], "replaces": first["id"], "observed_at": "2026-12-30T09:00:00-08:00"}
    other, real, overtaken = tmp_path / "other.csv", sheet.read, []
    sheet_of(form, [{**row, "id": "one"}])
    sheet_of(other, [{**row, "id": "two"}])

    def read(*args):
        made = real(*args)
        if not overtaken:
            overtaken.append(True)
            shell.json("sheet", "read", other, "--plan", plan)
            pipeline.refresh(shell.app)
        return made

    monkeypatch.setattr(sheet, "read", read)
    shell("sheet", "read", form, "--plan", plan, code=EXIT_LOCKED)
    assert [r["id"] for r in answer_to(shell, rows[0])] == ["two"]


def test_a_comparison_is_corrected_and_one_that_names_another_is_refused(shell, tmp_path):
    shell.json("study", "import", simulated("pairs", tmp_path / "study"), "--study", "s", "--allow-simulated")
    quick_fit(shell, "s", truth_of(tmp_path / "study"), relative=("final/overall",))
    plan, form = tmp_path / "plan.json", tmp_path / "form.csv"
    shell("labels", "--n", "6", "--ask", "pairs", "--reviewer", "reviewer", "--out", plan)
    shell("sheet", "blank", plan, "--out", form)
    with open(form, newline="") as held:
        rows = [{**row, "choice": "left"} for row in csv.DictReader(held)]
    sheet_of(form, rows)
    shell.json("sheet", "read", form, "--plan", plan)
    held = {r["assignment"]: r["id"] for r in shell.tables("s").pairs if r.get("assignment")}
    other = next(r["id"] for r in shell.tables("s").pairs if not r.get("assignment"))
    at, stamp, a = "2026-12-30T09:00:00-08:00", shell.stamp(), rows[0]
    sheet_of(form, [{**a, "id": "p1", "replaces": other, "choice": "right", "observed_at": at}])
    shell("sheet", "read", form, "--plan", plan, code=1)
    assert held[a["assignment"]] in shell.err and shell.stamp() == stamp
    sheet_of(form, [{**a, "id": "p1", "replaces": other, "assignment": "", "observed_at": at}])
    shell("sheet", "read", form, code=1)
    assert "same question" in shell.err and shell.stamp() == stamp
    sheet_of(form, [{**a, "id": "p1", "replaces": held[a["assignment"]], "choice": "left", "cost_usd": "2",
                     "observed_at": at}])
    assert shell.json("sheet", "read", form, "--plan", plan)["new"]["pairs"] == 1
    live, gone = C.live(shell.tables("s").pairs, C.PAIRS_FILE)
    assert held[a["assignment"]] in {e["id"] for e in gone} and "p1" in {r["id"] for r in live}


def test_two_answers_to_one_question_on_a_form_are_refused(shell, blind, tmp_path):
    plan, form = tmp_path / "plan.json", tmp_path / "form.csv"
    shell.json("labels", "--n", "8", "--reviewer", "reviewer", "--out", plan)
    shell("sheet", "blank", plan, "--out", form)
    rubric, stamp = shell.tables("s").rubric, shell.stamp()
    rows = fill(form, rubric)
    levels = C.component(rubric, rows[0]["component"])["scale"].get("levels", [0])
    with open(form, "a", newline="") as held:
        csv.DictWriter(held, list(rows[0])).writerow({**rows[0], "value": levels[0]})
    shell("sheet", "read", form, "--plan", plan, code=1)
    assert rows[0]["assignment"] in shell.err and shell.stamp() == stamp


def test_a_changed_comparison_of_a_form_is_refused(shell, tmp_path):
    shell.json("study", "import", simulated("pairs", tmp_path / "study"), "--study", "s", "--allow-simulated")
    quick_fit(shell, "s", truth_of(tmp_path / "study"), relative=("final/overall",))
    plan, form = tmp_path / "plan.json", tmp_path / "form.csv"
    shell("labels", "--n", "6", "--ask", "pairs", "--reviewer", "reviewer", "--out", plan)
    shell("sheet", "blank", plan, "--out", form)
    with open(form, newline="") as held:
        rows = list(csv.DictReader(held))
    for row in rows:
        row["choice"] = "left"
    with open(form, "w", newline="") as held:
        out = csv.DictWriter(held, list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    shell.json("sheet", "read", form, "--plan", plan)
    stamp = shell.stamp()
    rows[0]["choice"] = "right"
    with open(form, "w", newline="") as held:
        out = csv.DictWriter(held, list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    shell("sheet", "read", form, "--plan", plan, code=1)
    assert rows[0]["assignment"] in shell.err and shell.stamp() == stamp


def test_a_sheet_of_comparisons_is_read_beside_one_of_scores(shell, tmp_path):
    shell.json("study", "import", simulated("pairs", tmp_path / "study"), "--study", "s", "--allow-simulated")
    quick_fit(shell, "s", truth_of(tmp_path / "study"), relative=("final/overall",))
    plan, form = tmp_path / "plan.json", tmp_path / "form.csv"
    text = shell("labels", "--n", "6", "--ask", "pairs", "--reviewer", "reviewer", "--out", plan)
    text += shell("sheet", "blank", plan, "--out", form) + form.read_text()
    assert not WORDS.search(text)
    assert form.read_text().splitlines()[0] == ",".join(labels.PAIR_FORM)
    with open(form, newline="") as held:
        rows = list(csv.DictReader(held))
    for n, row in enumerate(rows):
        row["choice"] = ("left", "right", "tie")[n % 3] if n else ""
    with open(form, "w", newline="") as held:
        out = csv.DictWriter(held, list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    before = len(shell.tables("s").pairs)
    got = shell.json("sheet", "read", form, "--plan", plan)
    assert got["new"] == {"scores": 0, "pairs": len(rows) - 1} and len(got["not_used"]) == 1
    assert "no choice" in json.dumps(got["not_used"])
    pairs = shell.tables("s").pairs
    assert len(pairs) == before + len(rows) - 1
    mine = {(p["a"], p["b"]): p["verdict"] for p in pairs if p.get("assignment")}
    for row in rows[1:]:
        other = {"a": "b", "b": "a"}[row["shown_first"]]
        assert mine[row["a"], row["b"]] == {"left": row["shown_first"], "right": other, "tie": "tie"}[row["choice"]]
    assert shell.json("sheet", "read", form, "--plan", plan)["new"] == {"scores": 0, "pairs": 0}
    shell("sheet", "read", form, form, "--plan", plan, code=1)
    assert "one form of scores and one of comparisons" in shell.err


def test_a_broken_sheet_is_refused_and_nothing_is_written(shell, blind, tmp_path):
    plan, form = tmp_path / "plan.json", tmp_path / "form.csv"
    shell.json("labels", "--n", "8", "--reviewer", "reviewer", "--out", plan)
    shell("sheet", "blank", plan, "--out", form)
    fill(form, shell.tables("s").rubric)
    form.write_text(form.read_text().replace(",1,", ",seven,", 1))
    stamp = shell.stamp()
    shell("sheet", "read", form, "--plan", plan, code=1)
    assert shell.err.startswith("error: ") and shell.stamp() == stamp
    shell("sheet", "read", tmp_path / "nowhere.csv", code=1)
    assert "nowhere.csv" in shell.err
