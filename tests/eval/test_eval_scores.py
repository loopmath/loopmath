"""`eval scores import | check | add | export`: the study folder, its checks and its way out to OCP.

Every refusal message is pinned. All data is synthetic.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from loopmath.eval import contracts as C
from loopmath.eval import scores as S
from loopmath.eval.adapters import ocp as A

STUDY = Path(__file__).resolve().parent / "data" / "study-small"
RUBRIC = str(STUDY / "rubric.json")
JUDGES = str(STUDY / "judges.json")
AT = "2026-02-03T10:00:00-08:00"
TABLES = (C.RUNS_FILE, C.SCORES_FILE, C.PAIRS_FILE, C.ITEMS_FILE)


def snapshot(folder: Path) -> dict:
    return {name: (folder / name).read_bytes() for name in TABLES if (folder / name).exists()}


def document(run: dict, **more) -> dict:
    """A small OCP 0.4 run document for one row of `runs.jsonl`."""
    settings = {s["step"]: {"harness": "cli", "effort": s.get("effort"),
                            "model": {"raw": s["model"]["id"], "id": s["model"]["id"], "family": s["model"]["family"]}}
                for s in run["steps"]}
    workflow = {"pieces": [{"id": s["step"], "role": "dev"} for s in run["steps"]], "edges": []}
    body = {"id": run["run"], "task": {"id": run["input"]}, "labels": {"arm": run["arm"]},
            "configuration": {"workflow": workflow, "settings": settings}, "signals": [], **more}
    return {"ocp": "0.4", "producer": {"name": "example", "version": "1"}, "privacy": {"profile": "metadata_only"},
            "run": body, "nodes": [], "edges": [], "attempts": [], "artifacts": []}


def by_id(rows: list[dict]) -> dict:
    return {row["id"]: row for row in rows}


# ---------------------------------------------------------------------------------------------------
# import: CSV files, forms and items


@pytest.mark.parametrize("text, component, value", [
    ("good", "clarity", "good"), ("7", "depth", 7), ("7.5", "depth", 7.5), ("1e1", "depth", 10.0), ("-2", None, -2),
    ("high", "depth", "high"), ("nan", "depth", "nan"), ("inf", None, "inf"), ("1", "numbers_right", 1),
    ("9" * 400, None, int("9" * 400)), ("1e999", None, "1e999"),
], ids=["level", "int", "float", "exponent", "negative", "word", "nan", "inf", "binary", "long", "overflow"])
def test_parse_value(text, component, value):
    rubric = C.read_document(RUBRIC, C.SCHEMA_RUBRIC)
    comp = None if component is None else C.component(rubric, component)
    got = S.parse_value(text, comp)
    assert got == value and type(got) is type(value)


# ---------------------------------------------------------------------------------------------------
# check


def reading(ident: str, **more) -> dict:
    return {"schema": C.SCHEMA_SCORES, "id": ident, "run": "baseline-01", "step": "final", "component": "depth",
            "judge": "judge-strong", "call": f"c-{ident}", "value": 5, "rubric": "brief@1", "observed_at": AT, **more}


def pair(ident: str, **more) -> dict:
    return {"schema": C.SCHEMA_PAIRS, "id": ident, "a": "baseline-01", "b": "strong-01", "step": "final",
            "component": "overall", "judge": "judge-strong", "call": f"c-{ident}", "shown_first": "a",
            "verdict": "a", "rubric": "brief@1", "observed_at": AT, **more}


CHECKS = [
    ("scores", reading("x1", component="speed"),
     'scores.jsonl: id "x1": component: unknown component "speed"; use one of numbers_right, clarity, depth, overall'),
    ("scores", reading("x1", judge="judge-new"),
     'scores.jsonl: id "x1": judge: unknown judge "judge-new"; use one of reviewer, judge-strong, judge-cheap, or '
     "add the judge to the judges file"),
    ("scores", reading("x1", step="plan"),
     'scores.jsonl: id "x1": step: unknown step "plan"; use one of draft, final'),
    ("scores", reading("x1", rubric="brief@2"),
     'scores.jsonl: id "x1": rubric: unknown rubric version "brief@2"; this check reads "brief@1": give the rubric '
     "the row was scored under"),
    ("scores", reading("x1", run="nobody"),
     'scores.jsonl: id "x1": run: no run "nobody" in runs.jsonl; import the run, or fix the reading'),
    ("scores", reading("x1", replaces="s9999"),
     'scores.jsonl: id "x1": replaces: "s9999" names no reading; name the id of the reading it corrects'),
    ("scores", reading("x1", call="c0001", component="numbers_right", value=1, judge="judge-strong"),
     'scores.jsonl: call "c0001": two readings of one call for the component "numbers_right" ("s0001" and "x1"); '
     "give a repeat its own call, or name the reading it corrects in replaces"),
    ("pairs", pair("y1", b="nobody"),
     'pairs.jsonl: id "y1": b: no run "nobody" in runs.jsonl; import the run, or fix the pair'),
    ("pairs", pair("y1", b="strong-02"),
     'pairs.jsonl: id "y1": the runs "baseline-01" and "strong-02" have different inputs ("case-01" and "case-02"); '
     "compare two runs of one input"),
    ("pairs", pair("y1", component="speed"),
     'pairs.jsonl: id "y1": component: unknown component "speed"; use one of numbers_right, clarity, depth, overall'),
    ("pairs", pair("y1", judge="judge-new"),
     'pairs.jsonl: id "y1": judge: unknown judge "judge-new"; use one of reviewer, judge-strong, judge-cheap, or '
     "add the judge to the judges file"),
    ("pairs", pair("y1", replaces="p999"),
     'pairs.jsonl: id "y1": replaces: "p999" names no pair; name the id of the pair it corrects'),
]


# ---------------------------------------------------------------------------------------------------
# add


READING = ("--run", "baseline-01", "--component", "depth", "--judge", "reviewer", "--value", "5")
PAIR = ("--pair", "baseline-01", "strong-01", "--judge", "reviewer", "--verdict", "a")
ADDS = [
    (("--judge", "reviewer", "--value", "5"),
     "eval scores add: give --run for a reading or --pair for a pair, one of the two; name the run scored, or the "
     "two runs compared"),
    ((*READING, "--pair", "baseline-01", "strong-01"),
     "eval scores add: give --run for a reading or --pair for a pair, one of the two; name the run scored, or the "
     "two runs compared"),
    ((*READING, "--verdict", "a"), "eval scores add: --verdict: not an option of a reading; remove it"),
    ((*READING, "--step", "draft"),
     'eval scores add: --step: the component "depth" is not scored at step "draft"; it applies to final'),
    ((*PAIR, "--value", "5"), "eval scores add: --value: not an option of a pair; remove it"),
    (("--run", "nobody", "--component", "depth", "--judge", "reviewer", "--value", "5"),
     'eval scores add: --run: no run "nobody" in runs.jsonl; name a run of the study, or import it first'),
    (("--run", "baseline-01", "--judge", "reviewer", "--value", "5"),
     "eval scores add: --component: missing; name the rubric component"),
    (("--run", "baseline-01", "--component", "speed", "--judge", "reviewer", "--value", "5"),
     'eval scores add: --component: unknown component "speed"; use one of numbers_right, clarity, depth, overall'),
    (("--run", "baseline-01", "--component", "depth", "--judge", "reviewer"),
     "eval scores add: --value: missing; give the raw score on the component's scale"),
    ((*READING, "--id", "s0001"),
     'eval scores add: --id: the reading id "s0001" is already in scores.jsonl; give a new id, and name the one it '
     "corrects in --replaces"),
    ((*READING, "--replaces", "s9999"),
     'eval scores add: --replaces: "s9999" names no reading of scores.jsonl; name the id of the reading it corrects'),
    (("--run", "baseline-01", "--component", "numbers_right", "--judge", "judge-strong", "--value", "1", "--call",
      "c0001"),
     'eval scores add: --call: the call "c0001" already has the reading "s0001" for the component "numbers_right"; '
     "give a repeat its own call, or name the reading it corrects in --replaces"),
    (("--pair", "baseline-01", "strong-02", "--judge", "reviewer", "--verdict", "a"),
     'eval scores add: --pair: the runs "baseline-01" and "strong-02" have different inputs; compare two runs of one '
     "input"),
    (("--pair", "baseline-01", "strong-01", "--judge", "reviewer"),
     "eval scores add: --verdict: missing; give a, b or tie"),
    ((*PAIR, "--replaces", "s0001"),
     'eval scores add: --replaces: "s0001" names no pair of pairs.jsonl; name the id of the pair it corrects'),
]


# ---------------------------------------------------------------------------------------------------
# Ids of records made by other tools (review 2 item 10, and preferences)

def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_of(name: str, input_id: str = "case-01", arm: str = "baseline") -> dict:
    return {"run": name, "input": input_id, "arm": arm, "steps": [
        {"step": "final", "model": {"id": f"model-{arm}", "family": arm}, "effort": "low"}]}


LEGACY = Path(__file__).resolve().parent / "data" / "ocp-0-4-4"  # written by loopmath 0.4.4 itself
def set_signal(**more):
    def change(name: str, run: dict) -> None:
        if name == "ab.json":
            run["signals"][0].update(more)
    return change


def set_preference(ident: str, **more):
    def change(name: str, run: dict) -> None:
        for preference in run.get("preferences", []):
            if preference["id"] == ident:
                preference.update(more)  # in every member's copy
    return change


LATER = "2026-02-03T11:00:00-08:00"
OTHER_EXT = {"org.example": {"batch": 2}}
# per change: the source as it is now, and as a new study reads it: (a.b's value, its time, f1's verdict,
# f1's judge, g1's verdict); the 0.4.4 study holds (4, 10:01, "a", "judge-1", "b")
CHANGES = {
    "unchanged": (None, (4, "2026-02-03T10:01:00-08:00", "a", "judge-1", "b")),
    "value": (set_signal(value=8), (8, "2026-02-03T10:01:00-08:00", "a", "judge-1", "b")),
    "signal metadata": (set_signal(observed_at=LATER, ext=OTHER_EXT), (4, LATER, "a", "judge-1", "b")),
    "verdict": (set_preference("f1", winner="r2"), (4, "2026-02-03T10:01:00-08:00", "b", "judge-1", "b")),
    "preference metadata": (set_preference("f1", judge={"kind": "model", "model": "judge-2"}, ext=OTHER_EXT),
                            (4, "2026-02-03T10:01:00-08:00", "a", "judge-2", "b")),
    "verdict on the default slate": (set_preference("g1", winner="r3"),
                                     (4, "2026-02-03T10:01:00-08:00", "a", "judge-1", "a")),
}
