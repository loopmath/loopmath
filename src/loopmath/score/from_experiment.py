"""A judge study made from an experiment's own lines: `loopmath score study from-experiment`.

A runner records each run once, as a row with its stages, and its judges' scores once, as score lines. `next` and
`describe` read those. This makes the tables of a judge study from the same lines, so `score fit`, `score steps` and
`score trust` read them too, with no second recording:

- each run that did not fail becomes a study run: its id, its task as the input, its arm, its dollars, and one step for
  each step of the rubric, with the setting of the stage that made it. A step takes the stage piece of its own name;
  `final`, when no piece has that name, takes the piece most runs of the arm end on; `steps` names another piece for a
  step. A run that never reached a step (a request turned away early) takes that step's setting from another run of
  its arm, since all runs of an arm run one config. A simulated run stays simulated, so the study refuses it unless
  simulated runs are allowed;
- each score line of a judge that the judges file lists, on a component of the rubric, becomes a reading: the component
  is the line's criterion, else its score's name, and the step is the line's step, else `final`.

The study's lines carry the study's id, so they never count for the experiment, and the experiment's lines never count
for the study. A reading is on the scale its score line was written on: the rubric gives the component that scale.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable, Mapping

from ..contracts.state import LOG_KEY, readings_of
from ..eval import contracts as C
from ..eval.adapters import ocp
from ..eval.adapters.log import Tables
from ..harness_runs.ocp import NS as ROW_KEY
from ..ocp.conformance import SIMULATE_KEY
from .study import Refused

FAILED = "failed"


def step_map(given: Iterable[str]) -> dict[str, str]:
    """`STEP=PIECE` options as a map from a rubric step to the stage piece that makes it."""
    out: dict[str, str] = {}
    problems: list[str] = []
    for text in given:
        step, sep, piece = text.partition("=")
        if not sep or not step.strip() or not piece.strip():
            problems.append(f"--step {text!r}: give STEP=PIECE, such as final=work")
        elif step.strip() in out:
            problems.append(f"--step: the step {step.strip()!r} is named twice")
        else:
            out[step.strip()] = piece.strip()
    if problems:
        raise Refused(problems)
    return out


def tables(store: Any, experiment: str, rubric: Any, judges: Any, value: Any = None,
           steps: Mapping[str, str] | None = None) -> Tables:
    """The tables of a judge study made from an experiment's runs and score lines. A run with no stage for a step of
    the rubric refuses the whole study, naming the run, the step and the pieces it has."""
    rubric, judges = C.validate_rubric(rubric), C.validate_judges(judges)
    value = C.validate_value(value) if value is not None else None
    steps = dict(steps or {})
    unknown = sorted(set(steps) - set(rubric["steps"]))
    if unknown:
        raise Refused([f"--step {s}: the rubric has no step {s!r}; its steps are {', '.join(rubric['steps'])}"
                       for s in unknown])
    named = {judge["id"] for judge in judges["judges"]}
    components = {comp["id"]: list(comp["applies_to"]) for comp in rubric["components"]}
    ref = C.rubric_ref(rubric)
    runs: list[dict] = []
    scores: list[dict] = []
    problems: list[str] = []
    documents = store.runs(experiment)
    if not documents:
        raise Refused([f"the experiment {experiment!r} has no runs in the log"])
    read = []
    for doc in documents:
        log = doc["run"]["ext"][LOG_KEY]
        if (log.get("status") or "done") == FAILED:
            continue  # a failed run gave no output to judge
        read.append((doc, log, ocp.run_row(doc, "the log")))
    last: dict[str, Counter] = {}  # the piece each arm's runs end on, and how often
    for _, log, row in read:
        last.setdefault(log["arm"], Counter())[row["steps"][-1]["step"]] += 1
    kept = []
    for doc, log, row in read:
        have = {s["step"]: s for s in row["steps"]}
        usual = last[log["arm"]].most_common(1)[0][0]  # ties: the piece seen first
        made = {}
        for step in rubric["steps"]:
            piece = steps.get(step) or (step if step in have or step != C.FINAL else usual)
            if piece in have:
                made[step] = {**have[piece], "step": step}
        kept.append((doc, log, row, made))
    of_arm: dict[tuple[str, str], dict] = {}  # an arm's setting for a step, from its runs that ran it
    for _, log, _, made in kept:
        for step, setting in made.items():
            of_arm.setdefault((log["arm"], step), setting)
    for doc, log, row, made in kept:
        missing = [step for step in rubric["steps"] if step not in made and (log["arm"], step) not in of_arm]
        if missing:
            problems.append(f"run {log['run']!r}: no run of {log['arm']!r} has a stage for the step {missing[0]!r}; "
                            f"this one has {', '.join(s['step'] for s in row['steps'])}. Name one with "
                            f"--step {missing[0]}=PIECE")
            continue
        run = {"schema": C.SCHEMA_RUNS, "run": log["run"], "input": log["task"], "arm": log["arm"],
               "steps": [made.get(step) or of_arm[(log["arm"], step)] for step in rubric["steps"]],
               "simulated": _simulated(doc, row)}
        if row.get("cost_usd") is not None:
            run["cost_usd"] = row["cost_usd"]
        runs.append(C.validate_run(run, "the experiment's runs"))
        scores += _readings(log["run"], readings_of(doc), named, components, ref, problems)
    if problems:
        raise Refused(problems)
    return Tables(rubric, judges, value, runs=runs, scores=scores)


def _simulated(doc: Mapping[str, Any], row: Mapping[str, Any]) -> bool:
    """Whether a run was simulated: the marker on its run, or on the row it was recorded as."""
    kept = doc["run"].get("ext", {}).get(ROW_KEY) or {}
    row_ext = kept.get("row_ext") if isinstance(kept.get("row_ext"), dict) else {}
    return bool(row.get("simulated")) or isinstance(row_ext.get(SIMULATE_KEY), dict)


def _readings(run: str, found: Iterable[Mapping[str, Any]], named: set[str], components: Mapping[str, list[str]],
              ref: str, problems: list[str]) -> list[dict]:
    """The study's readings among a run's score lines. `components` gives the steps each component is scored at; a
    line at another step is a problem."""
    out = []
    for reading in found:
        component = reading.get("criterion") or reading.get("name")
        if reading.get("study") or reading["judge"] not in named or component not in components:
            continue
        if reading.get("value") is None:
            continue  # the judge ran and gave no score
        line = {"schema": C.SCHEMA_SCORES, "id": reading["id"], "run": run, "step": reading.get("step") or C.FINAL,
                "component": component, "judge": reading["judge"], "call": reading.get("call") or reading["id"],
                "value": reading["value"], "rubric": reading.get("rubric") or ref, "observed_at": reading["at"]}
        usd = (reading.get("cost") or {}).get("usd")
        if usd is not None:
            line["cost_usd"] = usd
        if reading.get("replaces"):
            line["replaces"] = reading["replaces"]
        if line["step"] not in components[component]:
            problems.append(f"score line {reading['id']!r} of run {run!r}: the component {component!r} is not scored "
                            f"at step {line['step']!r}; it applies to {', '.join(components[component])}. The log "
                            f"keeps every line: write it again under a new id, with \"step\" and "
                            f"\"replaces\": \"{reading['id']}\"")
            continue
        out.append(C.validate_score(line, "score line"))
    return out
