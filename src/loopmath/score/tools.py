"""Today's judge tools under their new names.

A tool is a module of `loopmath.eval`. It runs as it does today, and what it prints is said again with the names of
`loopmath score` and with no word that only a decision may use (D10).
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import io
import json
import re
from dataclasses import dataclass
from typing import Any

SPECIAL = (  # what a tool says of an option, a file or an answer that is another one here
    ("give --out FILE for the plan and --form FILE for a blank form",
     "give --out FILE for the plan, and score sheet blank makes a form of it"),
    ("(eval scores import --items)", "(score study import, of a folder with the items)"),
    ("name the labels next assignment", "name the score labels assignment"),
    ("give the form with --csv or --pairs-csv", "give the form"),
    ("cut into a verdict", "cut into an answer"),
    ("no verdict", "no choice"),
    ("designed to keep the chance", "designed to hold the chance"),
)
NAMES = {"scores import": "score study import", "scores check": "score study check", "scores add": "score add",
         "scores export": "score study export", "labels next": "score labels", "rubric check": "score rubric check",
         "fit": "score fit", "judges": "score judges", "value": "score trust", "steps": "score steps",
         "simulate": "score simulate"}
KEYS = {"rare_verdict": "rare_answer", "undecided": "untested", "undecided_when": "untested_when"}
TOLD = ("by", "fix", "holds_when", "message", "notes", "problem", "reason", "warnings")  # members that a tool wrote
_EVAL = re.compile(rf"\b(?:loopmath )?eval ({'|'.join(NAMES)})\b")
_HEAD = re.compile(rf"^({'|'.join(n for n in NAMES if ' ' in n)})(?=:)")  # of a refusal


@dataclass(frozen=True)
class Said:
    """What a tool gave: its exit code, its text or its payload, and what it wrote beside it."""

    code: int
    text: str
    payload: dict[str, Any] | None
    beside: str


def run(module: str, name: str, as_json: bool, **options: Any) -> Said:
    """Run a tool with its options. `name` is the command here, which names the schema of its payload."""
    out, beside = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(beside):
        code = importlib.import_module(f"loopmath.eval.{module}").run(argparse.Namespace(json=as_json, **options))
    printed = out.getvalue()
    if not as_json or not printed.strip():
        return Said(code, say(printed), None, say(beside.getvalue()))
    return Said(code, "", {**_said(json.loads(printed)), "schema": schema_of(name)}, say(beside.getvalue()))


def schema_of(name: str) -> str:
    """The schema of what a command of the group prints."""
    return f"loopmath.score-{name.replace(' ', '-')}/1"


def say(text: str) -> str:
    """A text of a tool with the names of this group."""
    for old, new in SPECIAL:
        text = text.replace(old, new)
    return _HEAD.sub(lambda m: NAMES[m[1]], _EVAL.sub(lambda m: NAMES[m[1]], text))


def _said(value: Any, told: bool = False) -> Any:
    """A payload with the names of this group. A name that a person gave is left as it is."""
    if isinstance(value, dict):
        return {KEYS.get(k, k): _said(v, k in TOLD) for k, v in value.items()}
    if isinstance(value, list):
        return [_said(v, told) for v in value]
    return say(value) if told and isinstance(value, str) else value


# What the belief of a study says of its arms.

P = ("p_better", "p_within", "p_lower")  # of a comparison, those that the goal of the value file reads
NUMBERS_ONLY = "Numbers only. What to do with a candidate is for loopmath next to say, from an experiment."


def trust(fit_path: str, value_path: str, study: str, reference: str | None, strict: bool, allow_unconverged: bool,
          seed: int, plans: list[str] | None = None) -> dict[str, Any]:
    """`eval value` without its answer to the goal: how far the study's numbers can be trusted, and nothing else."""
    from pathlib import Path

    from ..eval import contracts as C
    from ..eval import value as V

    fit, spec, folder, warnings = V.read_inputs(argparse.Namespace(
        fit=fit_path, value=value_path, study=study, allow_unconverged=allow_unconverged))
    at, source = V.pick_reference(fit, reference, spec.objective)
    warnings += V.stale_warnings(fit, folder, strict)
    files: dict[str, Any] = {"fit": fit.path, "draws": fit.path.with_name(fit["draws"]["file"]), "value": value_path}
    made = V.report(fit, spec, at, seed)
    method = {k: v for k, v in made["method"].items() if k not in ("adopt_at", "reject_at")}
    compared = [{k: v for k, v in row.items() if k not in ("verdict", "rule", "reason")} for row in made["comparisons"]]
    out = {"experimental": True, "options": {"reference": fit.arms[at], "seed": seed, "strict": strict},
           "reference": fit.arms[at], "reference_source": source, **V.spec_record(fit, spec), "method": method,
           "arms": made["arms"], "comparisons": compared, "design_check": None}
    if plans:
        from ..eval import designcheck

        files.update({f"labels-{n}": path for n, path in enumerate(plans, 1)})
        files["scores"] = Path(folder) / C.SCORES_FILE
        out["design_check"] = designcheck.check_files(fit, folder, plans, seed=seed)
    out.update(inputs=C.input_digests(files), warnings=warnings)
    return {**_said(out), "schema": schema_of("trust")}


def trust_text(payload: dict[str, Any]) -> str:
    """The text, made from the payload alone."""
    from ..eval.value import fmt

    out = [f"score trust (experimental): {len(payload['arms'])} arms, reference {payload['reference']}, "
           f"goal {payload['objective']['kind']}", NUMBERS_ONLY]
    gated = {gate["dimension"] for gate in payload["gates"]}
    for row in payload["arms"]:
        cost = "" if row["cost_usd"] is None else f"  cost ${row['cost_usd']:.4g}"
        out.append(f"  {row['arm']}: value {fmt(row['value'])}  p_pass {fmt(row['p_pass'])}{cost}")
        out += [f"      gate {gate['dimension']} alone: {fmt(gate['p_pass'])}" for gate in row["gates"]]
        out += [f"      {comp['dimension']}: {fmt(comp['reported'])}" for comp in row["components"]
                if comp["weight"] or comp["dimension"] in gated]
    for row in payload["comparisons"]:
        p = "  ".join(f"{name} {'unknown' if row[name] is None else format(row[name], '.3f')}"
                      for name in P if name in row)
        out.append(f"  {row['arm']} against {row['reference']}: value {fmt(row['value'])}  "
                   f"p_pass {fmt(row['p_pass'])}  {p}")
    check = payload["design_check"]
    if check is not None:
        out.append(f"  beside it, from the labels alone ({100 * check['level']:.0f}% intervals, scores on 0 to 1): "
                   f"{check['flagged']} of {len(check['cells'])} cells flagged")
        out += [_cell(cell, fmt) for cell in check["cells"]]
    return "\n".join(out) + "\n"


def _cell(cell: dict[str, Any], fmt: Any) -> str:
    if cell["design"] is None or cell["design"]["interval"] == "withheld":
        return f"      {cell['arm']} {cell['dimension']}: {cell['n_labels']} labels, {cell['status']}"
    flag = f"  FLAGGED: gap {cell['gap']:+.3f}, joint sd {cell['joint_sd']:.3f}" if cell["flagged"] else ""
    if cell["model"] is None:
        flag = f"  {cell['status']}"
    return (f"      {cell['arm']} {cell['dimension']}: labels {fmt(cell['design'])} ({cell['design']['interval']}, "
            f"{cell['n_labels']} labels)  model {fmt(cell['model'])}{flag}")
