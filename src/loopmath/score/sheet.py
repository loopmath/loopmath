"""A blank form of a labels plan for a person, and reading a filled one back.

A form names the run, the step and what to score. It never names the candidate: a plan with an id or a reference that
spells out an arm, a model or a model family is refused, as when the plan is made, and so is a form with such an id in
it. Its assignments are not looked at, which the plan numbers, nor its components and its reviewer, which are the same
for every candidate.
"""

from __future__ import annotations

import csv
import io
import tempfile
from pathlib import Path
from typing import Any, Sequence

from ..eval import contracts as C
from ..eval import fitfile as F
from ..eval import labels, scores
from ..eval.adapters.log import Tables
from . import study, tools

NOT_BLIND = ("the sheet would not be blind: {n} of {of} assignments have {what} that spells out an arm, a model or a "
             "model family. Give the runs and the items ids and references that do not name the configuration (r001, "
             "outputs/r001), take the study in under those ids, fit again and make a new plan")
CHANGED = ('the assignment "{assignment}" has another answer already, "{before}"; a row that corrects it names it in a '
           'column "replaces"')
SHOWN = ("run", "a", "b", "step", "item")  # what a form says of a candidate's work


def blank(plan: str, fit: str, folder: Path) -> tuple[str | None, str | None]:
    """The blank forms of a plan as CSV text: of its readings and of its comparisons, None for what it does not ask."""
    made, found = C.read_document(plan, C.SCHEMA_LABELS), F.read_fit(fit, allow_unconverged=True)
    at = {run: n for n, run in enumerate(found.index["runs"])}
    offers = []
    for row in made["assignments"]:
        places = [row["target"]] if row["ask"] == "score" else [row["a"], row["b"]]
        unknown = [p["run"] for p in places if p["run"] not in at]
        if unknown:
            raise study.Refused([f'{Path(plan).name}: assignment "{row["id"]}" is about the run "{unknown[0]}", which '
                                 "the fit does not have: give the plan of this study, or fit again"])
        offers.append(labels.Offer(row["ask"], tuple(at[p["run"]] for p in places), places[0]["step"], [], row["refs"]))
    forms, names = labels.forms(labels.Result(made, {}, {}, found, folder)), labels.naming(found)
    rows = [row for form in forms if form is not None for row in csv.DictReader(io.StringIO(form))]
    shown = {row["assignment"] for row in rows if any(names(row.get(m) or "") for m in SHOWN)}
    named = [(labels.identifying(found, offers), "a run id or a reference"), (len(shown), "an id on the form")]
    for n, what in named:
        if n and not labels.all_simulated(found, folder, offers):
            raise study.Refused([NOT_BLIND.format(n=n, of=len(offers), what=what)])
    return forms


def write(out: str, readings: str | None, pairs: str | None) -> list[str]:
    """Write the forms. A plan that asks for scores and for comparisons gives two: `labels.csv`, `labels.pairs.csv`."""
    path = Path(out).expanduser()
    files = [] if readings is None else [(path, readings)]
    if pairs is not None:
        files.append((path if readings is None else labels.pairs_form_path(path), pairs))
    taken = [file for file, _ in files if file.exists()]
    if taken:
        raise study.Refused([f"{taken[0]} is there already, and may be filled in: name a new file"])
    return [str(C.write_text_atomic(file, text)) for file, text in files]


def read(found: Tables, forms: Sequence[str], plan: str | None) -> tuple[Tables, list[dict[str, Any]]]:
    """The rows of filled forms that a study does not have yet, and the lines of the forms that gave none. What an
    assignment asked was answered once: another answer is refused, unless it names the one it corrects in `replaces`."""
    given: dict[str, str | None] = {"csv": None, "pairs_csv": None}
    for form in forms:
        kind = "pairs_csv" if _of_pairs(form) else "csv"
        if given[kind] is not None:
            raise study.Refused([f"{form}: one form of scores and one of comparisons are read at a time"])
        given[kind] = form
    with tempfile.TemporaryDirectory() as made:
        study.write_folder(made, found, every=True)
        said = tools.run("scores", "sheet read", True, eval_command="scores import", ocp=None, rows=None, items=None,
                         labels=plan, rubric=str(Path(made) / study.RUBRIC), pair_component=None, allow_simulated=True,
                         out=made, **given)
        payload = said.payload or {}
        if said.code or payload.get("refused"):
            raise study.Refused([entry["reason"] for entry in payload.get("refused", [])] or [said.beside.strip()])
        after = study.read_folder(made)
    out, changed = Tables(found.rubric, found.judges), []
    for name, file in (("scores", C.SCORES_FILE), ("pairs", C.PAIRS_FILE)):
        had, held = getattr(found, name), {row["id"] for row in getattr(found, name)}
        answers = {_asked(row): row for row in scores.read_rows(had, file) if row.get("assignment") is not None}
        for row in getattr(after, name):
            before = None if row.get("assignment") is None else answers.get(_asked(row))
            if row["id"] in held or (before is not None and _answer(row) == _answer(before)):
                continue
            if before is not None and row.get("replaces") != before["id"]:
                changed.append(CHANGED.format(assignment=row["assignment"], before=before["id"]))
                continue
            getattr(out, name).append(row)
            answers[_asked(row)] = row
    if changed:
        raise study.Refused(changed)
    return out, payload["not_used"]


def _asked(row: dict) -> tuple:
    """What a row answers: one thing that an assignment asks of a person."""
    runs = frozenset(row[m] for m in ("run", "a", "b") if row.get(m) is not None)
    return (runs, *(row.get(m) for m in ("assignment", "step", "component", "item", "judge")))


def _answer(row: dict) -> tuple:
    """The answer of a row: the score, or the run that a comparison prefers."""
    verdict = row.get("verdict")
    return row.get("value"), row.get("of"), row.get(verdict, verdict) if verdict is not None else None


def _of_pairs(form: str) -> bool:
    try:
        with open(form, encoding="utf-8-sig", newline="") as held:
            header = {name.strip().lower() for name in next(csv.reader(held), [])}
    except (UnicodeDecodeError, csv.Error) as exc:
        raise study.Refused([f"{form} is no CSV file: {exc}"]) from None
    return {"a", "b"} <= header
