"""A blank form of a labels plan for a person, and reading a filled one back.

A form names the run, the step and what to score. It never names the candidate: a plan with an id or a reference that
spells out an arm, a model or a model family is refused, as when the plan is made.
"""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path
from typing import Any, Sequence

from ..eval import contracts as C
from ..eval import fitfile as F
from ..eval import labels
from ..eval.adapters.log import Tables
from . import study, tools

NOT_BLIND = ("the sheet would not be blind: {n} of {of} assignments have a run id or a reference that spells out an "
             "arm, a model or a model family. Give the runs ids and references that do not name the configuration "
             "(r001, outputs/r001), take the study in under those ids, fit again and make a new plan")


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
    named = labels.identifying(found, offers)
    if named and not labels.all_simulated(found, folder, offers):
        raise study.Refused([NOT_BLIND.format(n=named, of=len(offers))])
    return labels.forms(labels.Result(made, {}, {}, found, folder))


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
    """The rows of filled forms that a study does not have yet, and the lines of the forms that gave none."""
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
    out = Tables(found.rubric, found.judges)
    for name in ("scores", "pairs"):
        held = {row["id"] for row in getattr(found, name)}
        setattr(out, name, [row for row in getattr(after, name) if row["id"] not in held])
    return out, payload["not_used"]


def _of_pairs(form: str) -> bool:
    try:
        with open(form, encoding="utf-8-sig", newline="") as held:
            header = {name.strip().lower() for name in next(csv.reader(held), [])}
    except (UnicodeDecodeError, csv.Error) as exc:
        raise study.Refused([f"{form} is no CSV file: {exc}"]) from None
    return {"a", "b"} <= header
