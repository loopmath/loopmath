"""The one way from a run line to an OCP document."""

from __future__ import annotations

import copy
from typing import Any, Iterable, Mapping

from ..harness_runs.ocp import to_ocp
from ..ocp import conformance
from . import cost
from . import ext as exts
from .lines import key_of, line_id, line_time, named_files, replaces_of
from .readings import READING_KEY, Reading, attached_signals, holds_text, reading_order, to_signal
from .times import START
from .values import is_number

LOG_KEY = "dev.loopmath.log"
CHOSEN_KEY = "dev.loopmath.chosen"
ASKED_KEY = "dev.loopmath.asked"


def project_run(row: Mapping[str, Any], experiment: Any, readings: Iterable[Reading], prices: Any, *,
                document: Mapping[str, Any] | None = None, asked: Mapping[str, Any] | None = None,
                replaces: bool = True) -> dict[str, Any]:
    """The OCP document of a run line. The same line, readings and price table give the same bytes.

    `readings` are those of `readings.of_run`. `document` is the attached document, for a line that names one. `asked`
    is how the run counts, as `state.classify` gives it. `replaces` is whether the row's own `replaces` holds. Raises
    ValueError for a row that cannot be a document.
    """
    attached = bool(named_files(dict(row)))
    if attached:
        doc = _attached(row, document)
        default = line_time(dict(row)) or doc["run"].get("started_at") or START
    else:
        default = line_time(dict(row)) or (experiment.at if experiment is not None else None) or START
        doc = _converted(row, experiment, default, prices)
    run = doc["run"]
    own = sorted(readings, key=reading_order)
    signals = [to_signal(r, default) for r in own]
    if experiment is None or attached:  # its own signals are read as they always were
        taken = {s["id"] for s in signals}
        signals = [s for s in run.get("signals") or [] if s["id"] not in taken] + signals
    run["signals"] = signals
    if any(holds_text(r) for r in own):
        doc["privacy"] = {**doc.get("privacy", {}), "profile": "full"}
    ext = run.setdefault("ext", {})
    ext[cost.COST_KEY] = _dollars(row, doc, prices)
    for member, said in ((CHOSEN_KEY, row.get("chosen") if row.get("experiment") else None), (ASKED_KEY, asked)):
        ext.pop(member, None)  # the line says it, not an attached document
        if said is not None:
            ext[member] = copy.deepcopy(dict(said))
    ext[LOG_KEY] = _log(row, own, replaces)
    return doc


def document_problems(document: Any) -> list[str]:
    """Why a run's document cannot be read: it is no OCP document, or what it holds of a reading is not of its form."""
    errors = [f"{f.path}: {f.message}" for f in conformance.validate_doc(document) if f.level == "error"]
    return errors or [w["text"] for w in exts.check_ext(document)
                      if w["code"] == "bad_ext_value" and w["key"] == READING_KEY]


def _attached(row: Mapping[str, Any], document: Mapping[str, Any] | None) -> dict[str, Any]:
    if document is None:
        raise ValueError(f"document {named_files(dict(row))[0]} is not there")
    errors = document_problems(document)
    if errors:
        raise ValueError("document: " + "; ".join(errors))
    if not isinstance(document.get("run"), Mapping) or document["run"].get("id") != line_id(dict(row)):
        raise ValueError("document: its run has another id")
    doc = copy.deepcopy(dict(document))
    doc["run"]["signals"] = attached_signals(doc["run"].get("signals"))
    return doc


def _converted(row: Mapping[str, Any], experiment: Any, default: str, prices: Any) -> dict[str, Any]:
    out = {k: v for k, v in row.items() if k not in ("chosen", "document", "replaces")}
    if experiment is not None:
        out.pop("outcome", None)
    if isinstance(out.get("harness"), str):  # a folder on the machine that wrote the row
        del out["harness"]
    doc = to_ocp(out, observed_default=default, prices=prices)
    if experiment is not None:
        doc["ocp"] = "0.4"
        doc["producer"]["capabilities"]["flow"] = True
        run = doc["run"]
        run["flow"] = {"id": experiment.id, "version": 1, "digest": experiment.digest, "arm": row["arm"]}
        run["acceptance_rule"] = copy.deepcopy(experiment.acceptance_rule)
        run["labels"] = {**run.get("labels", {}), "arm": row["arm"]}
    return doc


def _dollars(row: Mapping[str, Any], doc: Mapping[str, Any], prices: Any) -> dict[str, Any]:
    usd, source = cost.of_row(row, prices)
    if usd is None and named_files(dict(row)) and not is_number((row.get("cost") or {}).get("usd")):
        return cost.of_document(doc, prices)
    return cost.record(usd, source, prices)


def _log(row: Mapping[str, Any], readings: list[Reading], replaces: bool) -> dict[str, Any]:
    ident = line_id(dict(row))
    key = key_of(dict(row))
    folded = sorted(r["id"] for r in readings if not r["id"].startswith(f"{ident}#outcome/"))
    out: dict[str, Any] = {"run": ident, "lines": [ident, *folded], "at": line_time(dict(row)),
                           "status": row.get("status") or "done"}
    if key is not None:
        out.update(experiment=key[0], arm=key[1], task=key[2], pair=row.get("pair") or None)
    if replaces and (target := replaces_of(dict(row))) is not None:
        out["replaces"] = target
    if isinstance(row.get("harness"), str):
        out["harness"] = row["harness"]
    return out
