"""The base with one edit, for each edit of a list. An edit is a part and the value it takes.

The list is the values that parts may take (`parts`), or the allowed edits of an OCP flow document (`flow`), which
`loopmath.flows.edits` reads. An allowed edit becomes a part with the name of the place it changes:

| Edit | Part | Value |
|---|---|---|
| model at P | `P.model` | the model's id |
| effort at P | `P.effort` | the effort |
| option K at P | `P.options.K` | the option's value |
| width at P | `P.width` | the width |
| drop P | `P.drop` | true |
| round budget | `control.budget` | the budget |
| add check C | `check.C` | the check object |
| remove check C | `check.C` | `removed` |
| merge M | `merge.M` | true |
"""

from __future__ import annotations

import copy
from dataclasses import replace
from typing import Any, Mapping

from ..contracts import warnings
from ..contracts.experiment import Experiment
from ..contracts.values import same_json
from .common import BuiltIn, Edit, New, Proposal, count_option, label_of, parts_option

warnings.register("edit_not_allowed", "{edit} is left out: {why}", "Change the list of allowed edits to try it.")


class Edits(BuiltIn):
    """One candidate for each edit, in the order of the list. An edit that changes nothing is left out."""

    def proposal(self, experiment: Experiment, report: Mapping[str, Any], options: Mapping[str, Any]) -> Proposal:
        """The candidates, with the warnings. Raises ValueError for options that cannot be read."""
        found, said = edits_of(experiment, options)
        new = New(experiment, report, count_option(options))
        if new.base is None:
            return Proposal([], [warnings.make("generate_no_base", how="edits", experiment=experiment.id)])
        for edit in found:
            if not new.add({edit.part: edit.value}, edit.label):
                break
        return Proposal(new.out, said + new.cut("edits"))


def edits_of(experiment: Experiment, options: Mapping[str, Any]) -> tuple[list[Edit], list[dict[str, Any]]]:
    """The edits that options list, and a warning for each allowed edit that cannot be tried. A part that is stated with
    the value of an allowed edit is that edit: it is checked as one, and left out when it cannot be tried. Raises
    ValueError."""
    out = [Edit(part, value, label_of(part, value))
           for part, values in parts_option(experiment, options).items() for value in values]
    if options.get("flow") is None:
        return out, []
    from ..flows import edits as carried

    arms, excluded = carried.candidates(flow_of(options["flow"]))
    allowed = [Edit(*part_of(arm.edits[0]), label=arm.id, arm=arm, at=at) for at, arm in enumerate(arms)]
    left = [Edit(*part_of(e.edit), label=label_of(*part_of(e.edit))) for e in excluded]
    stated = []
    for edit in out:
        one = next((one for one in allowed if _same(one, edit)), None)
        if one is not None:
            stated.append(replace(one, label=edit.label))
        elif not any(_same(one, edit) for one in left):
            stated.append(edit)
    return stated + allowed, [warnings.make("edit_not_allowed", edit=one.label, why=e.reason)
                              for one, e in zip(left, excluded)]


def _same(one: Edit, two: Edit) -> bool:
    return one.part == two.part and same_json(one.value, two.value)


def flow_of(doc: Any) -> Any:
    """The flow of an OCP flow document. Raises ValueError, naming what is wrong with it."""
    from ..flows.records import Flow
    from ..ocp import conformance

    if not isinstance(doc, dict) or doc.get("kind") != "flow":
        raise ValueError("flow: an OCP flow document (kind flow), which lists the allowed edits")
    errors = [f for f in conformance.validate_doc(doc) if f.level == "error"]
    if errors:
        raise ValueError("flow: " + "; ".join(f"{f.code} at {f.path}: {f.message}" for f in errors))
    flow = Flow.from_document(doc)
    if flow.allow is None:
        raise ValueError("flow: the document lists no allowed edits (flow.allow)")
    return flow


def part_of(edit: Any) -> tuple[str, Any]:
    """The part and the value of one allowed edit. The table at the top of this module says which."""
    from ..ocp.canonical import model_key

    kind, at, value = edit.kind, edit.piece, copy.deepcopy(edit.value)
    if kind == "model":
        return f"{at}.model", model_key(value) or value
    if kind == "option":
        return f"{at}.options.{edit.key}", value
    if kind == "drop":
        return f"{at}.drop", True
    if kind == "budget":
        return "control.budget", value
    if kind == "check_add":
        return f"check.{value.get('id') if isinstance(value, dict) else value}", value
    if kind == "check_remove":
        return f"check.{value}", "removed"
    if kind == "merge":
        return f"merge.{value}", True
    return f"{at}.{kind}", value  # effort and width
