"""A fold over design: candidates that each have about half of the edits on. The belief's main effects are then the
effects of the edits.

The rows come from `loopmath.screen.design`. A row gives two candidates, one with the row's edits on and its mirror with
all the others on, so every edit is on in half of the candidates of the design. The design may hold the base, where no
edit is on, and it may hold a candidate of the experiment. Neither is proposed again: both are there, and every edit is
on in half of the proposed candidates and those together.
"""

from __future__ import annotations

from typing import Any, Mapping

from ..contracts import warnings
from ..contracts.experiment import Experiment
from ..contracts.values import same_json
from .common import BuiltIn, Edit, New, Proposal, count_option
from .edits import edits_of, flow_of

warnings.register("edit_not_screened", "{edit} is left out of the screen: {why}",
                  "Try it in another screen, or by itself with `generate edits`.")
warnings.register("screen_leans", "{pairs} pairs of candidates are too few for {edits} edits, so what the runs say of "
                  "an edit leans on the other edits", "Allow {needed} candidates with --count.")
warnings.register("screen_too_small", "{count} candidates are too few for a screen of {edits} edits",
                  "Allow {needed} candidates with --count, or use `generate edits`.")


class Screen(BuiltIn):
    """The smallest design in which no edit leans on another, if `count` allows it, and else the largest that it
    allows. `seed` picks one of the designs of a size; with none stated it is the experiment's."""

    def proposal(self, experiment: Experiment, report: Mapping[str, Any], options: Mapping[str, Any]) -> Proposal:
        """The candidates, with the warnings. Raises ValueError for options that cannot be read."""
        found, said = edits_of(experiment, options)
        count, seed = count_option(options), seed_option(experiment, options)
        if experiment.base is None:
            return Proposal([], [warnings.make("generate_no_base", how="screen", experiment=experiment.id)])
        edits, left = _switches(found, experiment, options)
        said += left
        if not edits:
            return Proposal([], said)
        pairs = _pairs(len(edits))
        new = _design(experiment, report, edits, pairs, seed)
        if len(new.out) > count:
            needed, pairs = len(new.out), count // 4 * 2  # an even number of pairs, of two candidates each
            about = {"count": count, "edits": len(edits), "needed": needed}
            if pairs == 0:
                return Proposal([], [*said, warnings.make("screen_too_small", **about)])
            new = _design(experiment, report, edits, pairs, seed)
            said.append(warnings.make("screen_leans", pairs=pairs, **about))
        return Proposal(new.out, said)


def seed_option(experiment: Experiment, options: Mapping[str, Any]) -> int:
    """The seed of the design. Raises ValueError."""
    seed = options.get("seed")
    if seed is None:
        return abs(experiment.seed)
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed: a whole number not below 0")
    return seed


def most_edits() -> int:
    """The most edits of a design in which no edit leans on another."""
    from ..screen import design

    return design.SIZES[-1] - 1


def _pairs(edits: int) -> int:
    """The pairs of the smallest design in which no edit leans on another."""
    from ..screen import design

    return next(size for size in design.SIZES if size >= edits + 1)


def _design(experiment: Experiment, report: Mapping[str, Any], edits: list[Edit], pairs: int, seed: int) -> New:
    """The candidates of a design that are new."""
    from ..screen import design

    new = New(experiment, report, 2 * pairs)
    for row in design.fold_over(len(edits), pairs, seed):
        for on in design.arms(row, edits):
            new.add({e.part: e.value for e in on}, "+".join(e.label for e in on))
    return new


def _switches(found: list[Edit], experiment: Experiment, options: Mapping[str, Any]) \
        -> tuple[list[Edit], list[dict[str, Any]]]:
    """The edits that can be on and off in any mix, and a warning for each other one. A part has one value beside the
    base's, the first that is listed. Of two allowed edits of a flow that do not go together, the first stays."""
    base = experiment.candidate(experiment.base).parts
    flow = flow_of(options["flow"]) if options.get("flow") is not None else None
    out: list[Edit] = []
    said: list[dict[str, Any]] = []
    for edit in found:
        same = next((e for e in out if e.part == edit.part), None)
        held = [value for part, value in [*base.items(), *((e.part, e.value) for e in out)] if part == edit.part]
        if any(same_json(value, edit.value) for value in held):
            continue
        other = next((e for e in out if not _together(flow, e, edit)), None)
        if same is not None:
            why = f"{same.label} is in it, and changes the same part"
        elif other is not None:
            why = f"{other.label} is in it, and the two do not go together"
        elif len(out) == most_edits():
            why = f"a screen takes at most {most_edits()} edits"
        else:
            out.append(edit)
            continue
        said.append(warnings.make("edit_not_screened", edit=edit.label, why=why))
    return out, said


def _together(flow: Any, one: Edit, two: Edit) -> bool:
    """Whether two edits can be on at once: the workflow with both is a good one, and not that of one of them alone.
    Edits that are not from a flow always can. A piece is dropped last, as in an arm of `flows.plan`."""
    from ..flows import edits as carried

    if one.step is None or two.step is None:
        return True
    first, last = sorted((one.step, two.step), key=lambda step: step.kind == "drop")
    try:
        both = carried.apply(carried.apply(flow.configuration, first, flow), last, flow)
        alone = [carried.apply(flow.configuration, step, flow) for step in (first, last)]
    except ValueError:
        return False
    good = not any(finding.level == "error" for finding in carried.validate(both))
    return good and both["id"] not in {held["id"] for held in alone}
