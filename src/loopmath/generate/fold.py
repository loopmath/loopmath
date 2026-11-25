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
from ..contracts.experiment import Candidate, Experiment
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
        flow = flow_of(options["flow"]) if options.get("flow") is not None else None
        edits, left = _switches(found, experiment, flow)
        said += left
        while edits:
            made, arms, notes = _sized(experiment, report, edits, count, seed)
            broken = _broken(flow, arms)
            if broken is None:
                return Proposal(made, said + notes)
            out, why = broken  # and the design is made again without it, so that every candidate keeps its mirror
            edits = [edit for edit in edits if edit is not out]
            said.append(warnings.make("edit_not_screened", edit=out.label, why=why))
        return Proposal([], said)


def seed_option(experiment: Experiment, options: Mapping[str, Any]) -> int:
    """The seed of the design. Raises ValueError."""
    seed = options.get("seed")
    if seed is None:
        return abs(experiment.seed)
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed: a whole number not below 0")
    return seed


def _carried() -> Any:
    """Today's fold over design."""
    from ..screen import design

    return design


def _pairs(edits: int) -> int:
    """The pairs of the smallest design in which no edit leans on another."""
    return next(size for size in _carried().SIZES if size >= edits + 1)


def _sized(experiment: Experiment, report: Mapping[str, Any], edits: list[Edit], count: int, seed: int) \
        -> tuple[list[Candidate], list[list[Edit]], list[dict[str, Any]]]:
    """The candidates of the design that the count allows, the edits that are on in each arm of it, and what there is to
    say of its size."""
    new, arms = _design(experiment, report, edits, _pairs(len(edits)), seed)
    if len(new.out) <= count:
        return new.out, arms, []
    pairs = count // 4 * 2  # an even number of pairs, of two candidates each
    about = {"count": count, "edits": len(edits), "needed": len(new.out)}
    if pairs == 0:
        return [], [], [warnings.make("screen_too_small", **about)]
    new, arms = _design(experiment, report, edits, pairs, seed)
    return new.out, arms, [warnings.make("screen_leans", pairs=pairs, **about)]


def _design(experiment: Experiment, report: Mapping[str, Any], edits: list[Edit], pairs: int, seed: int) \
        -> tuple[New, list[list[Edit]]]:
    """The candidates of a design that are new, and the edits that are on in each of its arms."""
    arms = [list(on) for row in _carried().fold_over(len(edits), pairs, seed) for on in _carried().arms(row, edits)]
    new = New(experiment, report, 2 * pairs)
    for on in arms:
        new.add({e.part: e.value for e in on}, "+".join(e.label for e in on))
    return new, arms


def _switches(found: list[Edit], experiment: Experiment, flow: Any) -> tuple[list[Edit], list[dict[str, Any]]]:
    """The edits that go together two by two, and a warning for each other one. A part has one value beside the base's,
    the first that is listed. Of two allowed edits of a flow that do not go together, the first stays."""
    base = experiment.candidate(experiment.base).parts
    most = _carried().SIZES[-1] - 1  # in the largest design in which no edit leans on another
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
        elif len(out) == most:
            why = f"a screen takes at most {most} edits"
        else:
            out.append(edit)
            continue
        said.append(warnings.make("edit_not_screened", edit=edit.label, why=why))
    return out, said


def _together(flow: Any, one: Edit, two: Edit) -> bool:
    """Whether two edits can be on at once: the workflow with both is a good one, and not that of one of them alone.
    Edits that are not from a flow always can. An edit at a piece never goes with dropping the piece: in `flows.plan` it
    counts for nothing there, and what a width puts behind its piece would stay."""
    if one.arm is None or two.arm is None:
        return True
    first, second = one.arm.edits[0], two.arm.edits[0]
    if first.piece == second.piece and "drop" in (first.kind, second.kind):
        return False
    try:
        both = _workflow(flow, [one, two])
    except ValueError:
        return False
    return both["id"] not in (one.arm.configuration["id"], two.arm.configuration["id"])


def _broken(flow: Any, arms: list[list[Edit]]) -> tuple[Edit, str] | None:
    """The edit to leave out for an arm whose workflow cannot be run, and why. Edits that go together two by two may not
    all go together. Of the fewest that do not, it is the last."""
    for on in arms if flow is not None else ():
        if _wrong(flow, on) is None:
            continue
        fewest = on
        for edit in reversed(on):
            rest = [e for e in fewest if e is not edit]
            fewest = rest if _wrong(flow, rest) is not None else fewest
        *others, last = fewest
        return last, f"with {', '.join(e.label for e in others)} it gives no good workflow ({_wrong(flow, fewest)})"
    return None


def _wrong(flow: Any, on: list[Edit]) -> str | None:
    """What is wrong with the workflow with these edits on, or None."""
    try:
        _workflow(flow, on)
    except ValueError as exc:
        return str(exc)
    return None


def _workflow(flow: Any, on: list[Edit]) -> dict[str, Any]:
    """The configuration with the allowed edits among these on, applied in the order of the flow's list with a dropped
    piece last, as in an arm of `flows.plan`. Raises ValueError for one that cannot be made or is not valid."""
    from ..flows import edits as carried

    made = flow.configuration
    steps = [(edit.arm.edits[0], edit.at) for edit in on if edit.arm is not None]
    for step, _ in sorted(steps, key=lambda pair: (pair[0].kind == "drop", pair[1])):
        made = carried.apply(made, step, flow)
    errors = [f"{f.code} at {f.path}" for f in carried.validate(made) if f.level == "error"]
    if errors:
        raise ValueError("; ".join(errors))
    return made
