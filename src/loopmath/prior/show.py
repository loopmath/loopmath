"""The priors as JSON and as text. The text is made from the payload alone, so the two never say different things."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Mapping, Sequence

from ..contracts.experiment import Experiment
from ..contracts.values import is_number, range_problem
from ..output import counted
from ..priors.show import fit_prior, starting_prior
from . import state
from .source import EARLIER, Priors, select, source_of

SHOW_SCHEMA = "loopmath.prior_show/1"


def shown(priors: Priors, found: Experiment | None, known: Sequence[str] = (),
          meta: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The statements of an experiment that hold and those that are not used, each with the one that is used instead,
    the shared priors that are active, and the prior data that ships: what a belief starts from now, or with the `meta`
    of a kept fit, what that one started from."""
    held, left = ([], []) if found is None else (select(found)[0], priors.not_used(found))
    return {"schema": SHOW_SCHEMA, "experiment": None if found is None else found.id, "experiments": list(known),
            "statements": [statement(x) for x in held],
            "not_used": [{**statement(x), "instead": instead["id"], "why": why} for x, instead, why in left],
            "shared": [asdict(held) for held in priors.shared(found)],
            "shipped": starting_prior() if meta is None else fit_prior(dict(meta))}


def is_meta(value: Any) -> bool:
    """Whether a value is what a fit writes of itself, as far as `fit_prior` reads it."""
    if not isinstance(value, dict) or not isinstance(value.get("runs_by_source"), dict):
        return False
    options = value.get("options")
    without = options.get("without") if isinstance(options, dict) else None
    return (options is None or isinstance(options, dict)) and all(map(is_number, value["runs_by_source"].values())) and (
        without is None or isinstance(without, list) and all(isinstance(x, str) for x in without))


def statement(line: Mapping[str, Any]) -> dict[str, Any]:
    """A line that states a prior, as every command shows it. `runs` is how many runs it weighs at most."""
    said = line["statement"]
    return {"line": line["id"], "at": line["at"],
            **{m: said.get(m) for m in ("about", "candidate", "part", "versus", "value", "sd")},
            "runs": state.worth(said), "source": source_of(said)}


def text(held: Mapping[str, Any]) -> str:
    """The payload as text."""
    out = []
    if held["experiment"] is not None:
        out.append(f"experiment {held['experiment']}: {counted(len(held['statements']), 'statement')}")
        for one in held["statements"]:
            out += [f"  {one['line']}  {sentence(one)}", f"    {_from(one['source'])}"]
        for one in held["not_used"]:
            out += [f"  not used: {one['line']}  {sentence(one)}", f"    {_from(one['source'])}; {one['why']}"]
    elif held["experiments"]:
        out.append(f"To see the statements of an experiment, name it with --experiment: {', '.join(held['experiments'])}")
    else:
        out.append("The log has no experiment, so nothing is stated.")
    out.append(f"shared: {counted(len(held['shared']), 'active file')}")
    for one in held["shared"]:
        where = "" if one["experiment"] is None else f", for {one['experiment']} alone"
        what = f"not used: {one['problem']}" if one["problem"] else f"{one['source']}, {counted(one['runs'], 'run')}"
        out.append(f"  {one['line']}  {what}{where}")
    return "\n".join([*out, "shipped:", f"  {held['shipped']['line']}"])


def sentence(one: Mapping[str, Any]) -> str:
    """A statement in a sentence, and what it weighs: a quality as the customer wrote it when the source says how, else
    on 0 to 1 where higher is better; a cost in dollars of one run."""
    who = one["candidate"] if one["candidate"] is not None else f"part {one['part']}"
    what = f"{one['about']} of {who}" + (f", minus that of {one['versus']}" if one["versus"] is not None else "")
    if one["about"] == "cost":
        return f"{what}: {'-' if one['value'] < 0 else ''}${abs(one['value']):.4g}, give or take ${one['sd']:.3g}"
    said = one["source"].get("given")
    if not isinstance(said, Mapping) or range_problem(said.get("range")) or not (
            is_number(said.get("value")) and is_number(said.get("sd"))):  # a line may come from anywhere
        said = {"value": one["value"], "sd": one["sd"], "range": [0, 1]}
    value, sd, (lo, hi) = said["value"], said["sd"], said["range"]
    runs = f"{one['runs']:.3g}"
    return (f"{what}: {value:.4g}, give or take {sd:.3g}, on {lo:.12g} to {hi:.12g}; weighs {runs} "
            f"{'run' if runs == '1' else 'runs'} at most" + ("" if one["versus"] is None else " of each"))


def _from(source: Mapping[str, Any]) -> str:
    """Where a statement comes from."""
    if source.get("kind") == EARLIER and is_number(source.get("scores")) and is_number(source.get("mean")):
        return f"from {counted(source['scores'], 'earlier score')} in {source.get('file')}, mean {source['mean']:.4g}"
    by = f"stated by {source['by']}" if source.get("by") else "stated"
    return by + (f": {source['why']}" if source.get("why") else "")
