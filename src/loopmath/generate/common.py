"""What every built in generator shares: its options, which candidates are new, and their names."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Mapping

from ..contracts import warnings
from ..contracts.canon import canonical, short
from ..contracts.experiment import Candidate, Experiment
from ..contracts.values import MAX_ID, is_name, same_json

MOST = 200  # the most candidates a generator gives when no count is stated

warnings.register("generate_cut", "{how} gives {given} of the candidates, and there are more",
                  "Ask for more with --count.")
warnings.register("generate_no_base", "{how} changes parts of the base, and {experiment} has none",
                  "Mark a candidate as the base in a new experiment, or use `generate grid`.")


@dataclass(frozen=True)
class Edit:
    """One edit: a part and the value it takes. `label` is how a candidate's name says it. An allowed edit of a flow has
    the `arm` with it alone, and its place `at` in the flow's list, in the order of which edits are applied."""

    part: str
    value: Any
    label: str
    arm: Any = None
    at: int = 0


@dataclass
class Proposal:
    """What a generator gives: the candidates, and what it has to say of them."""

    candidates: list[Candidate] = field(default_factory=list)
    warnings: list[dict[str, Any]] = field(default_factory=list)


class BuiltIn:
    """A generator whose proposal is made by `proposal`."""

    def propose(self, experiment: Experiment, report: Mapping[str, Any],
                options: Mapping[str, Any]) -> list[Candidate]:
        """Candidates that could join."""
        return self.proposal(experiment, report, options).candidates

    def proposal(self, experiment: Experiment, report: Mapping[str, Any], options: Mapping[str, Any]) -> Proposal:
        """The candidates, with the warnings."""
        raise NotImplementedError


# The options.


def parts_option(experiment: Experiment, options: Mapping[str, Any]) -> dict[str, list[Any]]:
    """The values each part may take, each once. With none stated they are those the candidates have. Raises
    ValueError."""
    given = options.get("parts")
    if given is None:
        given = {} if options.get("flow") is not None else _of_candidates(experiment)
    if not isinstance(given, Mapping):
        raise ValueError("parts: an object of part names, each with a list of values")
    out: dict[str, list[Any]] = {}
    for part, values in given.items():
        if not is_name(part):
            raise ValueError(f"parts: {part!r} is not the name of a part")
        if not isinstance(values, (list, tuple)) or not values:
            raise ValueError(f"parts.{part}: a list of values, at least one")
        try:
            canonical([part, values]).encode("utf-8")
        except ValueError:
            raise ValueError(f"parts.{part!r}: values that can be written as JSON") from None
        out[part] = _once(values)
    return out


def count_option(options: Mapping[str, Any]) -> int:
    """The most candidates a generator gives. Raises ValueError."""
    count = options.get("count")
    if count is None:
        return MOST
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise ValueError("count: a whole number above 0")
    return count


def _of_candidates(experiment: Experiment) -> dict[str, list[Any]]:
    out: dict[str, list[Any]] = {}
    for held in experiment.candidates:
        for part, value in held.parts.items():
            out.setdefault(part, []).append(value)
    return out


def _once(values: Any) -> list[Any]:
    out: list[Any] = []
    for value in values:
        if not any(same_json(value, held) for held in out):
            out.append(value)
    return out


# Which candidates are new.


class New:
    """Collects candidates that could join an experiment: each with parts that no candidate has, and a name of its own.

    A part a candidate does not mention is the same as the base's (D3), so parts are held together with the base's. A
    candidate with no parts is like no other. Every candidate that is collected mentions the base's parts too. A name is
    neither that of a candidate nor that of an arm the report tells of, whose runs would become the candidate's."""

    def __init__(self, experiment: Experiment, report: Mapping[str, Any], most: int = MOST) -> None:
        self.base = experiment.candidate(experiment.base) if experiment.base is not None else None
        self.base_parts = dict(self.base.parts) if self.base is not None else {}
        self.most, self.full = most, False  # full: one more was new, and was not taken
        self.out: list[Candidate] = []
        self._known = [{**self.base_parts, **c.parts} for c in experiment.candidates if c.parts or c.base]
        self._taken = {*experiment.names, *(c.get("name") for c in report.get("candidates") or ())}

    def add(self, changes: Mapping[str, Any], label: str) -> bool:
        """Take the base with some parts changed, unless it is there already. False when it would be one too many."""
        parts = copy.deepcopy({**self.base_parts, **changes})
        if not parts or any(same_json(parts, held) for held in self._known):
            return True
        if len(self.out) >= self.most:
            self.full = True
            return False
        self._known.append(parts)
        self.out.append(Candidate(name=self._name(label, parts), parts=parts))
        return True

    def cut(self, how: str) -> list[dict[str, Any]]:
        """The warning that says that there are more, when there are."""
        return [warnings.make("generate_cut", how=how, given=len(self.out))] if self.full else []

    def _name(self, label: str, parts: Mapping[str, Any]) -> str:
        """The label on one line, cut to a name's length, and made unlike every other name."""
        text = " ".join("".join(c if c.isprintable() else " " for c in label).split()) or "candidate"
        if len(text) > MAX_ID - 8:
            text = f"{text[:MAX_ID - 24].rstrip()}-{short('', parts)}"
        name, n = text, 1
        while name in self._taken:
            n += 1
            name = f"{text}-{n}"
        self._taken.add(name)
        return name


def text_of(value: Any) -> str:
    """A value as a name says it."""
    return value if isinstance(value, str) else canonical(value)


def label_of(part: str, value: Any) -> str:
    """A part and its value as a name says them."""
    return f"{part}={text_of(value)}"
