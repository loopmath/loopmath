"""A scenario, read from its data."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any, Mapping

from ..contracts import builders
from ..contracts.values import near

EXPECT = ("action", "verdict", "verdict_not", "candidate", "decided", "moved")
STEPS = {"define": (), "loop": ("most", "late"), "late": (), "score": ("candidate", "judge", "value"),
         "act": ("did", "candidate", "answer"), "describe": ()}
FAULTS = {"twice": "every file is sent a second time",
          "reversed": "the lines of every file come in reverse order, scores before their runs",
          "broken": "every file has a line in it that is not JSON",
          "unasked": "with every answer the customer makes one run nobody asked for, of the base candidate",
          "stray": "with every answer the customer makes one run of a candidate the experiment does not list"}


class BadScenario(ValueError):
    """The data of a scenario cannot be used."""


@dataclass(frozen=True)
class Scenario:
    """What is planted, what the customer does, what goes wrong, and what must hold.

    A step is `{"do": ...}` with its options, and may have `expect`: what must hold of the answer of `next` after it, by
    its members `action`, `verdict`, `verdict_not`, `candidate`, `decided` (a decision stands) and `moved` (it says
    something else than before the step). `holds` is the same for the last answer, with `runs_at_least`."""

    id: str
    says: str
    truth: builders.Truth
    plan: builders.Plan
    steps: tuple[Mapping[str, Any], ...]
    holds: Mapping[str, Any]
    faults: tuple[str, ...] = ()
    seed: int = 0

    @classmethod
    def read(cls, data: Mapping[str, Any]) -> "Scenario":
        """A scenario from its data. Raises BadScenario for a word that is not known."""
        _known(data, {"id", "says", "seed", "truth", "experiment", "steps", "faults", "holds"}, "a scenario")
        truth = dict(data["truth"])
        truth["arms"] = {n: _made(builders.Arm, a, f"arm {n}") for n, a in truth["arms"].items()}
        if "judges" in truth:
            truth["judges"] = {n: _made(builders.Reader, r, f"judge {n}") for n, r in truth["judges"].items()}
        plan = dict(data.get("experiment") or {})
        for member in ("range", "held_back"):
            if isinstance(plan.get(member), list):
                plan[member] = tuple(plan[member])
        for step in data["steps"]:
            if step.get("do") not in STEPS:
                raise BadScenario(f"{step.get('do')!r} is not a step{near(str(step.get('do')), STEPS)}")
            _known(step, {"do", "expect", *STEPS[step["do"]]}, f"step {step['do']}")
            _known(step.get("expect") or {}, EXPECT, "expect")
        faults = tuple(data.get("faults") or ())
        _known(dict.fromkeys(faults), set(FAULTS), "faults")
        holds = dict(data["holds"])
        _known(holds, {*EXPECT, "runs_at_least"}, "holds")
        return cls(data["id"], data["says"], _made(builders.Truth, truth, "truth"),
                   _made(builders.Plan, plan, "experiment"), tuple(data["steps"]), holds, faults, data.get("seed", 0))

    def with_(self, **more: Any) -> "Scenario":
        """The same scenario with some members changed."""
        return replace(self, **more)


def _known(held: Mapping[str, Any], known: Any, where: str) -> None:
    for name in held:
        if name not in known:
            raise BadScenario(f"{where}: {name!r} is not known{near(str(name), known)}")


def _made(kind: Any, data: Mapping[str, Any], where: str) -> Any:
    _known(data, {f.name for f in fields(kind)}, where)
    return kind(**data)


def words(answer: Mapping[str, Any]) -> dict[str, Any]:
    """What `expect` and `holds` are compared with, from an answer."""
    stop = answer["stop"] or {}
    return {"action": answer["action"], "verdict": stop.get("verdict"), "candidate": stop.get("candidate"),
            "decided": bool(answer["numbers"].get("decision"))}


def says(answer: Mapping[str, Any]) -> dict[str, Any]:
    """What an answer says, without its id and the snapshot it was made on."""
    return {k: v for k, v in answer.items() if k not in ("id", "as_of")}


def differs(wanted: Mapping[str, Any], found: Mapping[str, Any]) -> list[str]:
    """What does not hold."""
    out = [f"{m}: wanted {wanted[m]!r}, found {found.get(m)!r}" for m in EXPECT
           if m in wanted and m != "verdict_not" and wanted[m] != found.get(m)]
    if "verdict_not" in wanted and wanted["verdict_not"] == found.get("verdict"):
        out.append(f"verdict: it is {found.get('verdict')!r}")
    return out
