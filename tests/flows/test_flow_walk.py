"""The questions of `loopmath flow init` and the flow document the answers make (`flows.walk`).

The shipped answers give the example flow, byte for byte through the one writer, whatever the order of the
answer objects' keys. Missing and unknown keys are refused by path at any depth; piece ids, option names and
`ext` members stay open. The walk on a terminal asks the eight questions and gives the same answers."""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import tomllib
from pathlib import Path

import pytest

from loopmath.flows.plan import margin_problem
from loopmath.flows.tomlview import flow_from_tables, flow_from_toml

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "examples" / "flows" / "lit-brief"
EXAMPLE = FOLDER / "flow.ocp.json"
ANSWERS = json.loads((FOLDER / "answers.json").read_text(encoding="utf-8"))
OPEN = ("pieces", "options", "ext")  # open maps: their keys are names, so their order is the answers'


def _answers() -> dict:
    return copy.deepcopy(ANSWERS)


def _reversed(value, parent=None):
    """Every object's keys in reverse order, except the open maps'."""
    if isinstance(value, dict):
        items = list(value.items()) if parent in OPEN else list(value.items())[::-1]
        return {k: _reversed(v, k) for k, v in items}
    if isinstance(value, list):
        return [_reversed(v, parent) for v in value]
    return value


# ------------------------------------------------------------------ the schema and the example


@pytest.mark.parametrize("text", [
    (FOLDER / "flow.toml").read_text(encoding="utf-8"),
    'id = "w"\n[[pieces]]\nid = "a"\nrole = "worker"\n[settings.a]\nharness = "api"\nmodel = "m"\n'
    '[flow]\n[flow.inputs]\nref = "in.jsonl"\n[flow.accept]\nname = "x"\ndefinition = "x"\n'
    '[flow.objective]\nkind = "cheapest_within_margin"\n',
])
def test_flow_from_tables_is_flow_from_toml_and_keeps_its_input(text):
    tables = tomllib.loads(text)
    before = copy.deepcopy(tables)
    assert flow_from_tables(tables) == flow_from_toml(text)
    assert tables == before


def test_flow_from_tables_refuses_what_flow_from_toml_refuses():
    with pytest.raises(ValueError, match="no JSON form"):
        flow_from_tables({"flow": {"x": float("nan")}})
    with pytest.raises(ValueError, match="as a dict"):
        flow_from_tables(["not", "tables"])


# ------------------------------------------------------------------ the flow's own rules, at each answer

def _edited(key: str, edit) -> dict:
    value = copy.deepcopy(ANSWERS[key])
    edit(value)
    return value


TABLES = ("judge", "acceptanceRule", "check", "flowAllow")  # the schema nodes the walk holds answers to


VALUES = ["", "x", "0.2", 0, 1, -1, 2.0, 0.5, True, False, [], {}, ["a"], [1], {"id": "m"}, "a" * 501]
_GONE = object()  # the member left out


def _variants(value, path=()):
    """`value` with each member at any depth left out, and set to each of `VALUES`."""
    at = value
    for key in path:
        at = at[key]
    for key in (list(at) if isinstance(at, dict) else range(len(at)) if isinstance(at, list) else ()):
        for x in [_GONE, *VALUES]:
            changed = copy.deepcopy(value)
            holder = changed
            for k in path:
                holder = holder[k]
            if x is _GONE:
                del holder[key]
            else:
                holder[key] = x
            yield changed
        yield from _variants(value, path + (key,))


# ------------------------------------------------------------------ the margin, at the judges of the judging answer

ASSUMED = " (at a first plan's assumed spreads)"
NEAR = 5.2e-4  # a margin the planner takes at two model judges and refuses at one
# ------------------------------------------------------------------ the margin: one rule for every reader

def _edge(k: int) -> tuple[float, float]:
    """The least margin the planner takes at `k` judges and the float below it, by a bisection of its reason that
    stops at two adjacent floats."""
    low, high = 1e-6, 1.0
    for _ in range(100):
        middle = (low + high) / 2
        if middle in (low, high):
            break
        low, high = (low, middle) if margin_problem(middle, k=k) is None else (middle, high)
    assert math.nextafter(low, math.inf) == high
    return high, low


def _with_margin(folder, margin):
    objective = dataclasses.replace(folder.flow.objective, margin=margin)
    return dataclasses.replace(folder, flow=dataclasses.replace(folder.flow, objective=objective))


def _no_screen(*args, **kwargs):
    raise AssertionError("a refused margin builds no screen and fits no judge")
