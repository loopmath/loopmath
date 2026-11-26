"""Scaffold contracts for 0.1.0 (design/0.1/02-commands.md, 03-interfaces.md).

These tests pin what every lane builds against: the command registry (since 0.5, `loopmath.cmd`), the
shared types' JSON round trip, configuration ids, and the view fixtures.
Lanes replace stubs; they should not need to change these tests.
"""

from __future__ import annotations

import argparse
import importlib
import json
import pathlib
import pkgutil

import pytest

from loopmath.cmd import entry
from loopmath.taskmodel import group_chain, normalize_features
from loopmath.types import (
    AcceptanceRule, Configuration, Interval, Prediction, ScoreTarget, Setting, Signal, Task,
)
from loopmath.workflows.ids import config_id

FIX = pathlib.Path(__file__).parent / "fixtures" / "v0_1"


def _commands(p: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    for action in p._actions:
        if isinstance(action, argparse._SubParsersAction):
            return dict(action.choices)
    return {}


def test_the_registry_is_the_eleven_groups_and_each_command_module_adds_its_commands():
    assert list(entry.GROUPS) == ["experiment", "record", "score", "next", "describe", "prior", "generate", "route",
                                  "guide", "ui", "self"]
    assert list(_commands(entry.parser())) == list(entry.GROUPS)
    for group in entry.GROUPS:
        package = importlib.import_module(f"loopmath.cmd.{group}")
        found = [m.name for m in pkgutil.iter_modules(package.__path__)]
        assert found, group
        for name in found:
            module = importlib.import_module(f"loopmath.cmd.{group}.{name}")
            assert callable(module.add), f"{group}.{name}"


@pytest.mark.parametrize("argv", [
    ["experiment", "define", "--file", "input.json", "--json"],
    ["experiment", "list"],
    ["record", "add", "rows.jsonl"],
    ["record", "check"],
    ["score", "add", "scores.jsonl"],
    ["next", "--experiment", "e1", "--check"],
    ["next", "act", "--did", "keep", "--by", "me"],
    ["describe", "--experiment", "e1", "--json"],
    ["prior", "show"],
    ["guide", "check"],
    ["self", "status", "--json"],
    ["self", "refit", "--full"],
])
def test_registered_commands_parse(argv):
    args = entry.parser().parse_args(argv)
    assert args.group == argv[0]


def test_features_and_chain():
    assert normalize_features({"Size": "250", "touches": "3", "color": "Blue", "has_tests": "maybe"}) == {
        "size": "m", "touches": "few", "extra:color": "blue", "has_tests": "unknown"}
    t = Task(id="t1", type="feature", repo="o/r", subtype="cli", org="acme")
    assert group_chain(t) == [("org", "acme"), ("type", "feature"), ("repo", "o/r"), ("subtype", "cli"), ("task", "t1")]


def test_types_round_trip_and_extra():
    rule = AcceptanceRule(name="perf>=2400", definition="d", requires=(), score=ScoreTarget("heldout_perf", 2400, "higher"))
    assert AcceptanceRule.from_dict(json.loads(json.dumps(rule.to_dict()))) == rule
    sig = Signal.from_dict({"id": "sig_1", "run": "run_1", "kind": "score", "name": "quality", "value": None,
                            "scale": "fraction", "future_field": 7})
    assert sig.value is None and sig.extra == {"future_field": 7}
    assert sig.to_dict()["future_field"] == 7
    assert Interval.from_dict({"mean": 1, "lo": 0, "hi": 2}).level == 0.8


def test_fixture_views_load_and_round_trip():
    for name, schema in [("view-runs.json", "loopmath.view.runs/1"), ("view-plans-binary.json", "loopmath.view.plans/1"),
                         ("view-plans-score.json", "loopmath.view.plans/1"), ("view-posterior.json", "loopmath.view.posterior/1"),
                         ("recommend-binary.json", "loopmath.recommend/1"), ("recommend-score.json", "loopmath.recommend/1")]:
        obj = json.loads((FIX / name).read_text())
        assert next(iter(obj)) == "schema" and obj["schema"] == schema, name
    plans = json.loads((FIX / "view-plans-score.json").read_text())
    usual = Prediction.from_dict(plans["usual"]["prediction"])
    assert usual.success_from == "score_head" and usual.scores["heldout_perf"].p_reach is not None
    for c in plans["candidates"]:
        cfg = Configuration.from_dict(c["config"])
        assert config_id(cfg.workflow, cfg.settings) == cfg.id


def test_config_id_is_stable_and_ignores_titles():
    from loopmath.types import Piece, Workflow

    wf = Workflow(id="solo", version=1, title="One agent", pieces=(Piece("implement", "implementer"),),
                  artifacts=("patch",), edges=(("implement", "patch"),))
    wf2 = Workflow(id="solo", version=1, title="Renamed", pieces=wf.pieces, artifacts=wf.artifacts, edges=wf.edges)
    s = {"implement": Setting("claude-code", "claude-opus-5-5", "high")}
    assert config_id(wf, s) == config_id(wf2, s)
    assert config_id(wf, s).startswith("cfg_") and len(config_id(wf, s)) == 16
    assert config_id(wf, {"implement": Setting("claude-code", "claude-opus-5-5", "xhigh")}) != config_id(wf, s)
