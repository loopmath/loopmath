"""Every `dev.loopmath.*` key that loopmath writes or reads in an OCP document, and one check (`spec/loopmath-ext.md`).

OCP ignores an `ext` key it does not know, so a misspelled key passes in silence. `check_ext` names it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Iterator, Mapping

from . import warnings
from .values import MAX_AMOUNT, near

PREFIX = "dev.loopmath."
BARE = "dev.loopmath"  # an earlier state key, still read
ADAPTER = "dev.loopmath.adapter."  # one key per importer, named by the importer

_NAME: dict[str, Any] = {"type": "string", "minLength": 1}
_MAYBE_NAME: dict[str, Any] = {"type": ["string", "null"]}
_AMOUNT: dict[str, Any] = {"type": ["number", "null"], "minimum": 0, "maximum": MAX_AMOUNT}
_SHA: dict[str, Any] = {"type": ["string", "null"], "pattern": "^[0-9a-f]{64}$"}
_RANGE: dict[str, Any] = {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}


def _object(required: tuple[str, ...], properties: Mapping[str, Any], closed: bool = True) -> dict[str, Any]:
    return {"type": "object", "required": list(required), "properties": dict(properties),
            **({"additionalProperties": False} if closed else {})}


_GOAL = _object(("kind", "score"), {
    "kind": {"enum": ["best_under_cost", "cheapest_within_margin", "cost_per_accepted"]}, "score": _NAME,
    "cost_cap_usd": _AMOUNT, "margin": _AMOUNT, "accept_at": {"type": ["number", "null"], "minimum": 0, "maximum": 1},
    "base": _MAYBE_NAME})
_EXPERIMENT = _object(("goal", "candidates", "scoring", "budget", "input"), {
    "goal": _GOAL,
    "candidates": {"type": "array", "minItems": 1, "items": _object(("name",), {
        "name": _NAME, "base": {"type": "boolean"}, "parts": {"type": "object"}, "cost_hint_usd": _AMOUNT})},
    "scoring": {"type": "array", "minItems": 1, "items": _object(("name", "scale"), {
        "name": _NAME, "scale": {"enum": ["fraction", "linear"]}, "range": {"anyOf": [_RANGE, {"type": "null"}]},
        "better": {"enum": ["higher", "lower"]}})},
    "usd_per_point": _AMOUNT, "usd_per_minute": _AMOUNT,
    "budget": _object(("runs",), {"usd": _AMOUNT, "runs": {"type": "integer", "minimum": 1}}),
    "sure": {"type": ["number", "null"], "exclusiveMinimum": 0.5, "exclusiveMaximum": 1},
    "min_runs": {"type": "integer", "minimum": 1}, "held_back_use": {"enum": ["last", "none"]},
    "criteria": {"type": "array", "items": _object(("name", "weight"), {
        "name": _NAME, "weight": {"type": "number", "minimum": 0}})},
    "task_weights": {"type": "object", "additionalProperties": {"type": "number", "exclusiveMinimum": 0}},
    "seed": {"type": "integer"}, "input": {"type": "object"}})


@dataclass(frozen=True)
class Key:
    """One key: the objects whose `ext` holds it, what it holds, who writes it, who reads it, and its JSON Schema."""

    on: tuple[str, ...]
    holds: str
    writer: str
    reader: str
    schema: dict[str, Any] = field(default_factory=dict)
    new: bool = False


_ANY_OBJECT = {"type": "object"}

KEYS: dict[str, Key] = {
    "dev.loopmath.experiment": Key(
        ("flow",), "the experiment: its goal in our form, its candidates at the start, its scoring and its settings",
        "contracts.experiment.from_input", "contracts.experiment.read", _EXPERIMENT, True),
    "dev.loopmath.log": Key(
        ("run",), "the run's line: its id, the ids of every line folded in, its key, time and status, the run it "
        "replaces, and a harness given as text", "contracts.project", "contracts.state",
        _object(("run", "lines"), {"run": _NAME, "lines": {"type": "array", "items": _NAME}, "at": _MAYBE_NAME,
                                   "status": {"enum": ["done", "failed"]}, "experiment": _NAME, "arm": _NAME,
                                   "task": _NAME, "pair": _MAYBE_NAME, "replaces": _NAME, "harness": _NAME}), True),
    "dev.loopmath.chosen": Key(
        ("run",), "how the run was chosen: `by`, the chance `p` of a draw, the quality `predicted`",
        "contracts.project", "the engine's misfit check",
        _object(("by",), {"by": {"enum": ["plan", "draw", "person"]},
                          "p": {"type": ["number", "null"], "exclusiveMinimum": 0, "maximum": 1},
                          "predicted": {"type": ["number", "null"]}}, closed=False), True),
    "dev.loopmath.asked": Key(
        ("run",), "how the run counts in its experiment", "contracts.fold", "people and pages; no rule reads it",
        _object(("used", "counts"), {"used": {"type": "boolean"}, "counts": {"type": "array", "items": _NAME}}), True),
    "dev.loopmath.cost": Key(
        ("run",), "the run's dollars, exactly: `paid`, or `worked_out` from tokens with the digest of the price table",
        "contracts.project", "contracts.cost.run_usd",
        _object(("usd", "source", "prices"), {"usd": _AMOUNT, "source": {"enum": ["paid", "worked_out", None]},
                                              "prices": _SHA}), True),
    "dev.loopmath.reading": Key(
        ("signal",), "the members of a reading that a signal has no place for", "contracts.readings.to_signal",
        "contracts.readings.from_signal",
        _object(("run",), {"run": _NAME, "id": _NAME, "at": {"type": "null"}, "better": {"type": "null"},
                           "by": {"enum": ["model", "person", "program", None]}, "criterion": _MAYBE_NAME,
                           "sd": _AMOUNT, "call": _MAYBE_NAME, "rubric": _MAYBE_NAME, "replaces": _MAYBE_NAME,
                           "study": _MAYBE_NAME, "raw": {"type": ["object", "null"]},
                           "cost": {"type": ["object", "null"], "properties": {"usd": _AMOUNT, "minutes": _AMOUNT}}},
                closed=False), True),
    # The keys in use before, which stay as they are.
    "dev.loopmath.pair": Key(("run",), "pair, arm and experiment of the run", "harness_runs.ocp, compare, screen",
                             "compare, gate, screen", _ANY_OBJECT),
    "dev.loopmath.harness": Key(("run",), "the harness record (spec/harness.md)", "harness_runs.ocp, store", "belief",
                                _ANY_OBJECT),
    "dev.loopmath.judge": Key(("signal",), "the range of a linear score",
                              "contracts.readings.to_signal, harness_runs.ocp, flows", "flows.judges, ocp.conformance",
                              _ANY_OBJECT),
    "dev.loopmath.flow": Key(("flow",), "the arm a row of an old flow named", "harness_runs.ocp, flows", "flows"),
    "dev.loopmath.simulate": Key(("run",), "the mark of a simulated run", "flows.simulate, harness_runs.ocp",
                                 "ocp.conformance", _ANY_OBJECT),
    "dev.loopmath.store": Key(("run",), "state and revision in the old store", "store", "store"),
    "dev.loopmath.match": Key(("attempt",), "where an attempt's session came from", "store", "logmatch"),
    "dev.loopmath.import": Key(("run",), "what an import kept and who stored it", "store", "store"),
    "dev.loopmath.rule_change": Key(("run",), "the acceptance rule before it moved", "store", "store"),
    "dev.loopmath.rule": Key(("acceptance_rule",), "how a rule is read", "belief", "belief"),
    "dev.loopmath.check": Key(("run",), "check, arm and pair", "compare", "compare"),
    "dev.loopmath.screen": Key(("run",), "screen, arm and pair", "screen", "screen"),
    "dev.loopmath.frontier": Key(("run", "row"), "frontier, trial, setting and task", "frontier", "frontier"),
    "dev.loopmath.gate": Key(("run",), "arm and pair of an old gate", "none found", "compare, gate"),
    "dev.loopmath.onboard": Key(("document", "run"), "how an onboarded run was grouped", "onboard", "onboard"),
    "dev.loopmath.logmatch": Key(("cost",), "how sure a match of logs to an attempt is", "logmatch, onboard",
                                 "ocp.conformance, store"),
    "dev.loopmath.model_tokens": Key(("cost",), "tokens by model", "logmatch, onboard", "belief, store"),
    "dev.loopmath.share": Key(("run",), "what a shared run's sender said", "share", "share"),
    "dev.loopmath.gate_rules": Key(("control",), "the rules of a workflow's gates", "ocp.emit, flows, priors",
                                   "workflows, ocp"),
    "dev.loopmath.hypothesis_edits": Key(("flow",), "the edits a hypothesis names", "flows", "flows"),
    "dev.loopmath.prefill": Key(("flow",), "where prefilled values came from", "flows", "flows"),
    "dev.loopmath.plan_conditioning": Key(("run", "slate", "receipt"), "how backlog picks were conditioned",
                                          "recommend", "recommend"),
    "dev.loopmath.migration": Key(("run",), "the version a document was migrated from", "ocp.migrate", "ocp"),
    "dev.loopmath.inferred": Key(("edge", "attempt", "run"), "how sure an inferred value is", "ocp.migrate", "ocp"),
    "dev.loopmath.prior": Key(("run",), "details of a run of the shipped prior", "priors", "priors"),
    "dev.loopmath.subagent": Key(("attempt",), "a sub agent's attempt", "priors", "priors"),
    "dev.loopmath.multi_effort": Key(("attempt",), "an attempt with several efforts", "priors", "priors"),
    "dev.loopmath.infra_error": Key(("run", "attempt"), "a crash that was not the agent's", "priors", "priors"),
    "dev.loopmath.shared_across_runs": Key(("attempt",), "a plan several runs share", "priors", "priors"),
    "dev.loopmath.tokens_unknown": Key(("cost", "attempt"), "why tokens are missing", "priors", "priors"),
    "dev.loopmath.eval": Key(("run", "document"), "judge study ids", "eval.adapters.ocp", "eval"),
    "dev.loopmath.eval.ocp": Key(("run", "document"), "what an import kept of a document", "eval.adapters.ocp", "eval"),
    "dev.loopmath.graph": Key(("run", "node", "attempt", "edge", "document"), "session graph data", "graph", "graph"),
    "dev.loopmath.artifact": Key(("artifact",), "session graph data of an artifact", "graph", "graph"),
    "dev.loopmath.rq1": Key(("run", "task"), "an older experiment's horizon", "none found", "belief, priors"),
    BARE: Key(("run",), "an earlier state key", "none found", "store"),
}
NEW = tuple(k for k, v in KEYS.items() if v.new)


def check_ext(document: Any) -> list[dict[str, Any]]:
    """The warnings for a document's `dev.loopmath.*` keys: a key that is not known, with the nearest known one, and
    a key of ours whose place or value is not what `KEYS` says."""
    out: list[dict[str, Any]] = []
    for path, holder, ext in _exts(document, "", "document"):
        for key, value in ext.items():
            if not (key == BARE or key.startswith(PREFIX)) or key.startswith(ADAPTER):
                continue
            known = KEYS.get(key)
            where = f"{path}.ext" if path else "ext"
            if known is None:
                out.append(warnings.make("unknown_ext_key", where=where, key=key, near=near(key, KEYS)))
                continue
            if known.new and holder not in known.on:
                out.append(warnings.make("bad_ext_value", where=where, key=key,
                                         why=f"it sits on a {' or a '.join(known.on)}, not here"))
            out += [warnings.make("bad_ext_value", where=where, key=key, why=why) for why in problems(key, value)]
    return warnings.unique(out)


def problems(key: str, value: Any) -> list[str]:
    """Why a value is not what a key holds."""
    validator = _validator(key)
    if validator is None:
        return []
    errors = sorted(validator.iter_errors(value), key=lambda e: [str(p) for p in e.absolute_path])
    return [f"{'.'.join(str(p) for p in e.absolute_path) or 'the value'}: {e.message}"[:300] for e in errors]


@lru_cache(maxsize=None)
def _validator(key: str) -> Any:
    schema = KEYS[key].schema
    if not schema:
        return None
    from jsonschema import Draft202012Validator

    return Draft202012Validator(schema)


_SINGULAR = {"signals": "signal", "attempts": "attempt", "nodes": "node", "edges": "edge", "artifacts": "artifact",
             "judges": "judge", "events": "event", "pieces": "piece"}


def _exts(value: Any, path: str, holder: str) -> Iterator[tuple[str, str, Mapping[str, Any]]]:
    """Every `ext` object of a document, with the path and the kind of object that holds it. What an `ext` holds is
    not walked."""
    if isinstance(value, Mapping):
        held = value.get("ext")
        if isinstance(held, Mapping):
            yield path, holder, held
        for member, inner in value.items():
            if member != "ext":
                yield from _exts(inner, f"{path}.{member}" if path else str(member), str(member))
    elif isinstance(value, list):
        for i, inner in enumerate(value):
            yield from _exts(inner, f"{path}.{i}", _SINGULAR.get(holder, holder))
