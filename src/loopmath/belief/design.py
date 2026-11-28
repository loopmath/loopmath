"""Sparse design rows for every head, from run documents (fitting) and configurations (prediction).

Spec 04 section 2. The same term builders make the rows for fitting (`rows_for_run`, from an
OCP v0.3 run document) and for prediction (`rows_for_config`, from a task and a
configuration), so a fitted node and a predicted node always mean the same thing.

A term is `(node_id, parent_id, value)`. Rows:
- cost and tokens heads: one row per attempt (piece, round);
- gate head: one row per gate evaluation (gate, round);
- success head and score heads: one row per run.
"""

from __future__ import annotations

import json
import math
import re
import shlex
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple, Sequence

from ..output import home as default_home
from ..taskmodel import BUILTIN_FEATURES, HORIZON_KEY, FeatureSet, parse_horizon
from ..types import (
    DEFAULT_RULE, AcceptanceRule, Configuration, Control, Evidence, Gate, Piece, ScoreTarget, Setting, Task,
    Workflow,
)
from .forest import canonical_model_id, canonical_role, model_path
from .pricing import price_term

Term = tuple[str, "str | None", float]

# Node names of this design (spec 04 section 4). 2 (loopmath 0.2): shape keys, psrc nodes and role groups.
# 3 (0.2): `horizon:log2h` is relative to the fit's reference horizon. 4 (0.2.8): a `rate` head on the price
# per token replaces the tokens head. A fit of another version is not read.
DESIGN_VERSION = 4
# 5: a fit with a model opt-in set, its options in the meta block `model_options` (config key to value). 0.3.1
# refuses it, rather than predict without its nodes; this loopmath reads 4, and 5 with the options it knows.
OPT_IN_DESIGN_VERSION = 5
# 6: a fit with candidates among its nodes (`candidate_nodes`, `option_terms`), whatever its options. 0.4.6 and older
# refuse it, rather than predict without them. A fit with none has the nodes of 4 or 5, and is written as such.
CANDIDATE_DESIGN_VERSION = 6
CANDIDATE_LEVELS = ("candidate", "cpart")
# The model options this loopmath's `fit` writes, each with the values it writes there (unset or `eb` writes
# version 4, with no options). A version 5 fit with any other key or value was made by a loopmath with an option
# this one has no nodes for: it is refused, as 0.3.1 refuses version 5, rather than read without them.
MODEL_OPTIONS: dict[str, tuple[Any, ...]] = {"belief.success_head": ("sampled",),
                                             "belief.cost_recipe": ("frontier-setting-v1",),
                                             # the store level and benchmark transfer (level.py)
                                             "belief.level": ("shared", "store"),
                                             "belief.shipped_success": ("keep", "drop"),
                                             "belief.benchmark_factors": ("reference", "offset"),
                                             # the seat weights of the success and score rows (`seat_weights`)
                                             "belief.seat_weights": ("role-v1",)}
# Seat weights (0.4.2): how much each piece's model chain, effort and harness counts in a success or score row
# (`run_rest`). `average` is the rule up to 0.4.1: every piece at 1/n. A role rule gives each role one weight,
# relative to the writer and not rescaled to sum to 1, shared equally by the pieces of that role. `role-v1`: the
# writer (`implementer`) 1, the planner 0.22, the reviewers 0.11. These three numbers are a placeholder from one
# experiment on 8 coding tasks and will change. A fit records its rule in `model_options` under SEAT_KEY (nothing
# under `average`), so a fit is always read with the rule it was made under.
SEAT_KEY = "belief.seat_weights"
SEAT_AVERAGE = "average"
SEAT_RULE = "role-v1"  # what the config value `role` means in this loopmath
SEAT_WRITER = "implementer"
SEAT_RULES: dict[str, dict[str, float]] = {"role-v1": {SEAT_WRITER: 1.0, "planner": 0.22, "reviewer": 0.11}}
# The version the seed key hashes (spec 04 section 3). It stays 3 from 0.2.8: the same data seeds the same
# draws as in 0.2.7, so every number that is not a token count is 0.2.7's.
SEED_VERSION = 3
HEURISTIC_COST_WEIGHT = 0.7  # spec 04 section 2 and D27: allocated (heuristic) cost rows
USER_SOURCES = ("live", "backlog", "history", "user", "orchestrator", "onboard", "habit", "")
HORIZON_NODES = ("horizon:timebox", "horizon:log2h")  # fixed terms of a timeboxed run (spec 04 section 1)
RQ1_EXT = "dev.loopmath.rq1"  # loopmath-exp's ext key; its horizon_s is the fallback for older RQ1 runs
# 0.2.1 (spec 04 section 1): in the cost and tokens rows of a timeboxed task the terms a timebox caps (effort
# and shape) enter at this value, not 1. Set from the RQ1 2 h runs: open-ended effort terms gave max over low x2.64
# (solo luna) and x2.23 (solo sol) against x1.34 and x1.27 observed; ln 1.34 / ln 2.64 = ln 1.27 / ln 2.23 = 0.30.
TIMEBOX_EFFORT_COST = 0.3
TIMEBOX_LEVELS = ("effort:", "family_effort:", "topology:", "position:")


def fit_command(home: Path | str | None = None, *, explicit_home: bool = False) -> str:
    """Name the store when a bare command would fit a different one, or when a retry must keep its path."""
    command = "loopmath self fit"
    if home is None:
        return command
    path = Path(home).absolute()
    if not explicit_home:
        try:
            if path.resolve() == default_home().resolve():
                return command
        except (OSError, RuntimeError):
            pass  # Keep the selected path when the default cannot be resolved.
    return f"{command} --home {shlex.quote(str(path))}"


def other_design(meta: dict, home: Path | None = None) -> str | None:
    """Why a fit cannot be read: it was written by another design version (fits before 0.2 have none,
    version 1), or with a model option this loopmath does not know. None when it can. Light on purpose: `status`
    and `doctor` call it without the engine."""
    version = meta.get("design_version", 1)
    options = meta.get("model_options")
    if version == DESIGN_VERSION or (version == CANDIDATE_DESIGN_VERSION and options is None):
        return None
    if version in (OPT_IN_DESIGN_VERSION, CANDIDATE_DESIGN_VERSION) and isinstance(options, dict):
        reason = _unknown_options(meta.get("fit"), options, version)
        if reason is None:
            return None
    else:
        by = "an older" if isinstance(version, int) and version < DESIGN_VERSION else "another"
        reason = (f"fit {meta.get('fit') or '?'} is from design version {version} (made by {by} loopmath) and this "
                  f"loopmath reads version {DESIGN_VERSION}")
    return f"{reason}; `{fit_command(home)}` makes a new fit"


def _unknown_options(fit_id: Any, options: dict, version: int = OPT_IN_DESIGN_VERSION) -> str | None:
    """Why a fit of version 5 or 6 cannot be read (`other_design`): an empty `model_options` (`fit` writes one only
    with an option set), the keys in it that are not in MODEL_OPTIONS, all by name, or else the first value not
    listed there. None when it has options and every one is known."""
    head = f"fit {fit_id or '?'} is from design version {version} (made by another loopmath)"
    if not options:
        return f"{head} with no model options, which this loopmath does not write"
    keys = sorted(str(k) for k in options if k not in MODEL_OPTIONS)
    if keys:
        return (f"{head} with the model option{'s' if len(keys) > 1 else ''} {', '.join(f'`{k}`' for k in keys)}, "
                "which this loopmath does not know")
    for key, value in options.items():
        if value not in MODEL_OPTIONS[key]:
            return (f"{head} with the model option `{key}` = {json.dumps(value, default=str)}, a value this "
                    "loopmath does not know")
    return None


# ---------------------------------------------------------------- terms

def round_terms(k: int) -> list[Term]:
    if k <= 1:
        return []
    return [("round:2", None, 1.0)] if k == 2 else [("round:3+", None, 1.0)]


@lru_cache(maxsize=65536)
def _task_terms_cached(org: str | None, ttype: str, repo: str, subtype: str | None, task_id: str,
                       features: tuple[tuple[str, str], ...], source: str) -> tuple[Term, ...]:
    terms: list[Term] = [("fixed:intercept", None, 1.0)]
    if org:
        terms.append((f"org:{org}", None, 1.0))
    type_id = f"type:{ttype}"
    terms.append((type_id, None, 1.0))
    repo_key = f"{ttype}/{repo}"
    terms.append((f"repo:{repo_key}", type_id, 1.0))
    parent = f"repo:{repo_key}"
    if subtype:
        sub_key = f"{repo_key}/{subtype}"
        terms.append((f"subtype:{sub_key}", parent, 1.0))
        parent = f"subtype:{sub_key}"
    terms.append((f"task:{task_id}", parent, 1.0))
    for key, value in features:
        terms.append((f"feature:{key}={value}", None, 1.0))
    terms.append((f"source:{source}", None, 1.0))
    return tuple(terms)


def horizon_terms(horizon: float | None, coding: dict | None) -> list[Term]:
    """A run's horizon terms under a fit's coding (`meta.json` `horizons`, spec 04 section 1).

    `horizon:log2h` is log2(horizon / reference_s), so a run at the fit's reference horizon adds 0;
    `horizon:timebox` only when the fit could tell timeboxed from open-ended runs (`timebox`).
    None for an open-ended run, or under a fit without a reference (no timeboxed runs)."""
    ref = (coding or {}).get("reference_s")
    if not horizon or not ref:
        return []
    terms = [(HORIZON_NODES[1], None, math.log2(horizon / float(ref)))]
    return [(HORIZON_NODES[0], None, 1.0)] + terms if coding.get("timebox") else terms


def task_features(task: Task, features: FeatureSet | None = None) -> tuple[tuple[str, str], ...]:
    """Declared feature keys with a known value, sorted. Unknown values carry no information;
    `horizon_s` is not a feature level (see `task_horizon`)."""
    raw = {k: _feature_str(v) for k, v in (task.features or {}).items()}
    return (features or BUILTIN_FEATURES).model_features(raw)


def task_horizon(task: Task) -> float | None:
    """`task.features.horizon_s` in seconds; None when open-ended or unreadable."""
    try:
        return parse_horizon((task.features or {}).get(HORIZON_KEY))
    except ValueError:
        return None


def _feature_str(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    return str(value)


def task_terms(task: Task, source: str, features: FeatureSet | None = None,
               horizons: dict | None = None) -> list[Term]:
    """The task's terms; the horizon terms only under a fit's coding (`horizons`, see `horizon_terms`)."""
    terms = list(_task_terms_cached(task.org or None, task.type or "unknown", task.repo or "unknown",
                                    task.subtype or None, task.id, task_features(task, features), source))
    return terms + horizon_terms(task_horizon(task), horizons) if horizons else terms


@lru_cache(maxsize=65536)
def setting_terms(harness: str, model: str, effort: str, weight: float = 1.0,
                  with_harness: bool = True) -> tuple[Term, ...]:
    prov, fam, ver = model_path(model)
    eff = (effort or "default").lower()
    terms = [(f"provider:{prov}", None, weight), (f"family:{fam}", f"provider:{prov}", weight),
             (f"model:{ver}", f"family:{fam}", weight), (f"effort:{eff}", None, weight),
             (f"family_effort:{fam}|{eff}", f"effort:{eff}", weight)]
    if with_harness:
        terms.append((f"harness:{harness or 'unknown'}", None, weight))
    return tuple(terms)


def factor_node(harness: str, factor: str) -> str:
    """The node of a harness factor: `hfactor:<harness>|<factor>`, with `%` and `|` in the harness label written
    `%25` and `%7C`, so the first bare `|` ends the label and two (label, factor) pairs never share a node
    (`split_factor_node` is the inverse). Labels without those characters read as written."""
    return f"hfactor:{harness.replace('%', '%25').replace('|', '%7C')}|{factor}"


def split_factor_node(node: str) -> tuple[str, str]:
    """(harness label, factor) of an `hfactor:` node (`factor_node`)."""
    label, _, factor = node.split(":", 1)[1].partition("|")
    return label.replace("%7C", "|").replace("%25", "%"), factor


@lru_cache(maxsize=65536)
def factor_terms(harness: str, factors: tuple[str, ...], weight: float = 1.0) -> tuple[Term, ...]:
    """A piece's harness factors (`spec/harness.md`): `factor_node(harness, factor)`, each a child of the
    piece's `harness:<harness>` node. Empty without factors, so a run without a record keeps 0.2.8's rows."""
    h = harness or "unknown"
    return tuple((factor_node(h, f), f"harness:{h}", weight) for f in factors)


def _plain(value: Any) -> Any:
    """A JSON value with one spelling per number: 1.0 is 1."""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    return [_plain(v) for v in value] if isinstance(value, (list, tuple)) else value


def part_node(part: str, value: Any) -> str:
    """The node of a customer part at a value: `cpart:<part>=<value as JSON>`, with `%` and `=` in the part written
    `%25` and `%3D`, so the first `=` ends the part and two (part, value) pairs never share a node."""
    text = json.dumps(_plain(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return f"cpart:{str(part).replace('%', '%25').replace('=', '%3D')}={text}"


def candidate_nodes(key: str, parts: Mapping[str, Any] | None = None) -> tuple[str, ...]:
    """The nodes of a candidate: one per customer part and none for its name, so that two names with the same parts are
    one candidate. A candidate with no parts has one node, of its name: `candidate:<key>`."""
    return tuple(sorted(part_node(p, v) for p, v in parts.items())) if parts else (f"candidate:{key}",)


def is_candidate(node: str) -> bool:
    """Whether a node is of a candidate, its name or a part, or of a setting's option."""
    return node.split(":", 1)[0] in CANDIDATE_LEVELS


def candidate_terms(nodes: tuple[str, ...], weight: float = 1.0) -> tuple[Term, ...]:
    """A candidate's nodes in a row (`candidate_nodes`). Empty without any, so a run of no candidate keeps its rows."""
    return tuple((n, None, weight) for n in nodes)


def option_terms(setting: Setting, held: tuple[str, ...], weight: float = 1.0) -> tuple[Term, ...]:
    """A setting's options as customer parts (`part_node`), beside the harness, model and effort that name it. A part that
    the run's candidate holds (`held`) counts there and not here too. Empty without options."""
    parts = {n.partition("=")[0] for n in held}
    nodes = sorted({part_node(k, v) for k, v in (setting.options or {}).items()})
    return candidate_terms(tuple(n for n in nodes if n.partition("=")[0] not in parts), weight)


@lru_cache(maxsize=65536)
def role_terms(role: str, model: str, weight: float = 1.0) -> tuple[Term, ...]:
    fam = model_path(model)[1]
    return ((f"role:{role}", None, weight), (f"role_family:{role}|{fam}", f"role:{role}", weight))


def _step_key(text: str) -> str:
    return text.replace("%", "%25").replace("#", "%23").replace("|", "%7C")


def step_node(flow: str, piece: str, family: str) -> str:
    """The node of a flow's piece on a model family (SPEC 3.10): `step:<flow>#<piece>|<family>`, with `%`, `#` and
    `|` in the flow and piece ids written `%25`, `%23` and `%7C`, so two (flow, piece) pairs never share a node.
    Ids without those characters read as written."""
    return f"step:{_step_key(flow)}#{_step_key(piece)}|{family}"


@lru_cache(maxsize=65536)
def step_terms(flow: str, piece: str, role: str, model: str, weight: float = 1.0) -> tuple[Term, ...]:
    """The step term of a flow run's piece, a child of the piece's `role_family` node (`role_terms`), at that
    node's weight. Empty outside a flow (`flow` empty), so a run without `run.flow` keeps its rows."""
    if not flow:
        return ()
    fam = model_path(model)[1]
    return ((step_node(flow, piece, fam), f"role_family:{role}|{fam}", weight),)


def _s(setting: Setting) -> tuple[str, str, str]:
    return (setting.harness or "unknown", canonical_model_id(setting.model), (setting.effort or "default").lower())


# ---------------------------------------------------------------- workflow structure

@dataclass
class GateInfo:
    id: str
    after: str
    rule: str
    on_fail: str | None
    judged: str  # piece whose output the gate judges: the repair target, else the piece it follows


@dataclass
class Structure:
    """What the composition needs from a configuration (spec 04 section 3)."""

    workflow_id: str
    pieces: list[str]  # topological order
    roles: dict[str, str]
    settings: dict[str, Setting]
    widths: dict[str, int]
    gates: list[GateInfo]
    loops: list[tuple[tuple[int, ...], list[str]]]  # (gate indices in piece order, pieces in the repair loop)
    k_max: int
    piece_loop: dict[str, int | None] = field(default_factory=dict)  # piece -> index into loops
    gate_loop: dict[int, int | None] = field(default_factory=dict)  # gate index -> index into loops
    shape: str = ""  # topology and position key (`shape_key`); empty means the workflow id
    copies: dict[str, int] = field(default_factory=dict)  # piece -> copies in its group (`copy_groups`)
    factors: tuple[str, ...] = ()  # the run's harness factors, sorted (`spec/harness.md`); () without a record
    flow: str = ""  # the run's flow id (`run.flow.id`), for the step terms (SPEC 3.10); empty outside a flow
    candidate: tuple[str, ...] = ()  # the nodes of the run's candidate (`candidate_nodes`); () outside an experiment
    options: bool = False  # whether the rows hold the settings' options (`option_terms`); no fit before version 6 does


def topological_pieces(workflow: Workflow) -> list[str]:
    declared = [p.id for p in workflow.pieces]
    nodes = list(declared) + [a for a in workflow.artifacts if a not in declared]
    order_key = {n: i for i, n in enumerate(nodes)}
    succ: dict[str, list[str]] = {n: [] for n in nodes}
    indeg = {n: 0 for n in nodes}
    for a, b in workflow.edges:
        if a in succ and b in indeg:
            succ[a].append(b)
            indeg[b] += 1
    ready = sorted([n for n in nodes if indeg[n] == 0], key=order_key.get)
    out: list[str] = []
    while ready:
        n = ready.pop(0)
        out.append(n)
        for m in succ[n]:
            indeg[m] -= 1
            if indeg[m] == 0:
                ready.append(m)
                ready.sort(key=order_key.get)
    placed = set(out)
    out += [n for n in nodes if n not in placed]  # cyclic leftovers keep their declared order
    return [n for n in out if n in set(declared)]


def _piece_reach(workflow: Workflow) -> dict[str, set[str]]:
    """Pieces reachable from each piece through artifacts (piece -> artifact -> piece)."""
    succ: dict[str, set[str]] = {}
    for a, b in workflow.edges:
        succ.setdefault(a, set()).add(b)
    pieces = {p.id for p in workflow.pieces}
    reach: dict[str, set[str]] = {}
    for p in pieces:
        seen: set[str] = set()
        stack = [p]
        while stack:
            n = stack.pop()
            for m in succ.get(n, ()):
                if m not in seen:
                    seen.add(m)
                    stack.append(m)
        reach[p] = {m for m in seen if m in pieces}
    return reach


@lru_cache(maxsize=256)
def _catalog_roles(workflow_id: str) -> frozenset[str] | None:
    wf = _catalog_workflow(workflow_id)
    return frozenset(canonical_role(p.role) for p in wf.pieces) if wf is not None else None


def shape_key(workflow_id: str, roles: Iterable[str]) -> str:
    """The key of a workflow's topology and position nodes (spec 04 section 1): its id, or
    `<id>~<sorted roles joined by +>` when its set of roles differs from the catalog workflow of that
    id (RQ1's `plan_implement` with workers is `plan_implement~planner+worker`). A set, so parallel
    copies of a role (one width-3 piece or three width-1 pieces) are one shape."""
    have = frozenset(canonical_role(r) for r in roles)
    catalog_roles = _catalog_roles(workflow_id)
    if catalog_roles is None or catalog_roles == have:
        return workflow_id
    return f"{workflow_id}~{'+'.join(sorted(have))}"


def copy_groups(order: list[str], roles: dict[str, str], reach: dict[str, set[str]]) -> dict[str, int]:
    """piece -> the number of copies in its group. A group is the pieces of one role with no path
    between them either way, such as `implement-1`, `implement-2`, `implement-3`; a lone piece is 1."""
    groups: list[list[str]] = []
    for p in order:
        for g in groups:
            if roles[g[0]] == roles[p] and all(p not in reach.get(q, ()) and q not in reach.get(p, ()) for q in g):
                g.append(p)
                break
        else:
            groups.append([p])
    return {p: len(g) for g in groups for p in g}


def default_gate_rule(role: str) -> str:
    return {"reviewer": "review_approve", "tester": "tests_pass", "referee": "referee_pick"}.get(role, "gate")


def structure(config: Configuration, factors: Iterable[str] = (), flow: str | None = None,
              candidate: Iterable[str] = (), options: bool = False) -> Structure:
    """The configuration's structure; `factors` are the harness factors every piece runs with (sorted, unique), `flow`
    the run's flow id (`ParsedRun.flow`; None outside a flow), `candidate` the nodes of the run's candidate
    (`candidate_nodes`; none outside an experiment), and `options` whether its rows hold the settings' options."""
    wf = config.workflow
    order = topological_pieces(wf)
    roles = {p.id: canonical_role(p.role) for p in wf.pieces}
    widths = {p.id: max(1, int(p.width or 1)) for p in wf.pieces}
    settings = {}
    for p in wf.pieces:
        s = config.settings.get(p.id) or p.setting
        settings[p.id] = s if s is not None else Setting("unknown", "unknown")
    k_max = max(1, int(wf.control.budget_rounds or 1))  # Counts the first round
    gates: list[GateInfo] = []
    for i, g in enumerate(wf.control.gates):
        judged = g.on_fail if g.on_fail in roles else g.after
        gates.append(GateInfo(g.id or f"g_{g.after}", g.after, g.rule or default_gate_rule(roles.get(g.after, "")),
                              g.on_fail if g.on_fail in roles else None, judged))
    reach = _piece_reach(wf)
    loops: list[tuple[tuple[int, ...], list[str]]] = []
    piece_loop: dict[str, int | None] = {p: None for p in order}
    gate_loop: dict[int, int | None] = {gi: None for gi in range(len(gates))}
    # Loops exist at K_max = 1 too, so gates still decide which pieces a round reaches
    merged: list[tuple[set[int], set[str]]] = []
    for gi, g in enumerate(gates):
        if not g.on_fail or g.after not in roles:
            continue
        start, end = g.on_fail, g.after
        members = {p for p in order if p in (start, end) or (p in reach.get(start, ()) and end in reach.get(p, ()))}
        if start != end and end not in reach.get(start, ()):
            i0, i1 = order.index(start), order.index(end)
            members = set(order[min(i0, i1):max(i0, i1) + 1])
        gs = {gi}
        # repair loops that share a piece share their rounds: merge them (the sweep's tests gate on
        # implement and review gate back to implement are one loop with two gates in order)
        for other in [m for m in merged if m[1] & members]:
            merged.remove(other)
            gs |= other[0]
            members |= other[1]
        merged.append((gs, members))
    for gs, ms in sorted(merged, key=lambda m: min(order.index(p) for p in m[1])):
        members = [p for p in order if p in ms]
        gidx = tuple(sorted(gs, key=lambda i: (order.index(gates[i].after), i)))
        loops.append((gidx, members))
        for p in members:
            piece_loop[p] = len(loops) - 1
        for i in gidx:
            gate_loop[i] = len(loops) - 1
    return Structure(wf.id, order, roles, settings, widths, gates, loops, k_max, piece_loop, gate_loop,
                     shape_key(wf.id, roles.values()), copy_groups(order, roles, reach), tuple(sorted(set(factors))),
                     flow or "", tuple(sorted(set(candidate))), options)


# ---------------------------------------------------------------- rows

def effort_weight(task: Task, timebox_effort: float | None = None) -> float:
    """The value of the timebox-capped terms (TIMEBOX_LEVELS) in a cost or tokens row of `task`: `timebox_effort`
    (default TIMEBOX_EFFORT_COST) when the task has a horizon, else 1 (spec 04 section 1, effort and shape under
    a timebox)."""
    if task_horizon(task) is None:
        return 1.0
    return float(TIMEBOX_EFFORT_COST if timebox_effort is None else timebox_effort)


@lru_cache(maxsize=65536)
def _effort_scaled(terms: tuple[Term, ...], weight: float) -> tuple[Term, ...]:
    return tuple((n, p, v * weight) if n.startswith(TIMEBOX_LEVELS) else (n, p, v) for n, p, v in terms)


def cost_rest(st: Structure, piece: str, k: int, setting: Setting | None = None, *,
              source: str | None = None, effort: float = 1.0,
              prices: Mapping[str, float] | None = None) -> tuple[Term, ...]:
    """Cost and tokens rows without the task part: setting, role (and in a flow run its step term, `step_terms`),
    topology, position, round, control, and with a `source` the position x source node
    `psrc:<shape>#<pos>|<source>` and the family x source node `fsrc:<family>|<source>` (spec 04 section 1); the
    structure's harness factors under the piece's harness, at 1 (`factor_terms`); the run's candidate and the setting's
    options, at 1 (`candidate_terms`, `option_terms`). `effort` is the value of the
    terms a timebox caps, the effort and shape (topology, position) terms (`effort_weight`: below 1 under a
    timebox); the role, step, psrc and fsrc terms stay at 1. `prices` is a fit's price offsets (`FitState.price_offsets`, spec 04 section 2): the
    model's `price:offset` term goes last. The cost head has that node and the tokens head does not, so a
    prediction's shared row prices only its cost."""
    s = setting or st.settings[piece]
    h, m, e = _s(s)
    shape = st.shape or st.workflow_id
    position = f"{shape}#{st.pieces.index(piece)}"
    st_terms = setting_terms(h, m, e)
    shape_terms = ((f"topology:{shape}", None, 1.0), (f"position:{position}", f"topology:{shape}", 1.0))
    if effort != 1.0:
        st_terms, shape_terms = _effort_scaled(st_terms, float(effort)), _effort_scaled(shape_terms, float(effort))
    role = st.roles[piece]
    terms = st_terms + role_terms(role, m) + step_terms(st.flow, piece, role, m) + shape_terms
    if st.factors:
        terms += factor_terms(h, st.factors)
    if st.candidate or st.options:
        terms += candidate_terms(st.candidate) + (option_terms(s, st.candidate) if st.options else ())
    if source is not None:
        fam = model_path(m)[1]
        terms += ((f"psrc:{position}|{source}", f"position:{position}", 1.0),
                  (f"fsrc:{fam}|{source}", f"family:{fam}", 1.0))
    return (terms + tuple(round_terms(k)) + tuple(_control_terms(st.k_max, st.widths[piece]))
            + price_term(prices, m))


def gate_rest(st: Structure, gate: GateInfo, k: int) -> tuple[Term, ...]:
    """Gate rows without the task part: gate rule, round, and the judged piece's setting and role, with its step
    term in a flow run (`step_terms`)."""
    h, m, e = _s(st.settings[gate.judged])
    role = st.roles[gate.judged]
    return (((f"gate:{gate.rule}", None, 1.0),) + tuple(round_terms(k)) + setting_terms(h, m, e, 1.0, False)
            + role_terms(role, m) + step_terms(st.flow, gate.judged, role, m))


def seat_rule(config: Mapping[str, Any] | None) -> str:
    """The seat rule a fit is made under, from a config.toml table: `[belief] seat_weights`, `"role"` (SEAT_RULE)
    or `"average"`. Unset or malformed, it follows the level as `shipped_success` does (level.py): the role rule
    under the store level, and `average` under `level = "shared"`, which stays 0.3.5's fit exactly."""
    b = (config or {}).get("belief")
    b = b if isinstance(b, Mapping) else {}
    value = b.get("seat_weights")
    if value == "role":
        return SEAT_RULE
    if value == SEAT_AVERAGE:
        return SEAT_AVERAGE
    return SEAT_AVERAGE if b.get("level") == "shared" else SEAT_RULE


def fit_seat_rule(meta: Mapping[str, Any]) -> str:
    """The seat rule a fit was made under, from its meta.json: `model_options[SEAT_KEY]`, else `average` (every
    fit before 0.4.2, and a later fit under `average`, which writes no option)."""
    options = meta.get("model_options")
    value = options.get(SEAT_KEY) if isinstance(options, Mapping) else None
    return value if isinstance(value, str) and value in SEAT_RULES else SEAT_AVERAGE


def seat_weights(st: Structure, seats: str = SEAT_RULE) -> dict[str, float]:
    """piece -> the weight of its model chain, effort and harness in the success and score rows (`run_rest`).

    Under a role rule (SEAT_RULES) each role has one weight, shared equally by the pieces of that role: one
    writer counts 1, one planner 0.22, one reviewer 0.11 and each of two reviewers 0.055. The weights are
    relative to the writer and do not sum to 1. The rule covers workflows made of writers, planners and
    reviewers with at least one writer. Any other workflow (a piece of another role such as `tester`, `referee`
    or `worker`, or no writer) keeps `average`, 1/n for each of its n pieces, as does every workflow under
    `seats = "average"`. A workflow of one piece is at 1 under every rule."""
    n = max(1, len(st.pieces))
    weights = SEAT_RULES.get(seats)
    roles = [st.roles[p] for p in st.pieces]
    if weights is None or SEAT_WRITER not in roles or any(r not in weights for r in roles):
        return {p: 1.0 / n for p in st.pieces}
    return {p: weights[r] / roles.count(r) for p, r in zip(st.pieces, roles)}


def run_rest(st: Structure, seats: str = SEAT_RULE) -> tuple[Term, ...]:
    """Success and score rows without the task part: topology, control, and per piece its model chain,
    effort and harness at its seat weight (`seat_weights` under the rule `seats`: by role from 0.4.2, 1/n
    under `average`) with its harness factors and its setting's options (`option_terms`) at that weight, plus its
    role and role x family (weight 1/g, g the copies in its group, so parallel copies carry the role effect once, as
    one wide piece does), and in a flow run its step term at the role x family weight (`step_terms`). The run's
    candidate enters once, at 1 (`candidate_terms`)."""
    terms: list[Term] = [(f"topology:{st.shape or st.workflow_id}", None, 1.0)]
    terms += _control_terms(st.k_max, max(st.widths.values() or [1]))
    terms += candidate_terms(st.candidate)
    weight = seat_weights(st, seats)
    for piece in st.pieces:
        h, m, e = _s(st.settings[piece])
        terms += setting_terms(h, m, e, weight[piece])
        if st.factors:
            terms += factor_terms(h, st.factors, weight[piece])
        if st.options:
            terms += option_terms(st.settings[piece], st.candidate, weight[piece])
        g = 1.0 / (st.copies.get(piece) or 1)
        terms += role_terms(st.roles[piece], m, g) + step_terms(st.flow, piece, st.roles[piece], m, g)
    return tuple(terms)


def cost_row(task: Task, source: str, st: Structure, piece: str, k: int,
             setting: Setting | None = None, features: FeatureSet | None = None) -> list[Term]:
    return task_terms(task, source, features) + list(cost_rest(st, piece, k, setting, source=source,
                                                               effort=effort_weight(task)))


def gate_row(task: Task, source: str, st: Structure, gate: GateInfo, k: int,
             features: FeatureSet | None = None) -> list[Term]:
    return task_terms(task, source, features) + list(gate_rest(st, gate, k))


def run_row(task: Task, source: str, st: Structure, features: FeatureSet | None = None,
            seats: str = SEAT_RULE) -> list[Term]:
    return task_terms(task, source, features) + list(run_rest(st, seats))


def _control_terms(k_max: int, width: int) -> list[Term]:
    """Budget and width on a log2 scale, so a few runs with a huge budget (RQ1's 200 rounds) do
    not set the coefficient that the usual 2 to 5 rounds use."""
    out = []
    if k_max > 1:
        out.append(("control:budget", None, math.log2(k_max)))
    if width > 1:
        out.append(("control:width", None, math.log2(width)))
    return out


def rows_for_config(task: Task, config: Configuration, source: str = "user",
                    features: FeatureSet | None = None, factors: Sequence[str] = (),
                    seats: str = SEAT_RULE) -> dict:
    """Prediction rows: per (piece, round), per (gate, round), one run row, and the structure. `factors`: the
    harness factors on every piece (`spec/harness.md`); `seats`: the seat rule of the run row (`seat_weights`)."""
    st = structure(config, factors)
    cost = {}
    for piece in st.pieces:
        rounds = st.k_max if st.piece_loop.get(piece) is not None else 1
        for k in range(1, rounds + 1):
            cost[(piece, k)] = cost_row(task, source, st, piece, k, features=features)
    gate = {}
    for gi, g in enumerate(st.gates):
        rounds = st.k_max if st.gate_loop.get(gi) is not None else 1
        for k in range(1, rounds + 1):
            gate[(gi, k)] = gate_row(task, source, st, g, k, features)
    return {"structure": st, "cost": cost, "gate": gate, "run": run_row(task, source, st, features, seats)}


# ---------------------------------------------------------------- reading run documents

# The harness record of a run document (`spec/harness.md` sections 1 and 2). The reader is that of the package that
# writes one, carried here so that the belief reads it from the document alone.
HARNESS_EXT, HARNESS_BARE = "dev.loopmath.harness", "harness"  # the bare key is read too, and never written
_FACTOR_KIND = re.compile(r"[A-Za-z0-9-]+")


def _factor(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = unicodedata.normalize("NFC", value).strip()
    if not text or "\n" in text or "\r" in text:
        return None
    kind, sep, name = text.partition(":")
    name = name.strip()
    if sep and name and _FACTOR_KIND.fullmatch(kind):
        return f"{kind.lower()}:{name}"
    return f"other:{text}"


def harness_factors(record: Any) -> tuple[str, ...]:
    """The record's factors: cleaned, sorted and unique. A string without a kind is `other:<string>`; a value that is
    not a non-empty one-line string is dropped. Any kind and any schema version is read."""
    if not isinstance(record, dict) or not isinstance(record.get("factors"), list):
        return ()
    return tuple(sorted({f for f in map(_factor, record["factors"]) if f is not None}))


def harness_record(doc: Any) -> dict | None:
    """The harness record on an OCP run document, with its factors cleaned; None when there is none."""
    run = doc.get("run") if isinstance(doc, dict) else None
    ext = run.get("ext") if isinstance(run, dict) else None
    for key in (HARNESS_EXT, HARNESS_BARE) if isinstance(ext, dict) else ():
        if isinstance(ext.get(key), dict):
            return {**ext[key], "factors": list(harness_factors(ext[key]))}
    return None


@dataclass
class AttemptObs:
    piece: str
    round: int
    usd: float | None
    tokens: float | None
    weight: float
    setting: Setting
    repriced: bool = True  # False: the recorded dollars, not the current tariff
    streams: tuple[float, ...] = ()  # input, cache read, cache write, output tokens (pricing.STREAMS order)


class Paid(NamedTuple):
    """The dollars of a run as a log holds them, each with whether they were worked out from tokens: of each attempt,
    None for one with none, or of the whole run, where they are not known attempt by attempt."""

    attempts: Sequence[tuple[float, bool] | None] = ()
    run: tuple[float, bool] | None = None


@dataclass
class WholeObs:
    """The dollars of a whole run, and the (piece, round, setting) of each attempt that they paid for."""

    usd: float
    repriced: bool
    attempts: tuple[tuple[str, int, Setting], ...]


@dataclass
class ParsedRun:
    run_id: str
    task: Task
    config: Configuration
    source: str
    attempts: list[AttemptObs]
    gates: list[tuple[int, int, bool]]  # (gate index, round, passed)
    evidence: Evidence | None
    score_meta: dict[str, dict]  # score name -> {unit, better, scale}
    rule: AcceptanceRule
    dropped: dict[str, int] = field(default_factory=dict)
    checks: dict[str, int] = field(default_factory=dict)  # check name -> attempts that ran no model
    harness: dict | None = None  # the run's harness record (`harness_record`), None without one
    flow: str | None = None  # the run's flow id (`run.flow.id`), None without `run.flow`
    whole: WholeObs | None = None  # the run's dollars, when they are known as one sum

    @property
    def factors(self) -> tuple[str, ...]:
        return harness_factors(self.harness)


class Unusable(ValueError):
    """A run document the fit cannot use; the message is the reason recorded in meta.json."""


def data_source(doc: dict, origin: str | None = None) -> str:
    """spec 04 section 1 `source` level: user, sweep, e0, rq1, repo_history, benchmark, shared:<org>.

    The source is where the fit found the run: `origin` is `user` for a run in the
    store, whatever its label says, the manifest source for a shipped run, `shared:<org>` for
    an import. A document given without an origin falls back to its own label.
    """
    return origin or source_label(doc)


def source_label(doc: dict) -> str:
    """The source the document names itself: a user kind is `user`, a share export `shared:<org>`."""
    run = doc.get("run") or {}
    ext = run.get("ext") or {}
    share = ext.get("dev.loopmath.share")
    if isinstance(share, dict):
        # the importer writes `source` and `task.org` as `shared:<org_hash>` already: never prefix twice. With no
        # org at all the source is `shared`, the name `fit --without shared` takes (0.2.3)
        org = (share.get("source") or share.get("org") or share.get("org_hash") or (run.get("task") or {}).get("org")
               or "")
        name = str(org).removeprefix("shared:")
        return f"shared:{name}" if name and name != "shared" else "shared"
    src = (run.get("task") or {}).get("source")
    kind = src.get("kind") if isinstance(src, dict) else src
    kind = str(kind or "").strip().lower()
    if kind in USER_SOURCES:
        return "user"
    return kind


def task_from_doc(doc: dict, origin: str | None = None) -> Task:
    """The task of a run document; `origin` is where the fit found it (see `data_source`).

    When the origin overrides the document's own label, the label stays readable in
    `task.extra["source_label"]`; it is not a model node (spec 04 section 1).
    """
    run = doc.get("run") or {}
    t = run.get("task") or {}
    labels = run.get("labels") or {}
    features = {str(k): _feature_str(v) for k, v in (t.get("features") or {}).items()}
    if HORIZON_KEY not in features:  # older RQ1 runs keep the horizon in loopmath-exp's own ext key
        rq1 = (run.get("ext") or {}).get(RQ1_EXT)
        if isinstance(rq1, dict) and rq1.get(HORIZON_KEY) is not None:
            features[HORIZON_KEY] = _feature_str(rq1[HORIZON_KEY])
    labeled = t.get("labeled_by")
    source = data_source(doc, origin)
    label = source_label(doc) if origin else source
    return Task(
        id=str(t.get("id") or labels.get("task") or run.get("id") or "unknown"),
        type=str(t.get("type") or labels.get("type") or "unknown"),
        repo=str(t.get("repo") or labels.get("repo") or run.get("workspace") or "unknown"),
        title="",
        subtype=t.get("subtype") or None,
        org=t.get("org") or None,
        features=features,
        base_commit=t.get("base_commit"),
        source=source,
        labeled_by=(labeled.get("how") if isinstance(labeled, dict) else labeled),
        extra={"source_label": label} if label != source else {},
    )


def _model_str(model: Any) -> str:
    if isinstance(model, dict):
        return str(model.get("id") or model.get("raw") or "unknown")
    return str(model or "unknown")


def _setting_from(d: Any) -> Setting:
    if isinstance(d, Setting):
        return d
    d = d or {}
    return Setting(harness=str(d.get("harness") or "unknown"), model=canonical_model_id(_model_str(d.get("model"))),
                   effort=str(d.get("effort") or "default"), context_policy=str(d.get("context_policy") or "fresh"),
                   options=_options(d.get("options"), {}))


def _options(given: Any, base: Mapping[str, Any]) -> dict[str, Any]:
    """The options of a setting as they are stated, or `base` where it states none."""
    return {str(k): v for k, v in given.items()} if given else dict(base)


def _catalog_workflow(ref: str) -> Workflow | None:
    from ..workflows.format import catalog

    return catalog().get(ref)


def workflow_from_doc(wf: dict) -> Workflow:
    """An OCP 2.3 workflow, a `types.Workflow.to_dict()`, or a catalog `{ref, version}`."""
    if "ref" in wf and "pieces" not in wf:
        found = _catalog_workflow(str(wf["ref"]))
        if found is None:
            raise Unusable("workflow ref not resolved")
        return found
    pieces = []
    for p in wf.get("pieces") or []:
        role = p.get("role") or ("worker" if p.get("workflow") else "worker")
        setting = _setting_from(p["setting"]) if p.get("setting") else None
        pieces.append(Piece(id=str(p["id"]), role=canonical_role(role), setting=setting, width=int(p.get("width") or 1)))
    if not pieces:
        raise Unusable("workflow has no pieces")
    artifacts = tuple(a["id"] if isinstance(a, dict) else str(a) for a in wf.get("artifacts") or [])
    edges = tuple((str(e[0]), str(e[1])) if isinstance(e, (list, tuple)) else (str(e["from"]), str(e["to"]))
                  for e in wf.get("edges") or [])
    ctl = wf.get("control") or {}
    raw_gates = ctl.get("gates") or []
    roles = {p.id: p.role for p in pieces}
    gates: list[Gate] = []
    if raw_gates and isinstance(raw_gates[0], dict):  # types form
        for g in raw_gates:
            gates.append(Gate(id=str(g.get("id") or f"g_{g.get('after')}"), after=str(g.get("after")),
                              rule=str(g.get("rule") or default_gate_rule(roles.get(str(g.get("after")), ""))),
                              on_fail=g.get("on_fail")))
        budget = ctl.get("budget_rounds", ctl.get("budget"))
    else:  # OCP form
        repair = ctl.get("repair") or {}
        rules = ((ctl.get("ext") or {}).get("dev.loopmath.gate_rules") or {})
        for after in raw_gates:
            after = str(after)
            gates.append(Gate(id=f"g_{after}", after=after,
                              rule=str(rules.get(after) or default_gate_rule(roles.get(after, ""))),
                              on_fail=repair.get(after)))
        budget = ctl.get("budget", ctl.get("budget_rounds"))
    rescue = ctl.get("rescue")
    rescue_kind = rescue.get("kind") if isinstance(rescue, dict) else (rescue or "redo_usual")
    control = Control(gates=tuple(gates), budget_rounds=max(1, int(budget or 1)), rescue=str(rescue_kind))
    return Workflow(id=str(wf.get("id") or wf.get("ref") or "custom"), version=int(wf.get("version") or 1),
                    title=str(wf.get("title") or ""), pieces=tuple(pieces), artifacts=artifacts, edges=edges,
                    control=control)


def config_from_doc(cfg: dict) -> Configuration:
    wf = workflow_from_doc(cfg.get("workflow") or {})
    raw = cfg.get("settings") or {}
    settings = {}
    for p in wf.pieces:
        if p.id in raw:
            settings[p.id] = _setting_from(raw[p.id])
        elif p.setting is not None:
            settings[p.id] = p.setting
    missing = [p.id for p in wf.pieces if p.id not in settings]
    if missing:
        raise Unusable("piece without a setting")
    cid = cfg.get("id")
    if not cid:
        from ..workflows.ids import config_id

        # The id is made of the options as text, as it always was.
        cid = config_id(wf, {p: replace(s, options={k: str(v) for k, v in s.options.items()})
                             for p, s in settings.items()})
    return Configuration(id=str(cid), workflow=wf, settings=settings)


def rule_from_doc(doc: dict, default: AcceptanceRule = DEFAULT_RULE) -> AcceptanceRule:
    """The run's stored rule. A score target no finite float holds, or a `window_days` no timedelta holds, is
    refused by name (`Unusable`, a ValueError, which every reader of a malformed rule catches); any other
    malformed score raises ValueError or TypeError as before."""
    r = (doc.get("run") or {}).get("acceptance_rule")
    if not isinstance(r, dict) or not r.get("name"):
        return default
    score = r.get("score")
    st = None
    if isinstance(score, dict) and score.get("name") and score.get("target") is not None:
        st = ScoreTarget(name=str(score["name"]), target=_rule_target(score["target"]),
                         better=str(score.get("better") or "higher"), scale=str(score.get("scale") or "linear"))
    return AcceptanceRule(name=str(r["name"]), definition=str(r.get("definition") or r["name"]),
                          requires=tuple(r.get("requires") if r.get("requires") is not None else ("tests",)),
                          score=st, excludes_events=tuple(r.get("excludes_events") or ("revert", "incident")),
                          window_days=_rule_window(r.get("window_days")))


def _rule_target(value: Any) -> float:
    """A stored score target as a float; one past the float range, infinite or NaN is refused by name."""
    try:
        target = float(value)
    except OverflowError:
        target = math.inf
    if not math.isfinite(target):
        raise Unusable("score target not a finite number")
    return target


def _rule_window(value: Any) -> int:
    """A stored `window_days` (0 or none: 14); a day count past 999999999 either way (`timedelta.max.days`), or
    an infinite float, is refused by name."""
    try:
        days = int(value or 14)
    except OverflowError:
        raise Unusable("window_days past 999999999") from None
    if abs(days) > timedelta.max.days:
        raise Unusable("window_days past 999999999")
    return days


_PRICES = None


def _price_table():
    global _PRICES
    if _PRICES is None:
        try:
            from ..price import load_prices

            _PRICES = load_prices()
        except Exception:  # noqa: BLE001 - a missing or broken table falls back to recorded dollars
            _PRICES = False
    return _PRICES or None


MODEL_TOKENS = "dev.loopmath.model_tokens"  # {model_id: {OCP cost token fields}}
_OCP_TOKEN_FIELDS = ("input_tokens", "cached_input_tokens", "cache_creation_tokens", "output_tokens")


def _ocp_fields(cost: dict) -> dict[str, float]:
    """The four OCP token fields of a cost record; cache writes fall back to their 5m and 1h halves."""
    fields = {name: float(cost.get(name) or 0) for name in _OCP_TOKEN_FIELDS}
    if not cost.get("cache_creation_tokens"):
        fields["cache_creation_tokens"] = float(cost.get("cache_creation_5m_tokens") or 0) + \
            float(cost.get("cache_creation_1h_tokens") or 0)
    return fields


def _price_split(split: dict, table) -> float | None:
    """Dollars for `{model: OCP token fields}`, each model at its own current rate, summed; None when any
    part is unpriced or unlabelled (`price.price_model_tokens`)."""
    from ..price import price_model_tokens

    usd = price_model_tokens(split, table).get("usd")
    return float(usd) if usd is not None else None


def attempt_cost(cost: dict, model: str) -> tuple[float | None, float | None, bool]:
    """(usd, total tokens, repriced) for one attempt's cost record (spec 04 section 2).

    Dollars are repriced under the current tariff, each model's tokens at that model's rate:
    - a split in `ext["dev.loopmath.model_tokens"]`, of any number of models, prices each model's
      part; an unpriced part or one under `"unknown"` leaves no dollars, so the attempt gives no
      cost observation;
    - `{}` there means several models and no split: the recorded dollars stay, not repriced, and are
      never collapsed onto one model;
    - no split but logmatch `parts`: the split is summed from the parts and priced the same way;
    - neither: every token ran on `model`, and without a rate for it the recorded dollars stay.
    Without a price table every attempt keeps its recorded dollars.
    """
    fields = _ocp_fields(cost)
    tokens = sum(fields.values()) or None
    recorded = cost.get("usd")
    recorded = float(recorded) if recorded is not None else None
    table = _price_table()
    if table is None or not tokens:
        return recorded, tokens, False
    ext = cost.get("ext") or {}
    split = ext.get(MODEL_TOKENS)
    if split is not None and not (isinstance(split, dict) and split):
        return recorded, tokens, False
    if split is None:
        from ..logmatch.costs import model_tokens_from_parts

        parts = (ext.get("dev.loopmath.logmatch") or {}).get("parts")
        split = model_tokens_from_parts(parts) if isinstance(parts, list) else {}
    if split:
        usd = _price_split(split, table)
        return usd, tokens, usd is not None
    usd = _price_split({model: fields}, table)
    return (usd, tokens, True) if usd is not None else (recorded, tokens, False)


def _cost_weight(cost: dict) -> float:
    """`basis: measured` is verified (1.0), `allocated` is heuristic (0.7); asserted rows are excluded (0)."""
    basis = str(cost.get("basis") or "").lower()
    match = ((cost.get("ext") or {}).get("dev.loopmath.logmatch") or {})
    tier = str(match.get("tier") or cost.get("evidence") or cost.get("tier") or "").lower()
    if tier == "asserted" or basis == "asserted":
        return 0.0
    if basis == "allocated" or tier == "heuristic":
        return HEURISTIC_COST_WEIGHT
    return 1.0


def _verdict_pass(value: Any) -> bool | None:
    v = str(value or "").lower()
    if v in ("accept", "pass", "approve", "approved", "done"):
        return True
    if v in ("reject", "fail", "rejected", "failed"):
        return False
    return None


def _check_name(a: dict, node: dict) -> str | None:
    """The check a non-model attempt ran (a gate's command, such as the test suite), else None.

    A check has no model, no usage and no workflow piece: the harness ran it, so it is not
    evidence about any setting and it is not a dropped observation.
    """
    setting = a.get("setting") if isinstance(a.get("setting"), dict) else {}
    cost = a.get("cost") if isinstance(a.get("cost"), dict) else {}
    if a.get("model") or setting.get("model"):
        return None
    if any(float(cost.get(k) or 0) > 0 for k in ("usd", *_OCP_TOKEN_FIELDS)):
        return None
    gate = node.get("gate") if isinstance(node.get("gate"), dict) else {}
    return str(gate.get("rule") or node.get("id") or a.get("node") or a.get("harness") or "check")


def run_evidence(doc: dict, rule: AcceptanceRule, *, now: datetime,
                 q_by_tier: dict[str, float] | None = None,
                 quality: tuple[float | None, float | None] | None = None) -> Evidence:
    """The run's outcome as the fit reads it: `rules.evidence` under `rule` (None `q_by_tier`: the built-in q;
    `quality`: a flow run's combined quality, as `outcome_evidence` takes it)."""
    from . import rules

    return rules.evidence(doc, rule, now=now, q_by_tier=q_by_tier, quality=quality)


def parse_run(doc: dict, *, now: datetime | None = None, rule: AcceptanceRule | None = None,
              origin: str | None = None, q_by_tier: dict[str, float] | None = None,
              quality: tuple[float | None, float | None] | None = None,
              paid: Paid = Paid()) -> ParsedRun:
    """Everything the fit needs from one finished OCP v0.3 run document. Raises Unusable.

    `origin` is where the fit found the document (`data_source`); None reads its label. `q_by_tier` is
    `outcome.q.<tier>` from config.toml, passed to `outcome_evidence` (None: the built-in q), and so is
    `quality`, a flow run's combined quality. `paid` has the dollars that are known beside the document; an attempt
    without is priced under the current tariff (`attempt_cost`), but not in a run whose dollars are one sum, which no
    attempt is given a part of.
    """
    run = doc.get("run") or {}
    cfg = run.get("configuration")
    if not isinstance(cfg, dict):
        raise Unusable("no configuration")
    config = config_from_doc(cfg)
    task = task_from_doc(doc, origin)
    source = task.source
    harness = harness_record(doc)
    st = structure(config, harness_factors(harness))
    dropped: dict[str, int] = {}
    checks: dict[str, int] = {}

    nodes = {n.get("id"): n for n in doc.get("nodes") or [] if isinstance(n, dict)}
    node_vertex = {i: n.get("vertex") for i, n in nodes.items()}
    from ..ocp.membership import imported_node_map

    imported_vertices = imported_node_map(doc)
    attempts: list[AttemptObs] = []
    ran: list[tuple[str, int, Setting]] = []
    by_piece_round: dict[tuple[str, int], list[dict]] = {}
    for i, a in enumerate(doc.get("attempts") or []):
        piece = a.get("vertex") or node_vertex.get(a.get("node"))
        node = nodes.get(a.get("node"))
        if (piece not in st.settings and node is not None and "vertex" not in a and "vertex" not in node
                and _check_name(a, node) is None):
            mapped = imported_vertices.get(a.get("node"))
            if isinstance(mapped, str) and mapped in st.settings:
                piece = mapped
        if piece not in st.settings:
            name = _check_name(a, nodes.get(a.get("node")) or {})
            if name is not None:
                checks[name] = checks.get(name, 0) + 1
            else:
                dropped["attempt outside the workflow"] = dropped.get("attempt outside the workflow", 0) + 1
            continue
        k = a.get("round")
        if k is None:
            k = a.get("n") if st.widths.get(piece, 1) == 1 else 1
        k = max(1, int(k or 1))
        by_piece_round.setdefault((piece, k), []).append(a)
        base = st.settings[piece]
        override = a.get("setting") or {}
        model = override.get("model") or a.get("model")
        setting = Setting(
            harness=str(override.get("harness") or a.get("harness") or base.harness),
            model=canonical_model_id(_model_str(model)) if model else base.model,
            effort=str(override.get("effort") or a.get("effort") or base.effort),
            options=_options(override.get("options"), base.options),
        )
        ran.append((piece, k, setting))
        cost = a.get("cost") or {}
        given = paid.attempts[i] if i < len(paid.attempts) else None
        weight = _cost_weight(cost) if cost or given is not None else 0.0
        usd, tokens, repriced = attempt_cost(cost, setting.model) if cost else (None, None, False)
        usd, repriced = (usd, repriced) if given is None else given
        usd = usd if paid.run is None else None
        if weight <= 0 or ((usd is None or usd <= 0) and not tokens):
            if paid.run is None:
                dropped["attempt without usable cost"] = dropped.get("attempt without usable cost", 0) + 1
            continue
        streams = tuple(_ocp_fields(cost)[name] for name in _OCP_TOKEN_FIELDS)
        attempts.append(AttemptObs(piece, k, usd if usd and usd > 0 else None, tokens, weight, setting, repriced,
                                   streams))

    ran = ran or [(p, 1, s) for p, s in st.settings.items() for _ in range(st.widths.get(p, 1))]
    whole = WholeObs(*paid.run, tuple(ran)) if paid.run is not None and paid.run[0] > 0 and ran else None
    gates = _gate_observations(doc, st, by_piece_round)
    from .rules import resolve_rule

    use_rule = rule or resolve_rule(doc)  # one resolver for every reader (0.2.7); raises on a malformed score
    evidence = run_evidence(doc, use_rule, now=now or datetime.now().astimezone(), q_by_tier=q_by_tier,
                            quality=quality)
    flow = (run.get("flow") or {}).get("id") if isinstance(run.get("flow"), dict) else None
    return ParsedRun(str(run.get("id") or task.id), task, config, source, attempts, gates, evidence,
                     run_score_meta(doc, evidence, use_rule), use_rule, dropped, checks, harness,
                     flow if isinstance(flow, str) and flow else None, whole)


def run_score_meta(doc: dict, evidence: Evidence, rule: AcceptanceRule) -> dict[str, dict]:
    """Each score's unit, direction and scale, from the run's first signal of that name. A flow run's combined
    quality (`outcome_evidence`) is a fraction in the rule's direction; a score name a judge scored with no
    combined value has no entry."""
    run = doc.get("run") or {}
    score_meta: dict[str, dict] = {}
    for s in run.get("signals") or []:
        if s.get("kind") == "score" and isinstance(s.get("value"), (int, float)) and not isinstance(s.get("value"), bool):
            score_meta.setdefault(str(s["name"]), {"unit": s.get("unit"), "better": s.get("better") or "higher",
                                                   "scale": s.get("scale") or "linear"})
    share = (run.get("ext") or {}).get("dev.loopmath.share")
    if isinstance(share, dict):
        for name, meta in (share.get("score_meta") or {}).items():
            score_meta.setdefault(str(name), dict(meta))
        for name in (evidence.scores or {}):
            score_meta.setdefault(str(name), {"unit": None, "better": "higher", "scale": "linear"})
    elif isinstance(run.get("flow"), dict) and rule.score is not None:
        from ..flows import judges

        if any(judges.judged(doc, rule.score.name)):
            score_meta.pop(rule.score.name, None)
            if rule.score.name in (evidence.scores or {}):
                score_meta[rule.score.name] = {"unit": None, "better": rule.score.better, "scale": "fraction"}
    return score_meta


def _gate_observations(doc: dict, st: Structure, by_piece_round: dict) -> list[tuple[int, int, bool]]:
    """(gate index, round, passed) per gate evaluation, read from which pieces ran in which round.

    Within a round the pieces of a loop run in order and each gate either lets the round go on
    or sends it back. So a gate followed by more pieces of its loop (or, outside loops, of the
    workflow) passed in round `k` exactly when one of them ran in round `k`. The loop's last
    gate failed in every round but the last; its last result comes from a verdict signal on the
    gate piece's attempt, else from that attempt's outcome (done passes; rejected or failed fails).

    Infrastructure failures judge nothing: a run flagged `infra_error` gives no gate observations,
    and neither does a round whose gate-piece attempt is flagged `dev.loopmath.infra_error` or
    carries an `error` verdict. Their costs still count.
    """
    run = doc.get("run") or {}
    ext = run.get("ext") or {}
    if (ext.get("dev.loopmath.prior") or {}).get("infra_error") or ext.get("dev.loopmath.infra_error"):
        return []
    signals_by_attempt: dict[str, list[dict]] = {}
    for s in run.get("signals") or []:
        if s.get("kind") == "verdict" and s.get("at_attempt"):
            signals_by_attempt.setdefault(str(s["at_attempt"]), []).append(s)

    def infra(a: dict) -> bool:
        if (a.get("ext") or {}).get("dev.loopmath.infra_error"):
            return True
        return any(str(s.get("value") or "").lower() == "error" for s in signals_by_attempt.get(str(a.get("id")), []))

    ran = set(by_piece_round)
    out: list[tuple[int, int, bool]] = []
    for gi, g in enumerate(st.gates):
        li = st.gate_loop.get(gi)
        members = st.loops[li][1] if li is not None else st.pieces
        if g.after not in members:
            continue
        later = members[members.index(g.after) + 1:]
        rounds = sorted({k for (p, k) in ran if p in members}) if li is not None else [1]
        last = rounds[-1] if rounds else 1
        for k in sorted({k for (p, k) in ran if p == g.after and (li is not None or k == 1)}):
            if any(infra(a) for a in by_piece_round.get((g.after, k), [])):
                continue
            if later:
                out.append((gi, k, any((p, k) in ran for p in later)))
                continue
            if k < last:
                out.append((gi, k, False))
                continue
            passed = None
            for a in by_piece_round.get((g.after, k), []):
                for s in signals_by_attempt.get(str(a.get("id")), []):
                    v = _verdict_pass(s.get("value"))
                    passed = v if v is not None else passed
            if passed is None:
                for a in by_piece_round.get((g.after, k), []):
                    res = ((a.get("outcome") or {}).get("result") or a.get("status") or "").lower()
                    if res in ("rejected", "failed"):
                        passed = False
                    elif res == "done" and passed is None:
                        passed = True
            if passed is not None:
                out.append((gi, k, passed))
    return out


def rows_for_run(run_doc: dict, seats: str = SEAT_RULE) -> dict:
    """Fitting rows for one run document: {cost, tokens, gate, success, scores} plus its structure; `seats` is
    the seat rule of the success and score rows (`seat_weights`)."""
    pr = parse_run(run_doc)
    st = structure(pr.config, pr.factors, pr.flow)
    out: dict[str, Any] = {"run": pr.run_id, "source": pr.source, "structure": st,
                           "cost": [], "tokens": [], "gate": [], "success": None, "scores": {}}
    for a in pr.attempts:
        terms = cost_row(pr.task, pr.source, st, a.piece, a.round, a.setting)
        if a.usd:
            out["cost"].append((terms, math.log(a.usd), a.weight))
        if a.tokens:
            out["tokens"].append((terms, math.log(a.tokens), a.weight))
    for gi, k, passed in pr.gates:
        out["gate"].append((gate_row(pr.task, pr.source, st, st.gates[gi], k), 1.0 if passed else 0.0))
    row = run_row(pr.task, pr.source, st, seats=seats)
    if pr.evidence is not None and pr.evidence.z is not None:
        out["success"] = (row, float(pr.evidence.z), float(pr.evidence.q))
    for name, value in (pr.evidence.scores if pr.evidence else {}).items():
        out["scores"][name] = (row, float(value))
    return out
