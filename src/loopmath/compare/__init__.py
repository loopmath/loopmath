"""Is this change worth it on my tasks? The paired A/B of a base arm and a candidate arm.

The two calls other tools build on (a gate, an importer, `check-change` of loopmath 0.4):

    paired(base_runs, cand_runs, *, rule, budget_usd=None) -> Comparison
    observe(x, rule) -> Observation

Each element of `base_runs` and `cand_runs` is an OCP v0.3 run document, a `loopmath.harness-runs/0.1`
record, or an `Observation` already made; `observe` turns any of them into an `Observation`,
the one small normalized record the statistics read. Runs pair up by (experiment, pair key) when they carry
the pair key `run.ext["dev.loopmath.pair"]` (every run or none), else by (experiment, task) in start order.
A pair must share its task, and its base commit when both runs carry one; a run id given twice raises. The
statistics are in `compare/model.py`; the adopt threshold, calibrated for a look after every pair up to
`max_pairs`, is in `compare/calibration.py`.

`rule` spellings:
- `accept`: each run's own acceptance rule, the one every loopmath reader applies (`belief.rules.resolve_rule`),
  and `check-change`'s default; runs whose own rules differ are refused;
- a rule name from config or a short form: `tests`, `review`, `tests+referee`, `merged`, `perf>=2400`;
- `score:NAME`: the raw score NAME, higher is better; `score:NAME:lower`: lower is better;
- an `AcceptanceRule`, or a rule dict as stored on a run.

A failed run (no attempt done, at least one failed, lost or canceled, and no outcome) counts as not
accepted under an acceptance rule, and its cost counts. A run whose outcome cannot be read (no verdict, an
`error` verdict, a failed judge) is unscored, not zero, as harness2 keeps a failed judge
(`harness2/core/spec.py:200-250`); its cost still counts. A run document whose `run.signals` is not a list is
read as one with no signals (`belief.outcome.signal_list`), named in `reasons` (`unreadable:signals`).

A flow run (one with `run.flow`) that a judge scored under its own rule's score name reads that score as the
judges' unpooled estimate on the fraction scale, from one fit of the judges over the runs of both arms
(`flows.judges.current_quality`), never a judge's raw score or the pooled combined quality; an acceptance rule
with that score name reads it too. When the judges give the run no unpooled estimate, the score is not read
(under a score rule the run is unscored). The run's judge warnings (`Observation.notes`), with an unpooled
estimate or without one, are named in `reasons`. Compare reads the fit when it is called and stores nothing.
Members of a flow run's `run.signals` list that are not objects are left out of the fit, as the plan's fit
leaves them out. A flow run no judge scored under that name, and any other score name, read as above.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any, Iterable

import numpy as np

from ..output import counted
from . import model as M
from . import value as V

SCHEMA = "loopmath.compare/1"
HARNESS_RUNS_SCHEMA = "loopmath.harness-runs/0.1"
CHECK_EXT = "dev.loopmath.check"  # run.ext key: {"check": chk_..., "arm": "base"|"cand", "pair": "p01"}
PAIR_EXT = "dev.loopmath.pair"  # the one pair key: {"pair": "<id>", "arm": "<arm or null>"}, or the id alone
GATE_EXT = "dev.loopmath.gate"  # a harness-runs record's ext key, from the gate: {"arm": ..., "pair": ...}
ADAPTER_EXT = "dev.loopmath.adapter.harness-runs"  # run.ext key of a run made from a row: {"row_id": ..., ...}
FAILED_STATUSES = frozenset({"failed", "lost", "canceled"})
DONE_STATUSES = frozenset({"done", "settled_unverified"})
ZERO_USD = 1e-6  # a run priced at $0 enters the log-cost model at a millionth of a dollar
ACCEPT = "accept"

try:  # the harness record's ext key; this fallback until `loopmath.harness_record` is in the tree
    from ..harness_record import EXT_KEY as HARNESS_EXT  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover
    HARNESS_EXT = "dev.loopmath.harness"
HARNESS_EXT_ALIASES = (HARNESS_EXT, "harness")


@dataclass(frozen=True)
class Observation:
    """One run of one arm, as the comparison reads it. Every field but `task` and `outcome` is optional."""

    task: str | None  # task id: the pairing key when there is no check pair key
    arm: str | None = None  # "base", "cand" or a label; paired() takes the arms by position, so this is a note
    outcome: bool | float | None = None  # accepted (bool) under an acceptance rule, or the raw score; None: unscored
    usd: float | None = None  # the run's dollars; None is unknown, never zero
    tokens: int | None = None  # the total over all streams
    harness: str | None = None  # the harness record's digest, "sha256:<hex>"
    run: str | None = None  # the source run's id, for the pairs list
    failed: bool = False  # the run itself failed (no deliverable)
    pair: str | None = None  # the check's pair key
    started_at: str | None = None
    token_streams: dict | None = field(default=None, hash=False)  # a row's four-stream cost.tokens, as given
    experiment: str | None = None  # the pair key's namespace: a check id, a harness2 experiment
    base_commit: str | None = None  # the commit the task starts from, when known
    scale: str | None = None  # the selected score's scale as written (linear, log, fraction); None: not stated
    better: str | None = None  # the selected score's direction as stated (higher, lower); None: not stated
    source: str | None = None  # the harness-runs row the run came from (its row id), when it came from one
    # a flow run's judge warnings on its score reading, as the outcome reader gives them: `unranged:<judge>` and
    # `outside-range:<judge>` per judge left out, `unattributed:<signal id>` per score that names no judge,
    # `nonfinite:<judge>` per judge with a score no float holds, `nonnumeric:<judge>` per judge with a score that is
    # not a number, and the reason it has no unpooled estimate (`unfitted:<name>`, `too-many-judges:<n>`, or
    # `rule:<reason>` when the resolver refuses the run's stored rule); then, for any run document, `unreadable:signals`
    # when its `run.signals` is not a list, read as no signals; a case carries each of its runs' warnings
    notes: tuple[str, ...] = field(default=(), compare=False)


@dataclass
class Comparison:
    """The answer. Intervals are {mean, median, lo, hi, bands {"80", "95"}}, lo and hi the 80% range."""

    rule: str
    kind: str  # binary | score
    objective: str  # cpar | gain
    floor: float
    confidence: float
    n_pairs: int
    gain: dict | None  # candidate minus base: chance of acceptance (0 to 1), or score units (positive is better)
    p_better: float | None  # P(the objective's improvement > floor)
    cost_base: dict | None  # USD per run
    cost_cand: dict | None
    cpar_base: dict | None  # USD per accepted result
    cpar_cand: dict | None
    verdict: str  # adopt | reject | more
    next_pair_value_usd: float | None
    reasons: list[str] = field(default_factory=list)
    improvement: dict | None = None  # the objective's improvement: 1 - cpar_cand / cpar_base, or the gain
    cost_ratio: dict | None = None  # cost_cand / cost_base per run
    pair_price_usd: float | None = None  # the expected dollars of one more pair (both runs)
    payback_runs: float | None = None  # pair price over the next pair's value per future run
    horizon_runs: float = M.HORIZON_RUNS
    budget_usd: float | None = None
    spent_usd: float | None = None
    counts: dict = field(default_factory=dict)
    pairs: list[dict] = field(default_factory=list)  # [{"key", "base", "cand"}] run ids
    adopt_threshold: float | None = None  # adopt at p_better >= this (calibration.threshold)
    max_pairs: int | None = None  # the cap the threshold is calibrated for
    bound: dict | None = None  # the false adopt bound it carries, or None when none is stated
    stop: str | None = None  # why the check stops: decided (adopt or reject on P(better)), cap, budget or value
    #                          (value only with value_stop; both keep the base, as verdict reject); None while
    #                          the verdict is more
    decided: bool = False  # P(better) decided (stop decided); a cap, budget or value stop keeps the base undecided
    min_pairs: int = M.MIN_PAIRS_VALUE  # with value_stop, scored pairs before the next pair's value may stop the check
    value_stop: bool = False  # the next pair's value stops the check; off (the default) it is priced and shown only
    outcomes_only: bool = False  # a cost is unknown, so the answer is on the outcomes alone (the gain, no lookahead)
    value: dict | None = None  # the next pairs' value and its plan (`compare.value.PairValue.to_dict`), or None
    pair_price: float | None = None  # the price per pair given for the value (0 on a subscription), or None: its cost
    p_cheaper: float | None = None  # P(the candidate's mean cost per run < the base's), from the joint cost draws;
    #                                 None when a cost is unknown (outcomes_only) or an arm has no cost range

    def to_dict(self) -> dict[str, Any]:
        out = {"schema": SCHEMA}
        out.update({k: getattr(self, k) for k in self.__dataclass_fields__})
        return out


# ---------------------------------------------------------------- rules
def score_rule(rule: Any) -> tuple[str, bool] | None:
    """(score name, lower is better) for `score:NAME` or `score:NAME:lower|higher`; None for any other rule."""
    if not (isinstance(rule, str) and rule.startswith("score:")):
        return None
    name, _, way = rule[len("score:"):].partition(":")
    if not name or way not in ("", "higher", "lower"):
        raise ValueError(f"rule {rule!r}: score:NAME, score:NAME:lower or score:NAME:higher")
    return name, way == "lower"


def resolve_rule(rule: Any, config: Any = None):
    """An AcceptanceRule from a name, short form, stored dict or rule; None for `accept` (each run's own) and
    for a score rule."""
    from ..belief.rules import REVIEW_RULE, stored_rule
    from ..store.config import parse_rule
    from ..types import AcceptanceRule

    if isinstance(rule, AcceptanceRule):
        return rule
    if isinstance(rule, dict):
        return stored_rule({"run": {"acceptance_rule": rule}})
    if not isinstance(rule, str) or not rule:
        raise ValueError("rule: accept, a rule name or short form such as tests or perf>=2400, or score:NAME")
    if rule == ACCEPT or score_rule(rule) is not None:
        return None
    if rule == "review":
        return REVIEW_RULE
    return config.rule(rule) if config is not None else parse_rule(rule)


def rule_label(rule: Any) -> str:
    name = getattr(rule, "name", None)
    if name:
        return str(name)
    if isinstance(rule, dict):
        return str(rule.get("name") or "rule")
    return str(rule)


def check_floor(floor: Any, objective: str, score: bool, *, scale: str | None = None) -> None:
    """The floor is the smallest improvement that counts: 0 or more, and under the most the objective can
    move, which is 1 for the cut in cost per accepted result, for the gain in the chance of acceptance and for
    a score on the fraction scale. Any other score is in its own units."""
    if not isinstance(floor, (int, float)) or isinstance(floor, bool) or not math.isfinite(floor) or floor < 0:
        raise ValueError(f"floor {floor!r}: the smallest improvement that counts is a number, 0 or more")
    what = ("the cut in cost per accepted result (1 - candidate over base)" if objective == "cpar" and not score
            else "the gain in the chance of acceptance" if not score
            else "a score on the fraction scale" if scale == "fraction" else None)
    if what is not None and floor >= 1:
        raise ValueError(f"floor {floor:g}: {what} is under 1, so the floor is 0 or more and under 1")


# ---------------------------------------------------------------- observations
def _failed(doc: dict) -> bool:
    statuses = [str(a.get("status") or "") for a in doc.get("attempts") or [] if isinstance(a, dict)]
    return bool(statuses) and not any(s in DONE_STATUSES for s in statuses) and any(s in FAILED_STATUSES for s in statuses)


def _number(v: Any) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def last_score_signal(doc: dict, name: str) -> dict | None:
    """The score signal NAME that a score rule reads from an OCP run document, the one the outcome reader
    keeps: the last with a finite value by `observed_at`, ties and missing times in document order. A null
    or nonfinite value is passed over. The value and the scale both come from this one signal; None when
    the run has no such score."""
    from ..belief.outcome import _last, signal_list

    signals = [s for s in signal_list(doc.get("run") or {})
               if isinstance(s, dict) and s.get("kind") == "score" and s.get("name") == name
               and _number(s.get("value")) is not None]
    return _last(signals)


def _last_score(doc: dict, name: str) -> float | None:
    sig = last_score_signal(doc, name)
    return None if sig is None else _number(sig.get("value"))


def _one_scale(base: list[Observation], cand: list[Observation]) -> None:
    """Scores on different scales have no common difference: refuse a mix among the scored runs. A score
    that states no scale is linear, the default of both OCP and harness-runs; nothing is converted."""
    seen: dict[str, list[int]] = {}
    for i, runs in enumerate((base, cand)):
        for o in runs:
            if o.outcome is not None:
                seen.setdefault(o.scale or "linear", [0, 0])[i] += 1
    if len(seen) > 1:
        parts = "; ".join(f"{s}: {arm_runs(*n)}" for s, n in sorted(seen.items()))
        raise ValueError(f"the scored runs mix score scales ({parts}); compare runs on one scale (a score "
                         f"that states no scale is linear)")


def _way(better: Any, name: str) -> str | None:
    if better is None:
        return None
    if better not in ("higher", "lower"):
        raise ValueError(f"score {name!r}: better is higher or lower, not {better!r}")
    return better


def _one_direction(base: list[Observation], cand: list[Observation], rule: str) -> None:
    """A score's stated direction is the same on every scored run and agrees with the rule's: refused, never
    flipped, as `_one_scale`. A run that states no direction (`run record --score`) takes the rule's."""
    name, lower = score_rule(rule)
    seen: dict[str, list[int]] = {}
    for i, runs in enumerate((base, cand)):
        for o in runs:
            if o.outcome is not None and o.better is not None:
                seen.setdefault(o.better, [0, 0])[i] += 1
    if len(seen) > 1:
        parts = "; ".join(f"{w}: {arm_runs(*n)}" for w, n in sorted(seen.items()))
        raise ValueError(f"the scored runs disagree on which way score {name} is better ({parts}); compare runs "
                         f"whose scores agree on it")
    if seen:
        (way,) = seen
        if (way == "lower") != lower:
            raise ValueError(f"score {name!r}: the runs say {way} is better and the rule {rule} says "
                             f"{'lower' if lower else 'higher'}; use the rule score:{name}:{way}")


def _is_doc(x: Any) -> bool:
    return isinstance(x, dict) and isinstance(x.get("run"), dict)


def _is_flow(x: Any) -> bool:
    return _is_doc(x) and isinstance(x["run"].get("flow"), dict)


def _flow_quality(*sides: list[Any]) -> dict:
    """Run id to the unpooled estimate the judges give each flow run among `sides`, from one fit over all of
    them: `flows.judges.current_quality` on every run document, which admits them first and then fits the flow
    runs. A flow run whose `run.signals` list holds members that are not objects goes in as a copy without them
    (`_object_members`), so it is fitted as the plan's fit reads it. {} with no flow run, and then nothing is
    called."""
    docs = [_object_members(x) for side in sides for x in side if _is_doc(x)]
    if not any(_is_flow(x) for x in docs):
        return {}
    from ..flows import judges

    return judges.current_quality(docs)


def _object_members(doc: dict) -> dict:
    """`doc` itself, unless it is a flow run whose `run.signals` list holds a member that is not an object: then a
    copy whose list keeps only the object members, in order, as the plan's fit reads them. Any other document, a
    run that is not a flow run included, goes in as it is; `doc` is never changed."""
    if not _is_flow(doc):
        return doc
    signals = doc["run"].get("signals")
    if not isinstance(signals, list) or all(isinstance(s, dict) for s in signals):
        return doc
    return {**doc, "run": {**doc["run"], "signals": [s for s in signals if isinstance(s, dict)]}}


def _flow_reading(doc: dict, name: str, quality: dict | None):
    """(the quality entry, the unpooled value or None, the judge warnings, the direction) for a flow run that a
    judge scored under `name`, its own rule's score name; None for any other run, which reads as before.

    The entry is `quality.get(run id, (None, None))`, as given (a refused fit's entry keeps its reason), and
    with no map the one run is fitted alone. A missing entry, no unpooled value or no usable reading is no
    score: the reading never falls back on a judge's raw score. The warnings are the reader's reasons for the
    judge scores (`flows.judges.Judged.reasons`), then the reason for no value when there is none.

    A run whose stored rule the resolver refuses has no rule to name its score, so it is read by `name` alone:
    judged under it, it has no score and no direction, its warnings the judge reasons then `rule:<the
    resolver's reason>` (`rule:unreadable` for a malformed rule the resolver gives no reason for), and the map
    is not read."""
    from ..flows import judges

    rule, refused = _run_rule(doc)
    own = None if rule is None else rule.score
    if refused is None and (own is None or own.name != name):
        return None
    judged = judges.judged(doc, name)
    if not any(judged):  # judged under `name` when any of its fields is not empty
        return None
    if refused is not None:
        return (None, None), None, (*judged.reasons, refused), None
    run_id = doc["run"].get("id")
    entry = (_flow_quality([doc]) if quality is None else quality).get(run_id, (None, None))
    value = _number(entry[0]) if judged.usable else None
    notes = list(judged.reasons)
    if value is None:
        notes.append(getattr(entry, "reason", None) or f"unfitted:{name}")
    return entry, value, tuple(notes), own.better  # the reader's reasons, in its order


def _run_rule(doc: dict) -> tuple[Any, str | None]:
    """(the run's rule by the resolver, None), or (None, `rule:<reason>`) when the resolver refuses its stored
    rule: the resolver's named refusal (`belief.design.Unusable`), else `rule:unreadable` for a malformed rule it
    gives no reason for (the fit's word for such a run). Only the resolver's call is guarded."""
    from ..belief.design import Unusable
    from ..belief.rules import resolve_rule as run_rule

    try:
        return run_rule(doc), None
    except Unusable as exc:  # the resolver's named refusal
        return None, f"rule:{exc}"
    except (TypeError, ValueError):
        return None, "rule:unreadable"


def _own(base_runs: Iterable[Any], cand_runs: Iterable[Any],
         refused: dict[str, list[int]] | None = None) -> dict[str, tuple[Any, list[int]]]:
    """{rule: (rule, [base runs, candidate runs])}: the rule each OCP run document is judged by, by the resolver
    `runs` and `recommend` use (`belief.rules.resolve_rule`), keyed by its full content as sorted JSON, so two
    rules of one name that differ are two rules. Harness-runs rows and Observations carry none. A stored rule
    the resolver refuses raises, unless `refused` is given: then the run is left out and counted there under
    its reason (`_run_rule`), `{reason: [base runs, candidate runs]}`."""
    from ..belief.rules import resolve_rule as run_rule

    seen: dict[str, tuple[Any, list[int]]] = {}
    for i, runs in enumerate((base_runs, cand_runs)):
        for x in runs:
            if _is_doc(x):
                if refused is None:
                    r = run_rule(x)
                else:
                    r, why = _run_rule(x)
                    if r is None:
                        refused.setdefault(why, [0, 0])[i] += 1
                        continue
                seen.setdefault(json.dumps(r.to_dict(), sort_keys=True, default=str), (r, [0, 0]))[1][i] += 1
    return seen


def _refused_rules(refused: dict[str, list[int]]) -> list[str]:
    """One entry per reason in `refused` (`_own`), for a list of the rules that score the runs."""
    out = []
    for why, (nb, nc) in sorted(refused.items()):
        n = nb + nc
        out.append(f"none for {n} run{'s' if n != 1 else ''} whose stored rule is refused: {why}")
    return out


def own_rules(base_runs: Iterable[Any], cand_runs: Iterable[Any]) -> dict[str, list[int]]:
    """{rule name: [base runs, candidate runs]}, of `_own`."""
    seen: dict[str, list[int]] = {}
    for r, n in _own(base_runs, cand_runs).values():
        tally = seen.setdefault(str(r.name), [0, 0])
        tally[0] += n[0]
        tally[1] += n[1]
    return seen


def _rule_what(rule: Any, detail: int = 0) -> str:
    """A run's own rule by its name and what it requires; `detail` 1 adds its exclusions and window, 2 its
    definition, to tell apart two rules of one name."""
    from ..belief.rules import is_review_rule

    what = [str(rule.name)]
    if is_review_rule(rule):
        what.append("the review reading")
    else:
        what.append(f"requires {' and '.join(rule.requires)}" if rule.requires else "requires no verdict")
        if rule.score is not None:
            sc = rule.score
            what.append(f"{sc.name} {'<=' if sc.better == 'lower' else '>='} {sc.target:g}")
    if detail >= 1:
        what.append(f"excludes {' and '.join(rule.excludes_events) or 'no event'} within {rule.window_days} days")
    if detail >= 2:
        what.append(f"defined as {rule.definition!r}")
    return ", ".join(what)


def _one_rule(base_runs: list[Any], cand_runs: list[Any], config: Any = None) -> None:
    """Under `accept`, every run is judged by the same rule; arms judged by different rules do not compare,
    nor do two different rules of one name."""
    rules = list(_own(base_runs, cand_runs).values())
    if len(rules) < 2:
        return
    seen = own_rules(base_runs, cand_runs)
    if len(seen) == len(rules):
        parts = "; ".join(f"{r}: {arm_runs(*n)}" for r, n in sorted(seen.items()))
        raise ValueError(f"the runs are judged by different rules ({parts}); compare them under one rule: "
                         + " or ".join(f"--rule {r}" for r in sorted(seen)))
    for detail in range(3):
        whats = [_rule_what(r, detail) for r, _ in rules]
        if len(set(whats)) == len(whats):
            break
    alike = sorted(name for name in seen if sum(str(r.name) == name for r, _ in rules) > 1)
    named = f" named {alike[0]}" if len(seen) == 1 else f", more than one named {' or '.join(alike)}"
    parts = "; ".join(f"{w}: {arm_runs(*n)}" for w, (_, n) in sorted(zip(whats, rules), key=lambda t: t[0]))
    there = ", ".join(r for r in rule_choices(base_runs, cand_runs, config) if r != ACCEPT)
    raise ValueError(f"the runs are judged by {len(rules)} different rules{named} ({parts}); compare them under "
                     f"one rule: --rule with one of {there}")


def _names(runs: Iterable[Any]) -> tuple[list[str], dict[str, str | None]]:
    """(verdict names, {score name: direction}) on the given OCP documents and harness-runs rows, by the
    signal the score reader selects (`last_score_signal`, `_row_score`), never an earlier one. A score's
    direction is higher, lower, None when no selected signal states one, mixed when they disagree, or invalid
    when one states neither; no score rule reads a mixed or invalid score."""
    from ..belief.outcome import signal_list

    verdicts: list[str] = []
    ways: dict[str, set[str | None]] = {}
    for x in runs:
        if _is_doc(x):
            for s in signal_list(x["run"]):
                if not isinstance(s, dict) or not isinstance(s.get("name"), str):
                    continue
                if s.get("kind") == "verdict" and s["name"] not in verdicts:
                    verdicts.append(s["name"])
                elif s.get("kind") == "score":
                    sig = last_score_signal(x, s["name"])
                    if sig is not None:
                        way = _text(sig.get("better"))
                        ways.setdefault(s["name"], set()).add(way if way in (None, "higher", "lower") else "invalid")
        elif isinstance(x, dict) and x.get("schema") == HARNESS_RUNS_SCHEMA:
            out = x.get("outcome") if isinstance(x.get("outcome"), dict) else {}
            if "accepted" in out and "accepted" not in verdicts:
                verdicts.append("accepted")
            named = set(out["scores"]) if isinstance(out.get("scores"), dict) else set()
            if "score" in out:
                named.add(_text(out.get("name")) or "judge")
            for name in sorted(str(n) for n in named):
                try:
                    value, way = _row_score(out, name)
                except ValueError:
                    value, way = _number(out.get("score")), "invalid"
                if value is not None:
                    ways.setdefault(name, set()).add(way)
    scores = {n: ("invalid" if "invalid" in w else "mixed" if len(w - {None}) > 1 else next(iter(w - {None}), None))
              for n, w in ways.items()}
    return verdicts, scores


def rule_choices(base_runs: Iterable[Any], cand_runs: Iterable[Any], config: Any = None) -> list[str]:
    """The rule spellings that apply to these runs: accept, the built-in tests and review, the configured
    rules, each verdict name on the runs (a short form), and score:NAME[:lower] for each score on them whose
    selected signals agree on a direction."""
    runs = list(base_runs) + list(cand_runs)
    verdicts, scores = _names(runs)
    out = [ACCEPT, "tests", "review"] + (sorted(config.rules()) if config is not None else [])
    out += [("merged" if v == "merge" else v) for v in verdicts]
    out += [f"score:{n}" + (":lower" if way == "lower" else "") for n, way in sorted(scores.items())
            if way not in ("mixed", "invalid")]
    return list(dict.fromkeys(out))


def _rules_that_score(runs: list[Any], config: Any = None) -> list[str]:
    """The acceptance rules of `rule_choices` under which at least one of `runs` is scored, one name per rule:
    `accept` is the runs' own rule, so it is named once, by the spelling that reads as that rule."""
    own = [r for r, _ in _own(runs, []).values()]
    own_rule = own[0] if len(own) == 1 else None
    quality = _flow_quality(runs)  # one fit for every rule
    found = []
    for r in rule_choices(runs, [], config):
        if score_rule(r) is not None:
            continue
        try:
            if r == ACCEPT:
                _one_rule(runs, [], config)
            if any(o.outcome is not None for o in _observations(runs, r, None, config, costs=False,
                                                                 quality=quality)):
                found.append(r)
        except (TypeError, ValueError):
            continue
    if ACCEPT in found and not any(_is_doc(x) for x in runs):  # a row's accepted is read by every such rule
        others = [r for r in found if r != ACCEPT]
        return [f"accept (each row's accepted; {', '.join(others)} read it the same)" if others else ACCEPT]
    alias = None
    if own_rule is not None and ACCEPT in found:
        alias = next((r for r in found if r != ACCEPT and _reads_as(r, own_rule, config)), None)
    return [f"{alias} (the runs' own rule, also accept)" if r == ACCEPT and alias else r for r in found if r != alias]


def check_rule(rule: Any, base_runs: Iterable[Any], cand_runs: Iterable[Any], config: Any = None) -> None:
    """Refuse a rule these runs cannot be read under: a score name no run has, or a rule that is neither
    built in nor configured and names a verdict or score no run has. The message names what is there."""
    from ..store.config import ConfigError

    runs = list(base_runs) + list(cand_runs)
    verdicts, scores = _names(runs)
    there = (f"the rules that score these runs: {', '.join(_rules_that_score(runs, config)) or 'none'}; "
             "score names present: "
             + (", ".join(f"{n} (its runs disagree on which way it is better)" if w == "mixed"
                          else f"{n} (a run says it is better neither higher nor lower)" if w == "invalid"
                          else f"{n} (--rule score:{n}{':lower' if w == 'lower' else ''})"
                          for n, w in sorted(scores.items())) or "none"))
    sr = score_rule(rule)
    if sr is not None:
        if sr[0] not in scores:
            raise ValueError(f"no selected run has a score named {sr[0]}; {there}")
        return
    if not isinstance(rule, str) or rule in (ACCEPT, "tests", "review"):
        return
    if config is not None and rule in config.rules():
        return
    try:
        parsed = resolve_rule(rule, config)
    except (ConfigError, ValueError) as exc:
        raise ValueError(f"rule {rule!r}: {exc}; {there}") from None
    missing = [f"verdict {v}" for v in parsed.requires if v not in verdicts]
    if parsed.score is not None and parsed.score.name not in scores:
        missing.append(f"score {parsed.score.name}")
    if missing:
        raise ValueError(f"rule {rule!r} is not a configured rule, and no selected run has its {' or '.join(missing)}; "
                         f"{there}")


def _harness_digest(ext: dict) -> str | None:
    for k in HARNESS_EXT_ALIASES:
        rec = ext.get(k)
        if isinstance(rec, dict) and isinstance(rec.get("digest"), str):
            return rec["digest"]
    return None


def _text(v: Any) -> str | None:
    return v if isinstance(v, str) and v else None


def _pair_ext(ext: dict) -> dict[str, str | None] | None:
    """`{pair, arm, experiment}` under `PAIR_EXT` (an object, or the pair id as a string), else None. A null
    `pair` is no pair key: the run pairs on its task within the experiment."""
    v = ext.get(PAIR_EXT)
    if isinstance(v, str) and v:
        return {"pair": v, "arm": None, "experiment": None}
    if isinstance(v, dict):
        return {k: _text(v.get(k)) for k in ("pair", "arm", "experiment")}
    return None


def _observe_ocp(doc: dict, rule: Any, now: datetime | None, config: Any, *,
                 quality: dict | None = None) -> Observation:
    """`quality` is the flow runs' unpooled estimate by run id (`_flow_quality`); None fits a flow run alone. A run
    whose `run.signals` is not a list is read as one with no signals and carries `unreadable:signals` last."""
    from ..belief.outcome import SIGNALS_NOT_LIST, unreadable_signals
    from ..belief.rules import evidence
    from ..belief.rules import resolve_rule as run_rule
    from ..store.runs import run_cost

    run = doc.get("run") or {}
    ext = run.get("ext") if isinstance(run.get("ext"), dict) else {}
    check = ext.get(CHECK_EXT) if isinstance(ext.get(CHECK_EXT), dict) else {}
    cost = run_cost(doc)
    failed = _failed(doc)
    labels = run.get("labels") if isinstance(run.get("labels"), dict) else {}
    # the pair key, first hit wins: PAIR_EXT, then a check record (experiment = the check id)
    key = _pair_ext(ext) or ({"pair": _text(check.get("pair")), "arm": _text(check.get("arm")),
                              "experiment": _text(check.get("check"))} if check else {})
    task = run.get("task") if isinstance(run.get("task"), dict) else {}
    slate = run.get("slate") if isinstance(run.get("slate"), dict) else {}
    adapted = ext.get(ADAPTER_EXT) if isinstance(ext.get(ADAPTER_EXT), dict) else {}
    common = dict(task=task.get("id"), arm=key.get("arm") or _text(labels.get("arm")), usd=cost.get("usd"),
                  tokens=cost.get("tokens") if cost.get("tokens_complete") else None, harness=_harness_digest(ext),
                  run=str(run.get("id")), failed=failed, pair=key.get("pair"), started_at=run.get("started_at"),
                  experiment=key.get("experiment"),
                  base_commit=_text(task.get("base_commit")) or _text(slate.get("base_commit")),
                  source=_text(adapted.get("row_id")))
    unread = ("unreadable:signals",) if unreadable_signals(doc) == SIGNALS_NOT_LIST else ()
    flow = isinstance(run.get("flow"), dict)
    sr = score_rule(rule)
    if sr is not None:
        reading = _flow_reading(doc, sr[0], quality) if flow else None
        if reading is not None:
            _, value, notes, way = reading
            return Observation(outcome=value, scale=None if value is None else "fraction",
                               better=None if value is None else _way(way, sr[0]), notes=notes + unread, **common)
        sig = last_score_signal(doc, sr[0])
        return Observation(outcome=None if sig is None else _number(sig.get("value")),
                           scale=None if sig is None else _text(sig.get("scale")),
                           better=None if sig is None else _way(sig.get("better"), sr[0]), notes=unread, **common)
    ar = run_rule(doc) if rule == ACCEPT else resolve_rule(rule, config)
    reading = _flow_reading(doc, ar.score.name, quality) if flow and ar.score is not None else None
    if reading is None:
        ev, notes = evidence(doc, ar, now=now or datetime.now().astimezone()), ()
    else:
        ev, notes = evidence(doc, ar, now=now or datetime.now().astimezone(), quality=reading[0]), reading[2]
    accepted = None if ev.z is None else bool(ev.z >= 0.5)
    if accepted is None and failed:
        accepted = False
    return Observation(outcome=accepted, notes=notes + unread, **common)


def _tokens(v: Any) -> int | None:
    """A total from the four-stream token object (a missing stream counts as 0), or a plain count."""
    if isinstance(v, dict):
        parts = [_number(v.get(k)) for k in ("input", "cache_read", "cache_write", "output")]
        return int(sum(p or 0.0 for p in parts)) if any(p is not None for p in parts) else None
    return int(v) if _number(v) is not None else None


def _row_score(out: dict, name: str) -> tuple[float | None, str | None]:
    """(the score NAME from a row's outcome, its direction): `score` when the outcome's `name` (default `judge`)
    is NAME, with its `better` (default higher), else `scores[NAME]`, which states no direction. A row may
    repeat its own score in `scores`, with the same value (`check_row`); the outcome's own is the one read, so
    the repeat never drops its direction. `_one_direction` refuses a direction that disagrees with the rule's,
    never flipping it."""
    if "score" in out and (out.get("name") or "judge") == name:
        return _number(out.get("score")), _way(out.get("better") or "higher", name)
    scores = out.get("scores") if isinstance(out.get("scores"), dict) else {}
    return _number(scores.get(name)), None


def _observe_harness_runs(rec: dict, rule: Any) -> Observation:
    """A `loopmath.harness-runs/0.1` row. Its `outcome` is null until scored, and a null score stays unscored.
    Under a score rule the outcome is the named score (`_row_score`); under an acceptance rule it is
    `outcome.accepted` when the row has a verdict, else unscored."""
    from ..harness_runs.rows import row_id, usd_of

    out = rec.get("outcome") if isinstance(rec.get("outcome"), dict) else {}
    cost = rec.get("cost") if isinstance(rec.get("cost"), dict) else {}
    ext = rec.get("ext") if isinstance(rec.get("ext"), dict) else {}
    gate = ext.get(GATE_EXT) if isinstance(ext.get(GATE_EXT), dict) else {}
    tool = rec.get("tool") if isinstance(rec.get("tool"), dict) else {}
    harness = rec.get("harness") if isinstance(rec.get("harness"), dict) else {}
    task = rec.get("task") if isinstance(rec.get("task"), dict) else {}
    failed = rec.get("status") == "failed" or rec.get("failed") is True
    sr = score_rule(rule)
    scale = better = None
    if sr is not None:
        value, better = _row_score(out, sr[0])
        if value is not None and (out.get("name") or "judge") == sr[0]:  # the outcome's scale is its score's
            scale = _text(out.get("scale"))
    else:
        value = out.get("accepted") if isinstance(out.get("accepted"), bool) else None
        if value is None and failed:  # a rollout that did not finish is not accepted, as for OCP runs
            value = False
    return Observation(task=rec.get("task_id"), arm=_text(rec.get("arm")) or _text(gate.get("arm")), outcome=value,
                       usd=usd_of(rec),  # the complete cost, or every stage's summed
                       tokens=_tokens(cost.get("tokens")),
                       token_streams=dict(cost["tokens"]) if isinstance(cost.get("tokens"), dict) else None,
                       harness=harness.get("digest") if isinstance(harness.get("digest"), str) else None,
                       run=rec.get("id") or rec.get("run_id") or tool.get("run_id") or gate.get("of_run_id"),
                       failed=failed, pair=_text(rec.get("pair")) or _text(gate.get("pair")),
                       started_at=rec.get("started_at"), experiment=_text(rec.get("experiment")),
                       base_commit=_text(task.get("base_commit")), scale=scale, better=better,
                       source=row_id(rec))


def _observe(x: Any, rule: Any, now: datetime | None, config: Any, *, quality: dict | None = None) -> Observation:
    if isinstance(x, Observation):
        return x
    if _is_doc(x):
        return _observe_ocp(x, rule, now, config, quality=quality)
    if isinstance(x, dict) and x.get("schema") == HARNESS_RUNS_SCHEMA:
        return _observe_harness_runs(x, rule)
    raise TypeError(f"each run is an OCP run document, a {HARNESS_RUNS_SCHEMA} record or an Observation")


# The token counts compare is given: an OCP attempt's, as run_cost reads them, and a row's cost.tokens, as _tokens does.
COST_TOKENS = ("input_tokens", "cached_input_tokens", "cache_creation_tokens", "output_tokens")
ROW_STREAMS = ("input", "cache_read", "cache_write", "output")


def _who(o: Observation) -> str:
    """The run a cost refusal names, as the pairing names it: the run, and the input row it came from."""
    if not o.source:
        return f"run {o.run}" if o.run else f"the {o.arm + ' ' if o.arm else ''}run of task {o.task}"
    return f"row {o.source}" if o.source == o.run else f"run {o.run or '?'} from row {o.source}"


def _given(x: Any) -> Iterable[tuple[str, Any, bool]]:
    """(field, value, is a dollar figure) for each dollar figure and token count the run gives compare."""
    if isinstance(x, Observation):
        yield "usd", x.usd, True
        yield "tokens", x.tokens, False
        for k in ROW_STREAMS:
            yield f"token_streams.{k}", (x.token_streams or {}).get(k), False
    elif _is_doc(x):
        for i, a in enumerate(x.get("attempts") or []):
            cost = a.get("cost") if isinstance(a, dict) and isinstance(a.get("cost"), dict) else {}
            yield f"attempts[{i}].cost.usd", cost.get("usd"), True
            for k in COST_TOKENS:
                yield f"attempts[{i}].cost.{k}", cost.get(k), False
    else:  # a row: its cost, and each stage's (a staged row's dollars are its stages' sum, `usd_of`)
        stages = x.get("stages") if isinstance(x.get("stages"), list) else []
        for at, cost in [("cost", x.get("cost"))] + [(f"stages[{i}].cost", s.get("cost")) for i, s in
                                                     enumerate(stages) if isinstance(s, dict)]:
            cost = cost if isinstance(cost, dict) else {}
            yield f"{at}.usd", cost.get("usd"), True
            tokens = cost.get("tokens")
            if isinstance(tokens, dict):
                for k in ROW_STREAMS:
                    yield f"{at}.tokens.{k}", tokens.get(k), False
            else:
                yield f"{at}.tokens", tokens, False


def _costs(x: Any, o: Observation) -> Observation:
    """`o`, read from the run `x`, once its costs are checked. A negative dollar cost, or a token count that is
    negative or not a whole number, is an input error: ValueError naming the run and the field. A NaN or
    infinite dollar cost is no dollar cost (None), as a harness-runs row reads it. 0 is a cost."""
    for name, v, usd in _given(x):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            continue  # not a number: no figure, as the readers take it
        if usd and math.isfinite(v) and v < 0:
            raise ValueError(f"{_who(o)}: {name} is {v!r}, a negative dollar cost; a dollar cost is 0 or more "
                             f"(0 for a free run), or left out when it is unknown")
        if not usd and not (math.isfinite(v) and v >= 0 and v == int(v)):
            raise ValueError(f"{_who(o)}: {name} is {v!r}; a token count is a whole number, 0 or more, or left "
                             f"out when it is unknown")
    if isinstance(o.usd, float) and not math.isfinite(o.usd):
        return replace(o, usd=None)
    return o


def observe(x: Any, rule: Any = ACCEPT, *, now: datetime | None = None, config: Any = None) -> Observation:
    """An `Observation` from an OCP run document, a harness-runs record or an `Observation` (returned as is).
    Under a score rule, a score whose stated direction disagrees with the rule's is refused. A negative dollar
    cost or token count is refused, and a NaN or infinite dollar cost is no dollar cost (`_costs`). A flow run
    the judges scored is fitted alone (see the module docstring)."""
    o = _costs(x, _observe(x, rule, now, config))
    if score_rule(rule) is not None and not isinstance(x, Observation):
        _one_direction([o], [], rule)
    return o


def _observations(runs: Iterable[Any], rule: Any, now: datetime | None, config: Any, *,
                  costs: bool = True, quality: dict | None = None) -> list[Observation]:
    """Each run read under `rule`, its costs checked (`_costs`) unless `costs` is False. `quality` is the flow
    runs' map (`_flow_quality`), one for both arms of a comparison; None fits these runs' flow runs once."""
    runs = list(runs)
    if quality is None:
        quality = _flow_quality(runs)
    out = []
    for r in runs:
        o = _observe(r, rule, now, config, quality=quality)
        out.append(_costs(r, o) if costs else o)
    score = score_rule(rule) is not None
    for o in out:
        if o.outcome is not None and (isinstance(o.outcome, bool) == score):
            raise TypeError(f"run {o.run or o.task}: a {'score' if score else 'acceptance'} rule needs "
                            f"{'a number' if score else 'True or False'} as the outcome, not {o.outcome!r}")
    return out


# ---------------------------------------------------------------- pairing
def _all_or_none(base: list[Observation], cand: list[Observation], field_: str, what: str) -> bool:
    """True when every run has `field_`, False when none does; a mix raises."""
    nb, nc = sum(1 for r in base if getattr(r, field_)), sum(1 for r in cand if getattr(r, field_))
    if 0 < nb + nc < len(base) + len(cand):
        raise ValueError(f"{what}s on {nb} of {counted(len(base), 'base run')} and {nc} of "
                         f"{counted(len(cand), 'candidate run')}: give "
                         f"every run {'a' if what[0] not in 'aeiou' else 'an'} {what}, or none")
    return nb + nc > 0


def _same_pair(key: str, b: Observation, c: Observation) -> None:
    if b.task != c.task:
        raise ValueError(f"{key} joins task {b.task!r} (base) with task {c.task!r} (candidate)")
    if b.base_commit and c.base_commit and b.base_commit != c.base_commit:
        raise ValueError(f"{key} joins base commit {b.base_commit} (base) with {c.base_commit} (candidate)")


def pair_up(base: list[Observation], cand: list[Observation]) -> tuple[list[tuple[str, Observation, Observation]], list[Observation], list[Observation]]:
    """(pairs as (key, base, cand), lone base runs, lone candidate runs).

    A pair is `(experiment, pair)`; a missing experiment is the null namespace. When every run carries a pair
    key, runs pair on it, one run per arm per key. When none does, runs pair on `(experiment, task)`, several
    runs on one task in start order. Both runs of a pair share the task, and the base commit when both carry
    one. A mix of runs with and without a pair key (or an experiment), a run id seen twice, or a mismatched
    pair raises `ValueError`: compare never guesses."""
    seen: dict[str, str] = {}
    for arm, rs in (("base", base), ("candidate", cand)):
        for r in rs:
            if r.run is None:
                continue
            if r.run in seen:
                where = "twice in the " + arm + " arm" if seen[r.run] == arm else "in both arms"
                raise ValueError(f"run {r.run} is given {where}; each run is evidence once")
            seen[r.run] = arm
    _all_or_none(base, cand, "experiment", "experiment")

    def space(r: Observation) -> str:
        return f"{r.experiment}/" if r.experiment else ""

    def named(r: Observation) -> str:  # the run, and the input row it came from
        if not r.source:
            return r.run or "?"
        return f"row {r.source}" if r.source == r.run else f"{r.run or '?'} from row {r.source}"

    if _all_or_none(base, cand, "pair", "pair key"):
        def by_pair(rs: list[Observation], arm: str) -> dict[str, Observation]:
            g: dict[str, Observation] = {}
            for r in rs:
                k = f"pair:{space(r)}{r.pair}"
                if k in g:
                    raise ValueError(f"{k}: two {arm} runs ({named(g[k])}, {named(r)}); a pair key holds one run per "
                                     f"arm: drop one of them, give each its own pair key, or put them in different "
                                     f"experiments")
                g[k] = r
            return g

        gb, gc = by_pair(base, "base"), by_pair(cand, "candidate")
        pairs = []
        for k in sorted(set(gb) & set(gc)):
            _same_pair(k, gb[k], gc[k])
            pairs.append((k, gb[k], gc[k]))
        return pairs, [gb[k] for k in sorted(set(gb) - set(gc))], [gc[k] for k in sorted(set(gc) - set(gb))]

    def groups(rs: list[Observation]) -> dict[str | None, list[Observation]]:
        g: dict[str | None, list[Observation]] = {}
        for r in rs:
            g.setdefault(f"task:{space(r)}{r.task}" if r.task else None, []).append(r)
        for v in g.values():
            v.sort(key=lambda r: (r.started_at or "", r.run or ""))
        return g

    gb, gc = groups(base), groups(cand)
    pairs, lone_b, lone_c = [], list(gb.pop(None, [])), list(gc.pop(None, []))
    for k in sorted(set(gb) | set(gc)):
        b, c = gb.get(k, []), gc.get(k, [])
        n = min(len(b), len(c))
        for i in range(n):
            _same_pair(k, b[i], c[i])
            pairs.append((k, b[i], c[i]))
        lone_b.extend(b[n:])
        lone_c.extend(c[n:])
    return pairs, lone_b, lone_c


# ---------------------------------------------------------------- the comparison
def paired(base_runs: Iterable[Any], cand_runs: Iterable[Any], *, rule: Any, budget_usd: float | None = None,
           objective: str | None = None, floor: float | None = None, confidence: float = M.CONFIDENCE,
           horizon_runs: float = M.HORIZON_RUNS, value_usd: float | None = None, spent_usd: float | None = None,
           seed: int = 0, now: datetime | None = None, config: Any = None, lookahead: bool = True,
           max_pairs: int | None = None, min_pairs: int | None = None, value_stop: bool = False,
           pair_price: float | None = None, continuation: Any = None,
           loss_margin: float | None = None) -> Comparison:
    """Compare the candidate arm with the base arm on paired tasks. See the module docstring and
    `compare/model.py` for the models, and `compare/calibration.py` for the adopt threshold.

    `max_pairs` is the cap on pairs the check will look at, fixed before the first look (default
    `calibration.DEFAULT_CAP`); the threshold is calibrated for a look after every pair up to it. Every pair
    counts toward the cap, scored or not, as in the calibration's simulations. The next pair's value and price
    are priced and shown at each look, and stop nothing: the check goes on to a decision, the cap or the
    budget. `value_stop=True` stops it (verdict reject, stop value) when the next pairs are certified not worth
    buying (`value.worth` False: every plan's net below 0 by more than two standard errors, or no look left can
    change the action; an unresolved value stops nothing), from `min_pairs` scored pairs on (default
    `model.MIN_PAIRS_VALUE`; 1 stops on value from the first scored pair). `spent_usd`
    defaults to the known dollars of all the runs given. `lookahead=False` skips the next pair's value
    (simulations of the stopping rule): an undecided answer is then `more` while the budget allows.

    The next pairs' value is `compare.value.pairs_value` on this comparison's posterior and plan (its
    threshold, the pairs left before the cap, the recorded dollars left in the budget, the horizon), in `value`
    and `next_pair_value_usd`; each simulated future spends the budget on its drawn pairs and stops where the
    procedure would. `pair_price` is the price of a pair it is compared with, 0 or more (0 for runs on a
    subscription, with no marginal dollars); None charges each simulated pair its drawn dollars, and states a
    pair's expected cost, `pair_price_usd`, which the budget uses in any case. `continuation` is the procedure
    that buys the next pairs, a
    `compare.value.Continuation`: None is this check's own (a look after every pair); the gate passes its looks
    and guards (`GatePolicy.continuation`), so its value is the gate's as it runs.

    With no scored pair there is no next pair's value; with nothing scored at all there is no answer either
    (P(better), the gain and the cost per accepted result are None, not the prior's), and the reasons name
    the rules that would score a pair. `stop` says why a check stops (see `Comparison`).

    An unknown cost is never a reason to reject. When a run has no dollar cost, or the cost model states no
    range for an arm, the answer is on the outcomes alone (`outcomes_only`): the objective is the gain, which
    needs no cost, and the next pair's value is off. A budget, or objective cpar asked for by name, needs every
    run's dollar cost, and refuses naming the runs without one.

    `loss_margin` (a score rule only, above 0, under 1 on the fraction scale, never with `floor`) lets the
    candidate count as better when it is worse by less than it: P(better) reads P(candidate minus base >
    -loss_margin), and the floor is -loss_margin. The calibration states no bound under a floor of 0, so the
    caller shows the error rate of its own rule. `p_cheaper` is P(the candidate's mean cost per run is under the
    base's), whatever the rule."""
    from . import calibration

    base_runs, cand_runs = list(base_runs), list(cand_runs)
    asked, floor_given = objective, floor is not None
    sr = score_rule(rule)
    score = sr is not None
    kind = "score" if score else "binary"
    objective = objective or ("gain" if score else "cpar")
    if objective not in ("cpar", "gain"):
        raise ValueError("objective: cpar or gain")
    min_pairs = M.MIN_PAIRS_VALUE if min_pairs is None else int(min_pairs)
    if min_pairs < 1:
        raise ValueError("min_pairs: at least 1")
    if score and objective == "cpar":
        raise ValueError("a score rule has no accepted result: use objective gain, or a target rule such as NAME>=X")
    if loss_margin is not None:
        if not score:
            raise ValueError("loss_margin is for a score rule: P(candidate minus base > -loss_margin)")
        if floor_given:
            raise ValueError("give floor or loss_margin, not both: loss_margin sets the floor to -loss_margin")
        if isinstance(loss_margin, bool) or not isinstance(loss_margin, (int, float)) \
                or not math.isfinite(loss_margin) or loss_margin <= 0:
            raise ValueError(f"loss_margin {loss_margin!r}: the score loss the candidate may have, a number above 0")
        floor = -float(loss_margin)
    else:
        if floor is None:
            floor = M.FLOOR_SCORE if score else (M.FLOOR_CPAR if objective == "cpar" else M.FLOOR_GAIN)
        check_floor(floor, objective, score)
    if not 0.5 < confidence < 1.0:
        raise ValueError("confidence: between 0.5 and 1")
    if max_pairs is not None and max_pairs < 1:
        raise ValueError("max_pairs: at least 1")
    if pair_price is not None and (isinstance(pair_price, bool) or not isinstance(pair_price, (int, float))
                                   or not math.isfinite(pair_price) or pair_price < 0):
        raise ValueError(f"pair_price: the price of one pair, a number 0 or more (got {pair_price!r}); 0 for runs on "
                         "a subscription")
    if continuation is not None and not isinstance(continuation, V.Continuation):
        raise ValueError(f"continuation: a compare.value.Continuation or None (got {continuation!r})")
    if not score:
        resolve_rule(rule, config)  # a bad rule fails here, before any run is read
    if rule == ACCEPT:
        _one_rule(base_runs, cand_runs, config)
    quality = _flow_quality(base_runs, cand_runs)  # one fit of the judges for both arms
    base = _observations(base_runs, rule, now, config, quality=quality)
    cand = _observations(cand_runs, rule, now, config, quality=quality)
    if score:
        _one_scale(base, cand)
        _one_direction(base, cand, rule)
        if {o.scale for o in base + cand if o.outcome is not None} == {"fraction"}:
            if loss_margin is None:
                check_floor(floor, objective, score, scale="fraction")
            elif loss_margin >= 1:
                raise ValueError(f"loss_margin {loss_margin:g}: a fraction score moves by less than 1")
    pairs, lone_b, lone_c = pair_up(base, cand)
    reasons: list[str] = []

    data = M.Data(kind=kind)
    cells = np.zeros(4)
    n_pairs = both_unscored = 0
    unscored = {"base": 0, "cand": 0}
    lone = {"base": [0, 0], "cand": [0, 0]}
    scored_values: list[float] = []
    sign = -1.0 if score and sr[1] else 1.0

    def outcome(r: Observation):
        return None if r.outcome is None else (sign * float(r.outcome) if score else r.outcome)

    for _, b, c in pairs:
        ob, oc = outcome(b), outcome(c)
        if ob is not None and oc is not None:
            n_pairs += 1
            if score:
                data.diffs.append(float(oc) - float(ob))
                scored_values += [float(ob), float(oc)]
            else:
                cells[0 if (oc and ob) else 1 if oc else 2 if ob else 3] += 1
            continue
        both_unscored += ob is None and oc is None
        for arm, o in (("base", ob), ("cand", oc)):
            if o is None:
                unscored[arm] += 1
            elif not score:
                lone[arm][0 if o else 1] += 1
    for arm, rs in (("base", lone_b), ("cand", lone_c)):
        for r in rs:
            o = outcome(r)
            if o is None:
                unscored[arm] += 1
            elif not score:
                lone[arm][0 if o else 1] += 1
    data.cells = cells
    data.lone = {k: (v[0], v[1]) for k, v in lone.items()}
    data.scale = M.score_scale(scored_values)

    zeros, costs = {"base": 0, "cand": 0}, {"base": 0, "cand": 0}  # per arm: runs at $0, runs with a cost

    def logc(r: Observation, arm: str) -> float | None:
        if r.usd is None or not math.isfinite(r.usd) or r.usd < 0:
            return None
        zeros[arm] += r.usd == 0
        costs[arm] += 1
        return math.log(max(r.usd, ZERO_USD))

    for _, b, c in pairs:
        xb, xc = logc(b, "base"), logc(c, "cand")
        if xb is not None and xc is not None:
            data.cost_pairs.append((xb, xc))
        else:
            for arm, x in (("base", xb), ("cand", xc)):
                if x is not None:
                    data.cost_lone[arm].append(x)
    for arm, rs in (("base", lone_b), ("cand", lone_c)):
        for r in rs:
            x = logc(r, arm)
            if x is not None:
                data.cost_lone[arm].append(x)
    data.cost_zero = {arm: (zeros[arm], costs[arm]) for arm in zeros}
    zero, costed = sum(zeros.values()), sum(costs.values())
    no_cost = {arm: sum(r.usd is None for r in rs) for arm, rs in (("base", base), ("cand", cand))}
    if spent_usd is None:
        spent_usd = round(sum(r.usd for r in base + cand if r.usd is not None), 6)

    rng = np.random.default_rng(seed)
    d = M.draws(data, objective, rng)
    unpriced = [r for r in base + cand if r.usd is None]
    no_range = [w for w, rs, c in (("base", base, d.cost_base), ("candidate", cand, d.cost_cand)) if rs and c is None]
    alone = None  # why the cost is unknown, when it is
    if unpriced or no_range:
        alone = (f"{len(unpriced)} of {len(base) + len(cand)} runs {_has(unpriced)} no dollar cost" if unpriced
                 else f"the cost model states no cost range for the {' and '.join(no_range)}")
        named = f" ({_named(unpriced)})" if unpriced else ""
        if unpriced and budget_usd is not None:
            raise ValueError(f"budget_usd needs every run's dollar cost, and {alone}{named}; record their costs, "
                             f"or compare without a budget")
        if asked == "cpar":
            raise ValueError(f"objective cpar, the cost per accepted result, needs every run's cost, and {alone}"
                             f"{named}; use objective gain, or record the costs first")
        lookahead = False
        if objective == "cpar":  # the default under an acceptance rule: the gain needs no cost
            objective = "gain"
            floor = floor if floor_given else M.FLOOR_GAIN
            check_floor(floor, objective, score)
            rng = np.random.default_rng(seed)  # the same draws as objective gain asked for by name
            d = M.draws(data, objective, rng)

    mode = "score" if score else objective
    looks = len(pairs)  # the calibration counts every pair as a look toward the cap, scored or not
    cal = calibration.threshold(mode, confidence=confidence, floor=floor, cap=max_pairs, n_pairs=looks)
    n_lone = sum(sum(v) for v in lone.values())
    bound_pairs = None if cal["bound"] is None else n_lone  # the scored pairs from which the bound holds
    if cal["bound"] is not None and n_lone > n_pairs:  # the verdict is unchanged; only the claim goes
        cal = dict(cal, bound=None, why=f"no false adopt bound is stated: {n_lone} scored {'run has' if n_lone == 1 else 'runs have'} no scored "
                                        f"partner against {counted(n_pairs, 'scored pair')}, and the calibrated families have "
                                        f"at most about one such run per pair")
    st = M.Settings(objective=objective, floor=floor, confidence=confidence, threshold=cal["threshold"],
                    horizon_runs=horizon_runs, value_usd=value_usd)
    informed = n_pairs > 0 or n_lone > 0  # else every number but the costs is the prior's
    pb = M.p_better(data, d, floor) if informed else None

    counts = {"base_runs": len(base), "cand_runs": len(cand), "pairs_scored": n_pairs, "pairs": len(pairs),
              "unscored": unscored, "lone_scored": {k: sum(v) for k, v in lone.items()},
              "lone_runs": {"base": len(lone_b), "cand": len(lone_c)}, "no_cost": no_cost,
              "cost_pairs": len(data.cost_pairs),
              "failed": {"base": sum(r.failed for r in base), "cand": sum(r.failed for r in cand)}}
    if not score:
        counts["cells"] = {name: int(v) for name, v in zip(M.CELLS, cells)}
    if d.post.ess:
        counts["effective_draws"] = dict(d.post.ess)
    one_unscored = len(pairs) - n_pairs - both_unscored
    def some(n: int) -> str:  # "1 of 3 pairs has ...; it is", "2 of 3 pairs have ...; they are"
        return f"{n} of {len(pairs)} pairs " + ("has {}; it is" if n == 1 else "have {}; they are")

    if one_unscored:
        reasons.append(some(one_unscored).format("one unscored run") + " left out of the paired gain"
                       + ("" if score else ", and the scored run counts for its own arm"))
    if both_unscored:
        reasons.append(some(both_unscored).format("both runs unscored") + " left out")
    reasons += _judge_warnings(base, cand)
    if lone_b or lone_c:
        reasons.append(f"{arm_runs(len(lone_b), len(lone_c), nonzero=True)} {_have(len(lone_b) + len(lone_c))} "
                       "no partner")
    if any(no_cost.values()):
        n = no_cost["base"] + no_cost["cand"]
        reasons.append(f"{arm_runs(no_cost['base'], no_cost['cand'], nonzero=True)} {_have(n)} no dollar cost; "
                       f"the cost ranges leave {'it' if n == 1 else 'them'} out")
    if zero:
        reasons.append(f"{counted(zero, 'run')} {'costs' if zero == 1 else 'cost'} $0; a $0 cost is counted as a "
                       "tiny positive amount" + ("; every recorded cost is $0, so the next pairs' value prices a pair "
                                                 "at $0" if zero == costed and pair_price is None else ""))
    if d.post.cost_refused:
        reasons.append(d.post.cost_refused)
    if alone:
        reasons.append(f"the cost is unknown ({alone}), so the answer is on the outcomes alone: the "
                       f"{'gain' if score else 'gain in the chance of acceptance'}, and nothing stops on the next "
                       f"pair's value; an unknown cost is never a reason to reject")
    if any(counts["failed"].values()):
        reasons.append(f"{arm_runs(counts['failed']['base'], counts['failed']['cand'], nonzero=True)} failed; "
                       f"a failed run counts as not accepted")
    cpar_b, cpar_c = (d.cpar_base, d.cpar_cand) if informed else (None, None)
    if not score:
        for arm, word, cpar in (("base", "base", cpar_b), ("cand", "candidate", cpar_c)):
            if data.successes(arm) == 0 and cpar is not None:  # with no cpar range, there is nothing to stand
                reasons.append(f"no {word} run is accepted yet, so its mean cost per accepted result does not "
                               f"exist; the median and ranges stand")
    if loss_margin is not None:
        reasons.append(f"the loss margin is {loss_margin:g}: the candidate counts as better when it is worse by "
                       f"less than that, so P(better) reads P(candidate minus base > {floor:g})")
    reasons.append(cal["why"])

    eb = float(np.mean(d.cost_base)) if d.cost_base is not None else None
    ec = float(np.mean(d.cost_cand)) if d.cost_cand is not None else None
    price = eb + ec if eb is not None and ec is not None else None
    budget_left = None if budget_usd is None else budget_usd - spent_usd
    value, payback, pv_out = None, None, None
    verdict = M.decide(pb, st)
    stop = None if verdict is None else "decided"
    thr = st.threshold
    unpaired = None
    if pairs and not n_pairs:
        scoring = _scoring_rules(base_runs, cand_runs, rule, now, config, quality=quality)
        own = sorted(own_rules(base_runs, cand_runs)) if rule == ACCEPT else []
        where = (f"under the rule {rule_label(rule)}" if rule != ACCEPT else
                 f"in mode accept, by the runs' rule {', '.join(own)}" if own else
                 "in mode accept, by each run's own rule")
        unpaired = (f"no pair is scored {where} ({len(pairs)} pair{'s' if len(pairs) != 1 else ''}, none with both "
                    f"runs scored)" + (f"; the rules that score them: {', '.join(scoring)}" if scoring
                                       else ", and no other rule scores one"))
    if verdict == "adopt":
        reasons.insert(0, f"P(better by more than the floor) is {pb:.3f}, at or above the adopt threshold "
                          f"{thr:.3f}: adopt")
    elif verdict == "reject":
        reasons.insert(0, f"P(better by more than the floor) is {pb:.3f}, at or below {1 - confidence:.3f}: reject")
    else:
        if pb is None:
            reasons.insert(0, unpaired or "not enough scored and costed pairs for an answer yet")
        else:
            reasons.insert(0, f"P(better by more than the floor) is {pb:.3f}, between {1 - confidence:.3f} and the "
                              f"adopt threshold {thr:.3f}")
            if unpaired:
                reasons.insert(1, unpaired)
        if looks >= cal["cap"]:
            verdict, stop = "reject", "cap"
            reasons.append(f"the cap of {counted(cal['cap'], 'pair')} is reached before P(better) decides: keep "
                           f"the base, undecided (the adopt threshold holds its bound only up to the cap; to go on, "
                           f"run a longer check with a larger cap)")
        elif budget_left is not None and budget_left <= 0:  # spent, priced or not
            verdict, stop = "reject", "budget"
            reasons.append(f"the budget is spent ({spent_usd:.4f} of {budget_usd:.4f} USD): keep the base")
        elif budget_left is not None and price is not None and budget_left < price:
            verdict, stop = "reject", "budget"
            reasons.append(f"the budget left, {budget_left:.4f} USD, is under one pair's "
                           + (f"{price:.4f} USD" if n_pairs else "cost") + ": keep the base")
        elif not lookahead:
            verdict = "more"
            why = "the cost is unknown" if alone else "lookahead off"
            reasons.append(f"the next pair's value was not computed ({why})")
        elif not n_pairs:
            verdict = "more"
            reasons.append("no scored pair yet, so the next pair is not priced: run more pairs until the answer is "
                           "clear or the budget ends")
        else:
            # The futures run the cap and the budget as the procedure does: the pairs left before the cap, and the
            # recorded dollars left, which each future spends on its drawn pairs and checks at every look.
            plan = V.Plan(objective=objective, floor=floor, confidence=confidence, threshold=st.threshold,
                          horizon_runs=horizon_runs, value_usd=value_usd, pairs_left=cal["cap"] - looks,
                          price=pair_price, zero_cost=bool(zero) and zero == costed, pairs_scored=n_pairs,
                          bound_pairs=bound_pairs,
                          continuation=continuation if continuation is not None else V.Continuation(),
                          budget_left=budget_left)
            pv = V.pairs_value(data, d.post, plan, V.value_rng(seed))
            pv_out = pv.to_dict()
            value, vprice = pv.per_pair, pv.price
            if value is None or vprice is None:
                verdict = "more"
                reasons.append(f"the next pair's value is not stated ({pv.why or 'no costed runs yet'}): run more "
                               "pairs until the answer is clear or the budget ends")
            else:
                vs = f"{value:.4f} USD a pair over {horizon_runs:g} future runs{V.plan_text(pv)}"
                worth = (f"the next pair is worth {vs}, above its price of {V.price_text(pv, price)} by more than "
                         f"two standard errors" if pv.worth is True else
                         f"the next pair is worth {vs}, under its price of {V.price_text(pv, price)} by more than "
                         f"two standard errors" if pv.worth is False else
                         f"the next pair is worth {vs}, against its price of {V.price_text(pv, price)}: unresolved "
                         f"({pv.why})")
                if pv.worth is None:
                    verdict = "more"
                    reasons.append(f"{worth}; an unresolved value stops nothing: run another pair")
                elif not pv.worth and not value_stop:
                    verdict = "more"
                    reasons.append(f"{worth}; the value stop is off, so the check goes on to a decision, the cap "
                                   f"or the budget: run another pair")
                elif not pv.worth and n_pairs < min_pairs:
                    verdict = "more"
                    reasons.append(f"{worth}, but the value stop waits for {counted(min_pairs, 'scored pair')} "
                                   f"({n_pairs} so far): run another pair")
                elif not pv.worth:
                    verdict, stop = "reject", "value"
                    reasons.append(f"{worth}: keep the base")
                else:
                    verdict = "more"
                    reasons.append(f"{worth}: run another pair")
            if value and vprice is not None:
                payback = round(vprice / (value / horizon_runs), 3)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ratio = d.cost_cand / d.cost_base if d.cost_base is not None and d.cost_cand is not None else None
    p_cheaper = (None if ratio is None or alone is not None
                 else round(float(np.mean(d.cost_cand < d.cost_base)), 6))
    ok = d.mean_ok
    return Comparison(
        rule=rule_label(rule), kind=kind, objective=objective, floor=floor, confidence=confidence, n_pairs=n_pairs,
        gain=M.interval(d.gain, mean=ok.get("gain", False), value=d.gain_mean) if informed else None,
        p_better=None if pb is None else round(pb, 6),
        cost_base=M.interval(d.cost_base), cost_cand=M.interval(d.cost_cand),
        cpar_base=M.interval(cpar_b, mean=ok.get("cpar_base", False)),
        cpar_cand=M.interval(cpar_c, mean=ok.get("cpar_cand", False)), verdict=verdict,
        next_pair_value_usd=None if value is None else round(value, 6), reasons=reasons,
        improvement=M.interval(d.improvement, mean=ok.get("improvement", False),
                               value=d.gain_mean if score else None) if informed else None,
        cost_ratio=M.interval(ratio),
        pair_price_usd=None if price is None or not n_pairs else round(price, 6), payback_runs=payback, horizon_runs=horizon_runs,
        budget_usd=budget_usd, spent_usd=spent_usd, counts=counts,
        pairs=[{"key": k, "base": b.run, "cand": c.run} for k, b, c in pairs],
        adopt_threshold=round(thr, 6), max_pairs=cal["cap"], bound=cal["bound"], stop=stop,
        decided=stop == "decided", min_pairs=min_pairs, value_stop=bool(value_stop),
        outcomes_only=alone is not None, value=pv_out, pair_price=None if pair_price is None else float(pair_price),
        p_cheaper=p_cheaper)


def arm_runs(nb: int, nc: int, *, nonzero: bool = False) -> str:
    """'3 base and 1 candidate run', the noun agreeing with the nearer count; with nonzero, an arm with no runs is
    left out: '1 candidate run', '2 base runs and 1 candidate run'."""
    if not nonzero:
        return f"{nb} base and {counted(nc, 'candidate run')}"
    return " and ".join(counted(n, f"{arm} run") for n, arm in ((nb, "base"), (nc, "candidate")) if n)


def _have(n: int) -> str:
    return "has" if n == 1 else "have"


JUDGE_WARNINGS = {  # a judge warning's kind, and what it means for the run's score
    "unfitted": "no unpooled estimate from the judges fit",
    "too-many-judges": "more judges with readings than the judges fit takes",
    "rule": "the run's stored rule is refused, so no score is read from its judges",
}


def _judge_warnings(base: list[Observation], cand: list[Observation]) -> list[str]:
    """One line per judge warning on the runs (`Observation.notes`), with the runs per arm that carry it; a case
    counts each of its runs. A run read without an unranged judge, or one whose newest score lies outside its
    range, can still have a score from the others. A score no float holds, or one that is not a number, is no
    reading, so its judge is read from its other scores when it has any. The scores that name no judge share one
    line, counted per arm, since each has its own signal id. A run whose `run.signals` is not a list is read with
    no signals."""
    seen: dict[str, list[int]] = {}
    for i, runs in enumerate((base, cand)):
        for o in runs:
            for w in o.notes:
                seen.setdefault(w, [0, 0])[i] += 1
    anon = sorted(w for w in seen if w.startswith("unattributed:"))
    out = []
    for w, (nb, nc) in sorted(seen.items()):
        kind, _, what = w.partition(":")
        runs = arm_runs(nb, nc, nonzero=True)
        if kind == "unranged":
            out.append(f"{runs} read without judge {what}, whose linear score has no range: {w}")
        elif kind == "outside-range":
            out.append(f"{runs} read without judge {what}, whose newest score lies outside its range: {w}")
        elif kind == "nonfinite":
            out.append(f"{runs} read without the scores of judge {what} that are not finite as a float: {w}")
        elif kind == "nonnumeric":
            out.append(f"{runs} read without the scores of judge {what} that are not numbers: {w}")
        elif kind == "unreadable":
            out.append(f"{runs} read with no signals: run.signals is not a list: {w}")
        elif kind == "unattributed":
            if w == anon[0]:
                out.append(_unattributed_line(anon, seen))
        else:
            why = JUDGE_WARNINGS.get(kind)
            out.append(f"{runs} {'gets' if nb + nc == 1 else 'get'} no score from the judges: {w}"
                       + (f" ({why})" if why else ""))
    return out


def _unattributed_line(warnings: list[str], seen: dict[str, list[int]], most: int = 5) -> str:
    """The line for the judge scores that name no judge (`unattributed:<signal id>`), each warning one score."""
    nb, nc = (sum(seen[w][i] for w in warnings) for i in (0, 1))
    where = " and ".join(f"{n} in {arm} runs" for n, arm in ((nb, "base"), (nc, "candidate")) if n)
    named = ", ".join(warnings[:most]) + (f" and {len(warnings) - most} more" if len(warnings) > most else "")
    return (f"judge scores that name no judge are not read ({where}): {named}; record a judge's score with "
            "loopmath flow score")


def _has(xs: list[Any]) -> str:
    """The verb for "N of M runs ... no dollar cost"."""
    return "has" if len(xs) == 1 else "have"


def _named(obs: list[Observation], most: int = 5) -> str:
    ids = [o.run or o.task or "a run" for o in obs]
    return ", ".join(ids[:most]) + (f" and {len(ids) - most} more" if len(ids) > most else "")


def _reads_as(spelling: str, rule: Any, config: Any) -> bool:
    """Whether `--rule spelling` reads a run as `rule` does: the same rule but for its definition text."""
    try:
        other = resolve_rule(spelling, config)
    except (TypeError, ValueError, KeyError):  # an unknown name or a config error (ConfigError): not the same rule
        return False

    def bare(r):
        return {k: v for k, v in r.to_dict().items() if k != "definition"}

    return other is not None and bare(other) == bare(rule)


def _scoring_rules(base_runs: list[Any], cand_runs: list[Any], rule: Any, now: datetime | None,
                   config: Any, *, quality: dict | None = None) -> list[str]:
    """Each of `rule_choices` but `rule` under which at least one pair is scored, with its count, one name per
    rule: `accept` is the runs' own rule, so it is named once, by the spelling that reads as that rule.
    `quality` is the arms' flow run map (`_flow_quality`); None fits it once for every rule. Runs whose stored
    rule the resolver refuses are named last, by reason."""
    refused: dict[str, list[int]] = {}
    own = [r for r, _ in _own(base_runs, cand_runs, refused).values()]
    own_rule = own[0] if len(own) == 1 else None
    if quality is None:
        quality = _flow_quality(base_runs, cand_runs)
    found: list[tuple[str, int, int]] = []
    for r in rule_choices(base_runs, cand_runs, config):
        if r == rule:
            continue
        try:
            if r == ACCEPT:
                _one_rule(base_runs, cand_runs, config)
            b = _observations(base_runs, r, now, config, quality=quality)
            c = _observations(cand_runs, r, now, config, quality=quality)
            if score_rule(r) is not None:
                _one_scale(b, c)
                _one_direction(b, c, r)
            pairs = pair_up(b, c)[0]
        except (TypeError, ValueError):
            continue
        n = sum(1 for _, x, y in pairs if x.outcome is not None and y.outcome is not None)
        if n:
            found.append((r, n, len(pairs)))
    alias = None
    if own_rule is not None and any(r == ACCEPT for r, _, _ in found):
        alias = next((r for r, _, _ in found if r != ACCEPT and _reads_as(r, own_rule, config)), None)
    counts = {r: (n, total) for r, n, total in found}
    out = []
    for r, n, total in found:
        if r == alias:
            continue  # named in the place of `accept`
        if r == ACCEPT and alias is not None:
            n, total = counts[alias]
            out.append(f"{alias} ({n} of {total} pairs; the runs' own rule, also --rule accept)")
        elif r == ACCEPT:
            mark = f"; the runs' own rule {own_rule.name}" if own_rule is not None else ""
            out.append(f"accept ({n} of {total} pairs{mark})")
        else:
            out.append(f"{r} ({n} of {total} pairs)")
    return out + _refused_rules(refused)


__all__ = ["ACCEPT", "CHECK_EXT", "Comparison", "HARNESS_RUNS_SCHEMA", "Observation", "PAIR_EXT", "SCHEMA",
           "check_floor", "check_rule", "last_score_signal", "observe", "own_rules", "pair_up", "paired",
           "resolve_rule", "rule_choices", "score_rule"]
