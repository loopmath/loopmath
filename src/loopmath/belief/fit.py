"""Fit every head from the store and the prior bundle; write fits/<fit>/.

Spec 04 section 4. `fit()` reads finished OCP v0.3 runs (the store, the shipped bundle,
shared imports), builds the rows of every head, sets the level scales by empirical Bayes,
and writes `fits/<fit>.partial/{state.npz, meta.json, design.json}`, renamed to
`fits/<fit>/` when complete; `fits/latest` then points at it. A non-blocking `flock` on
`fits/.fit.lock` stops two fits running together (the store's fit trigger has its own job lock on
`fits/.lock`, so the two never wait on each other).
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import shlex
import shutil
import sys
import time
import tomllib
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, NamedTuple

import numpy as np
from scipy import sparse

from ..taskmodel import FeatureConfigError, FeatureSet
from ..types import AcceptanceRule, Evidence
from . import design as design_rows
from . import priors as prior_data
from .design import (DESIGN_VERSION, SEED_VERSION, Paid, Term, Unusable, cost_row, gate_row, parse_run, run_row,
                     structure, task_features, task_terms)
from .features import FeatureTally, add_horizon, drop_features, horizon_nodes, horizon_specs
from .block import leaf_split
from .forest import Forest, default_scale, fixed_sd, scale_group
from .pricing import PRICE_NODE, PRICE_PRIOR_SD, STREAMS, fit_offsets, price_term, rate_floors
from .gaussian import N_DRAWS, Factors, GaussianHead, HeadFit, LogisticHead, Prior
from .integrated import SUCCESS_HEAD_KEY, integrate_success, success_method
from .level import INTERCEPT_SD, USER_LEVEL, LevelSettings, level_settings, shipped
from .outcome import TIER_Q, unreadable_signals
from .state import SCORE_CLAMP, FitState, inverse_transform, transform  # noqa: F401  (re-exported)

FIT_LOCK = ".fit.lock"
KEEP_FITS = 5  # The newest fits kept, besides the ones a receipt or stored recommendation names
TASK_LEVELS = ("org", "type", "repo", "subtype", "task")
MIN_SCORE_RUNS = 3  # spec 04 section 2: a score head needs at least 3 measured runs
# `tokens` (log tokens) is 0.2.7's head: from 0.2.8 its rows are built for the seed key and the node index
# only, never fitted. `rate` (log usd - log tokens, the price per token) is fitted in its place (spec 04 section 2).
HEAD_KIND = {"cost": ("gaussian", "cost"), "tokens": ("gaussian", "cost"), "rate": ("gaussian", "cost"),
             "gate": ("logistic", "logit"), "success": ("logistic", "logit")}
KEY_ONLY = ("tokens",)  # heads whose rows the seed key and the node index read, and no fit
NOT_KEYED = ("rate",)  # heads the seed key leaves out, so 0.2.8 seeds every draw as 0.2.7 did


class FitBusy(RuntimeError):
    """Another fit holds the fit lock."""


class UnknownSource(ValueError):
    """`--without` named a source that matches no run; no fit was written."""


class NothingToFit(ValueError):
    """No head has a row, so no fit was written and `fits/latest` did not move."""


class UnknownFit(LookupError):
    """`--fit ID` named no complete fit in the store."""


def refit_command(home: Path | str) -> str:
    """The shell line that fits the store's own runs into `home/fits/` (what `loopmath fit` did in 0.4; no 0.5
    command writes there), run by the Python that runs this loopmath."""
    code = f"from loopmath.belief.fit import fit; fit({str(home)!r})"
    return f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"


FIXED_SOURCES = ("benchmark", "shared", "user")

SHIPPED_COPY = "shipped copy of a stored run"
RUN_NOT_OBJECT = "unreadable: run not an object"

REASON_NOTES = {
    "attempt without usable cost": "crashed or no usage reported",
    "attempt outside the workflow": "a model attempt at no piece of the run's workflow",
    "duplicate run id": "the same run found twice",
    SHIPPED_COPY: "this run ships with loopmath and is also in your store, so it counts once, as yours",
    "no configuration": "the run records no workflow and settings",
    "workflow ref not resolved": "a workflow this version does not know",
    "workflow has no pieces": "an empty workflow",
    "piece without a setting": "a piece with no harness, model or effort",
}


def reason_note(reason: str) -> str | None:
    """Plain words for a dropped reason in meta.json, for the terminal summary."""
    if reason in REASON_NOTES:
        return REASON_NOTES[reason]
    if reason.startswith("without "):
        return "left out by --without"
    if reason.startswith("unreadable: "):
        return "not a readable OCP v0.3 run"
    if reason.startswith("score ") and reason.endswith(" runs"):
        return "too few runs for a score head"
    if reason.startswith("score "):
        return "a value outside the score's scale"
    return None


def dropped_text(dropped: dict[str, int], top: int = 4) -> str:
    """`dropped N: reason (n: plain words); ...`, largest first."""
    parts = []
    for reason, n in sorted(dropped.items(), key=lambda kv: -kv[1])[:top]:
        note = reason_note(reason)
        parts.append(f"{reason} ({n}: {note})" if note else f"{reason} ({n})")
    return f"dropped {sum(dropped.values())}: " + "; ".join(parts)


def unknown_sources(without: Iterable[str], seen: Iterable[str] = (),
                    bundle_dir: Path | None = None) -> tuple[list[str], list[str]]:
    """(names in `without` that match no source, the known names).

    Known: the bundle's sources, `benchmark`, `user`, `shared` (every `shared:<org>`), and any
    source in `seen`. A name is fine when it is known or matches a seen source.
    """
    seen = set(seen)
    known = sorted(set(prior_data.bundle_sources(bundle_dir)) | set(FIXED_SOURCES) | seen)
    unknown = [w for w in without if w not in known and not any(_excluded(src, (w,)) for src in seen)]
    return unknown, known


def unknown_source_message(unknown: list[str], known: list[str]) -> str:
    return f"unknown source {', '.join(unknown)}; known: {', '.join(known)}"


def _nothing_to_fit(no_prior: bool, without: tuple[str, ...], dropped: dict[str, int]) -> str:
    if no_prior:
        why = "--no-prior leaves only your finished runs, and none is usable yet"
    elif without:
        why = "--without " + " ".join(without) + " left no usable runs"
    else:
        why = "no usable runs in your store or in the prior bundle (see `loopmath self doctor`)"
    real = {k: v for k, v in dropped.items() if not k.startswith("without ")}
    return (f"nothing to fit: {why}" + (f"; {dropped_text(real)}" if real else "")
            + "; no fit written, fits/latest unchanged")


# ---------------------------------------------------------------- reading documents

def store_docs(home: Path) -> Iterator[dict]:
    """Finished run documents in the store, through the store's reader (it decides what is finished)."""
    from ..store.home import Store

    yield from Store(home).finished_docs()


def _read_config(home: Path) -> dict:
    path = Path(home) / "config.toml"
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):  # unreadable, not TOML, or not UTF-8: the built-in values (`fit` says so)
        return {}


# ---------------------------------------------------------------- rows

@dataclass
class HeadRows:
    name: str
    engine: str  # "gaussian" | "logistic"
    kind: str  # "cost" | "logit" | "score"
    rows: list[list[Term]] = field(default_factory=list)
    y: list[float] = field(default_factory=list)
    w: list[float] = field(default_factory=list)
    runs: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    types: list[str] = field(default_factory=list)
    not_repriced: int = 0  # cost rows on recorded dollars, not the current tariff
    prices: dict = field(default_factory=dict)  # cost head: the fit's price offsets (pricing.fit_offsets)
    # success head, with a configured q only: each row's w under the built-in q, which the seed hashes (0.2.7)
    seed_w: list[float] = field(default_factory=list)
    # cost head: the runs whose dollars are known as one sum, a row for each attempt of each, with the log of the sum
    whole: HeadRows | None = None

    def add(self, terms, y, w, run, source, ttype):
        self.rows.append(terms)
        self.y.append(y)
        self.w.append(w)
        self.runs.append(run)
        self.sources.append(source)
        self.types.append(ttype)


class RunQuality(NamedTuple):
    """What a scorer says of a run, in place of what the fit would read from the run's own signals."""

    score: str  # the score's name: no reading of that name on the run is read
    value: float | None  # from 0 to 1, where more is better; None: the run has none
    accepted: bool | None = None  # whether that is accepted; None: nothing says from where it would be
    # Other judge measures in their native units. None under a name means no reading of it was usable.
    additional: Mapping[str, dict | None] | None = None


def _excluded(source: str, without: tuple[str, ...]) -> bool:
    for w in without:
        if source == w or (w == "shared" and source.startswith("shared:")):
            return True
    return False


def admitted(docs: Iterable[dict | tuple[str | None, dict]], *, without: tuple[str, ...] = (),
             now: datetime | None = None, q_by_tier: dict[str, float] | None = None,
             dropped: Counter | None = None, overlap: Counter | None = None,
             paid: Mapping[str, Paid] | None = None):
    """The documents `collect_rows` reads, as `(origin, document, ParsedRun)` in order, with its admission rules:
    origins in `without`, the store's copy over a shipped one, unusable documents, repeated run ids and sources in
    `without`. `dropped` and `overlap` take the counts `collect_rows` reports. A flow run is parsed with no
    combined quality (`quality=(None, None)`), so admission fits nothing. A document or `run` that is not an
    object is unreadable before any rule reads its run id; a run whose signals no reader can walk
    (`outcome.unreadable_signals`) is unreadable before it is parsed. `paid` is as `collect_rows` takes it."""
    dropped = Counter() if dropped is None else dropped
    overlap = Counter() if overlap is None else overlap
    now = now or datetime.now().astimezone()
    seen: set[str] = set()
    stored: set[str] = set()  # run ids of the user's store, whose copy wins
    for item in docs:
        origin, doc = item if isinstance(item, tuple) else (None, item)
        if not isinstance(doc, dict) or not isinstance(doc.get("run", {}), dict):
            dropped[RUN_NOT_OBJECT] += 1  # no run id to read, so before every rule that reads one
            continue
        if origin is not None and _excluded(origin, without):
            if origin != "user" and prior_data.run_id_of(doc) in stored:
                overlap[origin] += 1
            dropped[f"without {origin}"] += 1  # counted, not parsed; `--without user` frees the shipped copies
            continue
        if origin == "user":
            stored.add(prior_data.run_id_of(doc))
        elif origin is not None:
            if prior_data.run_id_of(doc) in stored:
                overlap[origin] += 1
                dropped[SHIPPED_COPY] += 1
                continue
        shape = unreadable_signals(doc)
        if shape is not None:
            dropped[shape] += 1
            continue
        try:
            pr = parse_run(doc, now=now, origin=origin, q_by_tier=q_by_tier, quality=(None, None),
                           paid=(paid or {}).get(str((doc.get("run") or {}).get("id")), Paid()))
        except Unusable as exc:
            dropped[str(exc)] += 1
            continue
        except (KeyError, TypeError, ValueError) as exc:
            dropped[f"unreadable: {type(exc).__name__}"] += 1
            continue
        if pr.run_id in seen:
            dropped["duplicate run id"] += 1
            continue
        seen.add(pr.run_id)
        if _excluded(pr.source, without):
            dropped[f"without {pr.source}"] += 1
            continue
        yield origin, doc, pr


def _flow_run(doc: dict) -> bool:
    return isinstance((doc.get("run") or {}).get("flow"), dict)


def collect_rows(docs: Iterable[dict | tuple[str | None, dict]], *, without: tuple[str, ...] = (),
                 now: datetime | None = None, features: FeatureSet | None = None,
                 q_by_tier: dict[str, float] | None = None, own_success: bool = False,
                 seats: str = design_rows.SEAT_RULE, quality: Mapping[str, RunQuality] | None = None,
                 candidates: Mapping[str, tuple[str, ...]] | None = None,
                 paid: Mapping[str, Paid] | None = None):
    """Rows of every head from run documents, plus counts of what was used and dropped.

    `quality` gives, by run id, what a scorer says of a run (`RunQuality`). Such a run's score and success rows come
    from it, and no judge fit is made for it. `candidates` gives, by run id, the nodes of the run's candidate
    (`design.candidate_nodes`), which then are in its rows. `paid` gives, by run id, the dollars of a run
    (`design.parse_run`), which then are not priced here. Where they are one sum, they are in `HeadRows.whole`.

    `seats` (config `belief.seat_weights`, `design.seat_rule`): the seat rule of the success and score rows.

    `own_success` (config `belief.shipped_success = "drop"`): shipped runs give no success or score rows, so
    the success level comes from the user's runs and shared imports only (`level.py`).

    `docs` yields documents, or `(origin, document)` pairs from `fit()`: `user` for the store
    (read first), the manifest source for a shipped run, None to read the document's label
    (spec 04 section 1). A shipped run whose id is in the store is left out as
    `shipped copy of a stored run`, and a shipped source named in `without` is counted
    without being parsed.

    Returns (heads, score_info, dropped, runs_by_source, config_support, checks,
    shipped_overlap, user_labels, tally); `checks` counts the non-model check attempts by check name,
    which are neither evidence nor dropped; `shipped_overlap` counts, per shipped source,
    the user's runs that are also in it; `user_labels` counts the user's runs by the source
    their document names, when that is not `user`. Features are read with `features` (the
    built-ins by default); only admitted values keep their `feature:` terms, and `tally`
    (features.FeatureTally) holds the support, the admitted values and the recorded horizons.
    `q_by_tier` (`outcome.q.<tier>` from config.toml) reaches each run's outcome; None is the built-in q.

    Runs are admitted by `admitted`. A flow run's success and score rows follow the other runs' rows: its score
    is its unpooled estimate under the current judges fit of the admitted flow runs (`flows.judges.quality_map`),
    the numbers `flows.judges.current_quality` gives every other reader. Each judge score the reader skips is
    counted under its reason's count (`flows.judges.DROP_COUNTS`: unranged, unattributed, outside-range,
    nonfinite and nonnumeric), one per judge, or per signal when unattributed, and a run whose fit was refused for
    its number of judges as `judge scores of a fit refused for too many judges`.
    """
    now = now or datetime.now().astimezone()
    features = features or FeatureSet()
    tally = FeatureTally(features)
    heads = {name: HeadRows(name, *HEAD_KIND[name]) for name in HEAD_KIND}
    whole = HeadRows("cost", *HEAD_KIND["cost"])
    configured_q = custom_q(q_by_tier) is not None
    score_raw: dict[str, list] = defaultdict(list)
    score_meta: dict[str, Counter] = defaultdict(Counter)
    score_info: dict[str, dict] = {}
    dropped: Counter = Counter()
    checks: Counter = Counter()
    runs_by_source: Counter = Counter()
    config_support: dict[str, Counter] = defaultdict(Counter)
    overlap: Counter = Counter()
    labels: Counter = Counter()
    model_runs: dict[str, set[str]] = defaultdict(set)  # the price offset's inputs (spec 04 section 2)
    model_streams: dict[str, list[float]] = defaultdict(lambda: [0.0] * len(STREAMS))
    variants: dict[str, dict] = {}  # the harness records read, by digest (`spec/harness.md`)
    flow_runs: list[tuple] = []  # (document, ParsedRun, run row, task type): success and score rows come last
    quality, candidates = quality or {}, candidates or {}
    unit = {q.score for q in quality.values()}  # the primary quality is on 0 to 1

    def on_scale(name: str, meta: Mapping[str, Any]) -> bool:
        """Whether a reading can stand beside the other runs': where a scorer gives the score, only one from 0 to 1."""
        if name not in unit or (meta.get("scale"), meta.get("better") or "higher") == ("fraction", "higher"):
            return True
        dropped[f"score {name} on another scale"] += 1
        return False

    for _, doc, pr in admitted(docs, without=without, now=now, q_by_tier=q_by_tier, dropped=dropped,
                               overlap=overlap, paid=paid):
        if pr.source == "user" and pr.task.extra.get("source_label"):
            labels[pr.task.extra["source_label"]] += 1
        for reason, n in pr.dropped.items():
            dropped[reason] += n
        checks.update(pr.checks)
        runs_by_source[pr.source] += 1
        tally.add(pr.task, task_features(pr.task, features), pr.run_id, pr.source)
        chain = [n for n, _, _ in task_terms(pr.task, pr.source) if n.split(":", 1)[0] in TASK_LEVELS]
        config_support[pr.config.id].update(chain + ["all"])
        st = structure(pr.config, pr.factors, pr.flow, candidates.get(pr.run_id, ()), options=True)
        if pr.harness is not None:
            _add_variant(variants, pr, st)
        ttype = pr.task.type
        for a in pr.attempts:
            terms = cost_row(pr.task, pr.source, st, a.piece, a.round, a.setting, features)
            if a.usd:
                heads["cost"].add(terms, math.log(a.usd), a.weight, pr.run_id, pr.source, ttype)
                heads["cost"].not_repriced += not a.repriced
                model_runs[a.setting.model].add(pr.run_id)
                acc = model_streams[a.setting.model]
                for i, v in enumerate(a.streams):
                    acc[i] += v
            if a.tokens:
                heads["tokens"].add(terms, math.log(a.tokens), a.weight, pr.run_id, pr.source, ttype)
            if a.usd and a.tokens:
                heads["rate"].add(terms, math.log(a.usd) - math.log(a.tokens), a.weight, pr.run_id, pr.source,
                                  ttype)
        if pr.whole is not None:
            heads["cost"].not_repriced += not pr.whole.repriced
            for piece, k, setting in pr.whole.attempts:
                whole.add(cost_row(pr.task, pr.source, st, piece, k, setting, features), math.log(pr.whole.usd), 1.0,
                          pr.run_id, pr.source, ttype)
                model_runs[setting.model].add(pr.run_id)
        for gi, k, passed in pr.gates:
            heads["gate"].add(gate_row(pr.task, pr.source, st, st.gates[gi], k, features), 1.0 if passed else 0.0,
                              1.0, pr.run_id, pr.source, ttype)
        row = run_row(pr.task, pr.source, st, features, seats)
        said = quality.get(pr.run_id)
        if said is None and _flow_run(doc):
            flow_runs.append((doc, pr, row, ttype))
            continue
        if said is not None:
            pr = with_quality(doc, pr, said, now=now, q_by_tier=q_by_tier)
        ev = pr.evidence
        if own_success and shipped(pr.source):
            ev = None
        if ev is not None and ev.z is not None:
            heads["success"].add(row, float(ev.z), float(ev.q), pr.run_id, pr.source, ttype)
            if configured_q:  # z and the tier do not depend on q, so this read differs from `ev` in q only
                plain = (design_rows.run_evidence(doc, pr.rule, now=now) if said is None
                         else with_quality(doc, pr, said, now=now).evidence)
                heads["success"].seed_w.append(float(plain.q))
        for name, value in (ev.scores if ev else {}).items():
            meta = pr.score_meta.get(name) or {}
            if not on_scale(name, meta):
                continue
            score_meta[name][(meta.get("scale") or "linear", meta.get("better") or "higher", meta.get("unit"))] += 1
            score_raw[name].append((row, float(value), pr.run_id, pr.source, ttype))
    if flow_runs:
        from ..flows import judges

        fitted = judges.quality_map([(doc, pr.rule) for doc, pr, _, _ in flow_runs])
        for doc, pr, row, ttype in flow_runs:
            if own_success and shipped(pr.source):
                continue  # as for every other shipped run: no success or score rows
            value = fitted.get(pr.run_id, (None, None))
            ev = design_rows.run_evidence(doc, pr.rule, now=now, q_by_tier=q_by_tier, quality=value)
            for reason in judges.judged(doc, pr.rule.score.name).reasons if pr.rule.score is not None else ():
                dropped[judges.DROP_COUNTS[reason.split(":", 1)[0]]] += 1
            if getattr(value, "reason", None):
                dropped[judges.REFUSED] += 1
            if ev.z is not None:
                heads["success"].add(row, float(ev.z), float(ev.q), pr.run_id, pr.source, ttype)
                if configured_q:
                    heads["success"].seed_w.append(
                        float(design_rows.run_evidence(doc, pr.rule, now=now, quality=value).q))
            metas = design_rows.run_score_meta(doc, ev, pr.rule)
            for name, v in (ev.scores or {}).items():
                meta = metas.get(name) or {}
                if not on_scale(name, meta):
                    continue
                score_meta[name][(meta.get("scale") or "linear", meta.get("better") or "higher",
                                  meta.get("unit"))] += 1
                score_raw[name].append((row, float(v), pr.run_id, pr.source, ttype))
    for name, items in score_raw.items():
        scale, better, unit = score_meta[name].most_common(1)[0][0]
        hr = HeadRows(f"score:{name}", "gaussian", "score")
        for row, value, run, source, ttype in items:
            t = transform(value, scale)
            if t is None or not math.isfinite(t):
                dropped[f"score {name} outside its scale"] += 1
                continue
            hr.add(row, t, 1.0, run, source, ttype)
        if len(set(hr.runs)) >= MIN_SCORE_RUNS:
            heads[hr.name] = hr
            score_info[name] = {"scale": scale, "better": better, "unit": unit}
        else:
            dropped[f"score {name} below {MIN_SCORE_RUNS} runs"] += len(hr.runs)
    tally.nodes, tally.report = tally.admit()
    coding = tally.horizon_coding()  # the horizon terms need every run's horizon first (spec 04 section 1)
    for hr in (*heads.values(), whole):
        hr.rows = add_horizon(drop_features(hr.rows, tally.nodes), hr.runs, tally.run_horizon, coding)
    add_prices(heads["cost"], {m: len(r) for m, r in model_runs.items()}, model_streams)
    for hr in (heads["rate"], whole):  # the price per token carries the same offset (spec 04 section 2)
        hr.prices = heads["cost"].prices
        _price_rows(hr)
    heads["cost"].whole = whole if whole.rows else None
    return (heads, score_info, dict(dropped), dict(runs_by_source), {c: dict(n) for c, n in config_support.items()},
            dict(checks), dict(overlap), dict(labels), tally, harness_variants(variants))


def with_quality(doc: dict, parsed: ParsedRun, said: RunQuality, *, now: datetime,
                 q_by_tier: dict[str, float] | None = None) -> ParsedRun:
    """The parsed run as fitted after the scorer supplies its quality and scale."""
    score_meta = parsed.score_meta
    if said.additional:
        # Replace the judge inputs with one measurement per resolved score. The ordinary outcome reader can
        # then apply the document's thresholds, required verdicts and event window to the same values the fit uses.
        run = doc["run"]
        signals = [s for s in run.get("signals") or () if not (
            s.get("kind") == "score" and s.get("name") in said.additional
            and (s.get("source") or {}).get("kind") in ("judge", "user"))]
        signals.extend(s for s in said.additional.values() if s is not None)
        doc = {**doc, "run": {**run, "signals": signals}}
    evidence = _as_said(doc, parsed.rule, said, now=now, q_by_tier=q_by_tier)
    if said.additional:
        score_meta = design_rows.run_score_meta(doc, evidence, parsed.rule)
    score_meta = {**score_meta, said.score: {"scale": "fraction", "better": "higher", "unit": None}}
    return replace(parsed, evidence=evidence, score_meta=score_meta)


def _as_said(doc: dict, rule: AcceptanceRule, said: RunQuality, *, now: datetime,
             q_by_tier: dict[str, float] | None = None) -> Evidence:
    """Use the scorer's primary quality and acceptance. A rule on an additional judge measure instead reads its
    native measurement together with the document's verdicts and events."""
    asks = rule.score is not None and rule.score.name == said.score
    ev = design_rows.run_evidence(doc, replace(rule, score=None) if asks else rule, now=now, q_by_tier=q_by_tier,
                                  quality=(None, None))
    scores = {k: v for k, v in ev.scores.items() if k != said.score}
    if said.value is not None:
        scores[said.score] = float(said.value)
    auxiliary_rule = rule.score is not None and rule.score.name in (said.additional or {})
    if said.accepted is not None and not auxiliary_rule:
        return replace(ev, z=float(said.accepted), q=float({**TIER_Q, **(q_by_tier or {})}["verified"]),
                       tier="verified", scores=scores)
    if not asks or ev.z == 0.0 or any(r.startswith("unusable:") for r in ev.reasons):
        return replace(ev, scores=scores)
    return replace(ev, z=None, scores=scores)


def _add_variant(variants: dict[str, dict], pr, st) -> None:
    rec = pr.harness
    key = str(rec.get("digest") or "") or "factors:" + "\n".join(pr.factors)
    v = variants.setdefault(key, {"digest": rec.get("digest"), "source": str(rec.get("source") or "hand"),
                                  "factors": list(pr.factors), "runs": 0, "harnesses": set(), "run_configs": {}})
    v["runs"] += 1
    v["harnesses"].update(s.harness or "unknown" for s in st.settings.values())
    c = v["run_configs"].setdefault(pr.config.id, {"id": pr.config.id, "runs": 0, "run": pr.run_id})
    c["runs"] += 1


def harness_variants(variants: dict[str, dict]) -> list[dict]:
    """The distinct harness records a fit read: most runs first, then by digest (`design.json`). Each lists the
    configurations its runs used, most runs first, with one run to read each from (`recommend/variants.py`)."""
    out = [{**v, "harnesses": sorted(v["harnesses"]),
            "run_configs": sorted(v["run_configs"].values(), key=lambda c: (-c["runs"], c["id"]))}
           for v in variants.values()]
    return sorted(out, key=lambda v: (-v["runs"], str(v["digest"]), v["factors"]))


def add_prices(hr: HeadRows, runs: dict[str, int], streams: dict[str, list[float]]) -> None:
    """The price offset (spec 04 section 2): the fit's offsets from its runs and token mix under the current price
    table, and each cost row with its model's `price:offset` term (`pricing.price_term`, as at prediction)."""
    hr.prices = fit_offsets(runs, streams, design_rows._price_table())
    _price_rows(hr)


def _price_rows(hr: HeadRows) -> None:
    """Each row with its model's `price:offset` term under `hr.prices`."""
    offsets = hr.prices.get("models")
    if not offsets:
        return
    rows = []
    for row in hr.rows:
        model = next((n[len("model:"):] for n, _, _ in row if n.startswith("model:")), None)
        term = price_term(offsets, model) if model else ()
        rows.append(row + list(term) if term else row)
    hr.rows = rows


def _whole_as_means(hr: HeadRows) -> None:
    """The runs whose dollars are known as one sum as rows of the cost head, for the cost law that has a row for each
    observation: each once, as `lookahead._explore_cost_obs` has a run, the mean of its attempts' rows."""
    runs: dict[str, list[int]] = defaultdict(list)
    for i, run in enumerate(hr.whole.runs):
        runs[run].append(i)
    for run, some in runs.items():
        terms: dict[tuple[str, str | None], float] = defaultdict(float)
        for i in some:
            for node, parent, value in hr.whole.rows[i]:
                terms[node, parent] += value / len(some)
        hr.add([(n, p, v) for (n, p), v in terms.items()], hr.whole.y[some[0]] - math.log(len(some)), float(len(some)),
               run, hr.whole.sources[some[0]], hr.whole.types[some[0]])


def price_spec(hr: HeadRows) -> list:
    """The prior that holds `price:offset` at 1, on the cost and rate heads of a fit with offsets, --no-prior
    included."""
    if not hr.prices.get("models"):
        return []
    return [prior_data.FactorSpec(hr.name, [(PRICE_NODE, None, 1.0)], 1.0, PRICE_PRIOR_SD ** 2,
                                  f"{PRICE_NODE} held at 1, prior N(1, {PRICE_PRIOR_SD}^2)")]


# ---------------------------------------------------------------- matrices and priors

def build_matrix(rows: list[list[Term]], forest: Forest, extra_nodes: Iterable[tuple[str, str | None]] = ()):
    local: dict[str, int] = {}
    ri, ci, vals = [], [], []
    for r, terms in enumerate(rows):
        for node, parent, value in terms:
            forest.add(node, parent)
            j = local.get(node)
            if j is None:
                j = local[node] = len(local)
            ri.append(r)
            ci.append(j)
            vals.append(value)
    for node, parent in extra_nodes:
        forest.add(node, parent)
        if node not in local:
            local[node] = len(local)
    X = sparse.csr_matrix((vals, (ri, ci)), shape=(len(rows), len(local)))
    X.sum_duplicates()
    return X, list(local)


def make_prior(node_ids: list[str], kind: str, level: LevelSettings | None = None) -> Prior:
    """Under a store level (`level.py`) every `source:` node is fixed at sd `level_sd`, and the intercept is held at 0
    on the logit and score heads. The cost-kind heads (cost, rate) keep 0.3.5's free intercept, which carries the
    shipped runs' level of log dollars and log dollars per token, so each source node is a deviation from it and a
    provider with no runs is priced at that level, not at e^0."""
    groups: list[str] = []
    gidx = np.full(len(node_ids), -1, dtype=np.int64)
    fvar = np.ones(len(node_ids))
    store = level is not None and level.store
    for j, node in enumerate(node_ids):
        if store and node.startswith("source:"):
            fvar[j] = level.level_sd ** 2
            continue
        if store and node == "fixed:intercept" and kind != "cost":
            fvar[j] = INTERCEPT_SD ** 2
            continue
        if level is not None and node.startswith("btx:"):  # the transfer error, tempered with the benchmark
            fvar[j] = (level.gap_scale * level.transfer_sd) ** 2 / max(level.alpha, 1e-9)
            continue
        if level is not None and node.startswith("btxe:"):  # an effort's own transfer error
            fvar[j] = (level.gap_scale * level.effort_sd) ** 2 / max(level.alpha, 1e-9)
            continue
        g = scale_group(node)
        if g is None:
            fvar[j] = fixed_sd(node, kind) ** 2
            continue
        if g not in groups:
            groups.append(g)
        gidx[j] = groups.index(g)
    default = np.array([default_scale(g, kind) for g in groups])
    return Prior(gidx, fvar, groups, default)


def make_factors(specs: list, node_ids: list[str]) -> Factors | None:
    if not specs:
        return None
    index = {n: j for j, n in enumerate(node_ids)}
    ri, ci, vals = [], [], []
    for r, spec in enumerate(specs):
        for node, _parent, value in spec.terms:
            ri.append(r)
            ci.append(index[node])
            vals.append(value)
    F = sparse.csr_matrix((vals, (ri, ci)), shape=(len(specs), len(node_ids)))
    return Factors(F, np.array([s.mean for s in specs]), np.array([s.var for s in specs]))


def _support(hr: HeadRows, X: sparse.csr_matrix, node_ids: list[str]) -> dict[str, list]:
    """Per node: [distinct runs, {source: runs}]."""
    runs = np.array(hr.runs, dtype=object)
    sources = np.array(hr.sources, dtype=object)
    Xc = X.tocsc()
    out = {}
    for j, node in enumerate(node_ids):
        rows = Xc.indices[Xc.indptr[j]:Xc.indptr[j + 1]]
        if len(rows) == 0:
            out[node] = [0, {}]
            continue
        pairs = set(zip(runs[rows], sources[rows]))
        out[node] = [len(pairs), dict(Counter(s for _, s in pairs))]
    return out


def custom_q(q_by_tier: dict[str, float] | None) -> dict[str, float] | None:
    """`outcome.q.<tier>` for every tier when it differs from the built-in q anywhere, else None."""
    from .outcome import TIER_Q

    if not q_by_tier:
        return None
    merged = {tier: float(q_by_tier.get(tier, q)) for tier, q in TIER_Q.items()}
    return merged if merged != TIER_Q else None


def seed_for(fit_id: str, head: str) -> int:
    """A head's seed from the fit's `seed_key` (its fit id before 0.2.1)."""
    return int.from_bytes(hashlib.sha256(f"{fit_id}/{head}".encode()).digest()[:4], "little")


def input_key(heads_rows: dict[str, HeadRows], specs: list, settings: dict) -> str:
    """The fit's `seed_key` (spec 04 section 3): the sha256 of the seed version, the settings that change the
    posterior, the prior factors and every head's rows (terms, response, weight, run, source), each head's rows
    sorted, so the same data and settings seed the same draws whatever the store's reading order.

    A success row's weight is its q. With `outcome.q` configured, the key takes each row's q under the built-in
    map (`HeadRows.seed_w`), so setting q redraws nothing: only the success head's posterior moves (0.2.7).

    From 0.2.8 the key reads 0.2.7's heads: the tokens rows, which no head fits any more, and not the rate rows,
    with the seed version 0.2.7 hashed as its design version. The same data seeds the same draws as in 0.2.7."""
    h = hashlib.sha256()
    h.update(repr((SEED_VERSION, design_rows.TIMEBOX_EFFORT_COST, design_rows.TIMEBOX_LEVELS,
                   sorted(settings.items()))).encode())
    for spec in specs:
        h.update(repr((spec.head, spec.terms, spec.mean, spec.var)).encode())
    for name in sorted(n for n in heads_rows if n not in NOT_KEYED):
        hr = heads_rows[name]
        h.update(f"\n{name}:{len(hr.rows)}".encode())
        weights = hr.seed_w or hr.w
        for line in sorted(repr((t, y, w, r, src)) for t, y, w, r, src in zip(hr.rows, hr.y, weights, hr.runs, hr.sources)):
            h.update(line.encode())
    return h.hexdigest()


def fit_head(hr: HeadRows, forest: Forest, factor_specs: list, *, eb: bool = True,
             level: LevelSettings | None = None) -> dict:
    """Fit one head; returns arrays and metadata for the state files. Under a store level the head always
    holds `source:user`, so a store without runs predicts at its wide prior level."""
    extra = [(n, p) for spec in factor_specs for n, p, _ in spec.terms]
    if level is not None and level.store:
        extra.append((USER_LEVEL, None))
    X, node_ids = build_matrix(hr.rows, forest, extra)
    prior = make_prior(node_ids, hr.kind, level)
    factors = make_factors(factor_specs, node_ids)
    # leaves first (block.py): no two of the leading nodes share a row or a factor, so the stored
    # precision's Cholesky factor is the block factor, rebuilt in O(c^3) by the state
    aX = abs(X)
    pattern = aX.T @ aX + (abs(factors.F).T @ abs(factors.F) if factors is not None else 0)
    perm, _ = leaf_split(pattern)
    X = X[:, perm].tocsr()
    node_ids = [node_ids[i] for i in perm]
    prior = Prior(prior.group_idx[perm], prior.fixed_var[perm], prior.groups, prior.default_phi)
    if factors is not None:
        factors = Factors(factors.F[:, perm].tocsr(), factors.f, factors.v)
    y = np.array(hr.y, float)
    w = np.array(hr.w, float)
    center, scale = 0.0, 1.0
    if hr.kind == "score":
        center = float(np.average(y, weights=w))
        sd = float(np.sqrt(np.average((y - center) ** 2, weights=w)))
        scale = sd if sd > 1e-9 else 1.0
        y = (y - center) / scale
    if hr.engine == "gaussian":
        res: HeadFit = GaussianHead(X, y, w, prior, factors).fit(eb=eb)
    else:
        res = LogisticHead(X, y, w, prior, factors).fit(eb=eb)
    baseline = float(np.mean(X @ res.mean)) if X.shape[0] else 0.0
    return {"name": hr.name, "engine": hr.engine, "kind": hr.kind, "node_ids": node_ids, "fit": res,
            "phi": {g: float(v) for g, v in zip(prior.groups, res.phi)}, "center": center, "scale": scale,
            "baseline": baseline, "support": _support(hr, X, node_ids), "n_rows": X.shape[0],
            "n_runs": len(set(hr.runs)), "factors": [s.note for s in factor_specs],
            "design": (X, y, w, prior, factors)}  # for the PyMC check (fit --full)


# ---------------------------------------------------------------- the fit

@contextmanager
def fit_lock(home: Path, wait_s: float = 0.0):
    fits = Path(home) / "fits"
    fits.mkdir(parents=True, exist_ok=True)
    fd = os.open(fits / FIT_LOCK, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        deadline = time.monotonic() + wait_s
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise FitBusy("another fit is running") from None
                time.sleep(0.2)
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()}\n".encode())
        yield
    finally:
        os.close(fd)


def new_fit_id(fits: Path, now: datetime) -> str:
    t = now
    while True:
        fid = "fit_" + t.strftime("%Y%m%d%H%M%S")
        if not (fits / fid).exists() and not (fits / f"{fid}.partial").exists():
            return fid
        t += timedelta(seconds=1)


def _code_version() -> str:
    try:
        from .. import __version__

        return str(__version__)
    except ImportError:
        return "unknown"


def _atomic_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, separators=(",", ":"))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def point_latest(fits: Path, fit_id: str) -> None:
    tmp = fits / ".latest.tmp"
    if tmp.is_symlink() or tmp.exists():
        tmp.unlink()
    os.symlink(fit_id, tmp)
    os.replace(tmp, fits / "latest")


def _settle_receipts(home: Path) -> tuple[list[str], str | None]:
    """Receipts `run finish` scored before 0.2.7 under a rule it read otherwise than the fit are re-scored before
    every fit of the store, foreground or background (`store.finish.settle_rule_receipts`). A receipt that could
    not be read, re-scored or written, or a run file that could not be written, is named in a note on stderr, and the
    next fit does what is left. Returns the receipts re-scored and the note, if any."""
    import sys

    from ..store.finish import settle_rule_receipts
    from ..store.home import Store

    try:
        out = settle_rule_receipts(Store(home))
    except Exception as exc:  # the fit goes on; the receipts wait for the next one
        note = f"receipts scored before 0.2.7 were not re-scored: {type(exc).__name__}: {exc}"[:300]
        print(f"note: {note}", file=sys.stderr)
        return [], note
    failed = out["failed"]
    if not failed:
        return out["rescored"], None
    shown = "; ".join(failed[:3]) + (f"; and {len(failed) - 3} more" if len(failed) > 3 else "")
    note = f"receipts scored before 0.2.7 are not all settled yet; the next fit does what is left: {shown}"
    print(f"note: {note}", file=sys.stderr)
    return out["rescored"], note


@dataclass
class Assembled:
    """A belief in memory: what `fit` writes to a folder."""

    meta: dict
    design: dict
    arrays: dict[str, np.ndarray]
    check: Any = None  # the table of the PyMC check (`full`)

    def state(self) -> FitState:
        """The state that reads it."""
        return FitState(Path(self.meta["fit"]), meta=self.meta, design=self.design, arrays=self.arrays)

    def write(self, folder: Path) -> None:
        """Write it to a folder that is there and empty; `meta.json` is the last file."""
        np.savez(folder / "state.npz", **self.arrays)
        _atomic_json(folder / "design.json", self.design)
        if self.check is not None:
            _atomic_json(folder / "pymc_check.json", self.check)
        _atomic_json(folder / "meta.json", self.meta)


def fit(home: Path, *, no_prior: bool = False, without: tuple[str, ...] = (), full: bool = False,
        now: datetime | None = None, docs: Iterable[dict] | None = None, bundle_dir: Path | None = None,
        benchmarks: Path | None = None, eb: bool = True, wait_s: float = 0.0,
        quality: Mapping[str, RunQuality] | None = None,
        candidates: Mapping[str, tuple[str, ...]] | None = None) -> Path:
    """Build the belief (`assemble`) and write `fits/<fit>/`; returns its path. A fit of the store's own runs (`docs`
    None) first settles the receipts scored before 0.2.7 (`_settle_receipts`).

    Raises FitBusy, or UnknownSource / NothingToFit before any fit file is written.
    """
    home = Path(home)
    fits = home / "fits"
    started = time.monotonic()
    now = now or datetime.now().astimezone()
    with fit_lock(home, wait_s):
        remove_partials(home)
        settled, settle_note = _settle_receipts(home) if docs is None else ([], None)
        said = {**({"receipts_rescored": len(settled)} if settled else {}),
                **({"notes": [settle_note]} if settle_note else {})}

        def all_docs() -> Iterator[dict | tuple[str | None, dict]]:
            if docs is not None:
                yield from docs
                return
            for doc in store_docs(home):  # the store first, so its copy of a shipped run wins
                yield "user", doc
            if not no_prior:
                yield from prior_data.bundle_entries(bundle_dir)
                yield from prior_data.shared_docs(home)

        fit_id = new_fit_id(fits, now)
        built = assemble(all_docs(), fit_id=fit_id, config=_read_config(home), no_prior=no_prior, without=without,
                         full=full, now=now, bundle_dir=bundle_dir, benchmarks=benchmarks, eb=eb, quality=quality,
                         candidates=candidates, said=said, started=started)
        partial = fits / f"{fit_id}.partial"
        partial.mkdir(parents=True)
        built.write(partial)
        final = fits / fit_id
        os.replace(partial, final)
        point_latest(fits, fit_id)
        prune_fits(home)
        return final


def assemble(docs: Iterable[dict | tuple[str | None, dict]], *, fit_id: str, config: Mapping[str, Any] | None = None,
             no_prior: bool = False, without: Iterable[str] = (), full: bool = False, now: datetime | None = None,
             bundle_dir: Path | None = None, benchmarks: Path | None = None, eb: bool = True,
             quality: Mapping[str, RunQuality] | None = None,
             candidates: Mapping[str, tuple[str, ...]] | None = None, paid: Mapping[str, Paid] | None = None,
             said: Mapping[str, Any] | None = None, started: float | None = None) -> Assembled:
    """The belief of some documents, in memory. It reads them, the packaged benchmark and price data, and nothing else:
    `config` is the table of a config.toml. `quality`, `candidates` and `paid` are as `collect_rows` takes them, and
    `said` is for the meta. Raises UnknownSource or NothingToFit."""
    started = time.monotonic() if started is None else started
    now = now or datetime.now().astimezone()
    without, config = tuple(without), dict(config or {})
    success_head = success_method(config)  # `belief.success_head`: unset or `eb` is 0.3.1's head
    raw_weight = config.get("benchmark_prior_weight")  # unset: each benchmark's own weight (spec 04 section 5)
    weight = None if raw_weight is None else float(raw_weight)
    try:
        features, features_error = FeatureSet.from_config(config.get("features")), None
    except FeatureConfigError as exc:  # a hand-edited config.toml: fit with the built-ins, say why
        features, features_error = FeatureSet(), str(exc)
    from ..store.config import Config

    # `outcome.q.<tier>`, read as `run finish` reads it; unset, the built-in q (0.2.6, fix (1))
    q_by_tier = {tier: Config(Path("config.toml"), config).q_for_tier(tier) for tier in TIER_Q}
    level = level_settings(config)
    seats = design_rows.seat_rule(config)  # `belief.seat_weights`: by role, or `average` (1/n, 0.4.1's rows)
    (heads_rows, score_info, dropped, runs_by_source, config_support, checks, overlap,
     labels, tally, variants) = collect_rows(docs, without=without, now=now, features=features,
                                             q_by_tier=q_by_tier, own_success=level.own_success,
                                             seats=seats, quality=quality, candidates=candidates, paid=paid)
    removed = {k[len("without "):] for k in dropped if k.startswith("without ")}
    unknown, known = unknown_sources(without, set(runs_by_source) | removed, bundle_dir)
    if unknown:
        raise UnknownSource(unknown_source_message(unknown, known))
    if not any(hr.rows or hr.whole for hr in heads_rows.values()):
        raise NothingToFit(_nothing_to_fit(no_prior, without, dropped))
    specs, bench_weights = [], {}
    if not no_prior and "benchmark" not in without:
        specs = prior_data.benchmark_factors(benchmarks, weight=weight)
        bench_weights = prior_data.benchmark_weights(benchmarks, weight=weight)
        if level.benchmarks == "offset":  # success factors by offset and scale; cost and tokens as before
            specs = [s for s in specs if s.head != "success"] + prior_data.benchmark_offset_factors(
                benchmarks, alpha=level.alpha, gap_scale=level.gap_scale, transfer_sd=level.transfer_sd,
                effort_sd=level.effort_sd, weight=weight)
    key_settings = {"no_prior": no_prior, "without": sorted(without), "eb": eb, "benchmark_prior_weight": weight}
    if level.key():  # 0.3.5's defaults keep 0.3.5's seed keys
        key_settings["level"] = repr(sorted(level.key().items()))
    seed_key = input_key(heads_rows, specs, key_settings)
    forest = Forest()
    fitted = {}
    from .cost_recipe import fit_recipe

    # Explicit legacy/shared, custom-factor and no-prior fits retain their
    # original cost law. The default source-backed store uses FrontierCost.
    setting_cost = (not no_prior and "benchmark" not in without and benchmarks is None
                    and level.store and level.cost_level == "store" and level.cost_level_sd == .5
                    and not any(s.head == "cost" for s in specs))
    if heads_rows["cost"].whole and not setting_cost:
        _whole_as_means(heads_rows["cost"])
    for name, hr in heads_rows.items():
        head_specs = [s for s in specs if s.head == name]
        if not hr.rows and not (level.store and name == "success"):  # a store level fits success unseen
            continue
        nodes = horizon_nodes(hr.rows)
        if nodes:  # the horizon priors, --no-prior included (spec 04 section 1)
            head_specs += horizon_specs(name, "rate" if name == "rate" else hr.kind, nodes)
        if name in ("cost", "rate"):  # the price offset (spec 04 section 2)
            head_specs += price_spec(hr)
        if name in KEY_ONLY:  # 0.2.7's tokens head: its nodes enter the index where they did, unfitted
            build_matrix(hr.rows, forest, [(n, p) for spec in head_specs for n, p, _ in spec.terms])
            continue
        if name == "cost" and setting_cost:
            # Register the original nodes in their original order before the
            # other heads: their arrays and random streams stay identical.
            build_matrix(hr.rows, forest, [(n, p) for spec in head_specs for n, p, _ in spec.terms]
                         + [(USER_LEVEL, None)])
            continue
        # 0.3.5's call when no level key is set
        fitted[name] = (fit_head(hr, forest, head_specs, eb=eb, level=level.for_head(name)) if level.key()
                        else fit_head(hr, forest, head_specs, eb=eb))
    if setting_cost and (heads_rows["cost"].rows or heads_rows["cost"].whole):
        fitted["cost"] = fit_recipe(heads_rows["cost"], forest, eb=eb)
    success_arrays = {}
    if success_head != "eb" and "success" in fitted:  # the opt-in head (integrated.py); unset, 0.3.1's
        success_arrays = integrate_success(fitted["success"], seed_for(seed_key, "success"), forest.parents)
    arrays = {}
    for name, h in fitted.items():
        key = name.replace(":", "@")
        res: HeadFit = h["fit"]
        arrays[f"{key}__nodes"] = np.array([forest.index[n] for n in h["node_ids"]], dtype=np.int64)
        arrays[f"{key}__ids"] = np.array(h["node_ids"], dtype=str)
        arrays[f"{key}__mean"] = res.mean
        # The sparse posterior precision, not its dense factor or the draws; the state
        # rebuilds both on first use (a dense 4,808-node factor was 185 MB per head)
        arrays[f"{key}__P_data"] = res.precision.data
        arrays[f"{key}__P_indices"] = res.precision.indices.astype(np.int32)
        arrays[f"{key}__P_indptr"] = res.precision.indptr.astype(np.int64)
    arrays.update(success_arrays)
    task_support: dict[str, int] = {}
    for h in fitted.values():
        for node, (n, _) in h["support"].items():
            if node.split(":", 1)[0] in TASK_LEVELS:
                task_support[node] = max(task_support.get(node, 0), n)
    score_types = {}
    for name, hr in heads_rows.items():
        if name.startswith("score:") and name in fitted:
            pairs = set(zip(hr.runs, hr.types))
            score_types[name] = dict(Counter(t for _, t in pairs))
    design = {"nodes": forest.to_json(),
              "support": {name: h["support"] for name, h in fitted.items()},
              "task_support": task_support, "score_support_by_type": score_types,
              "config_support": config_support,
              "task_features": tally.task_values(tally.report["admitted"])}
    if variants:  # only with a harness record, so a store without one writes 0.2.8's design.json
        design["harness_variants"] = variants
    meta = {
        "fit": fit_id, "created_at": now.isoformat(timespec="seconds"), "code_version": _code_version(),
        "seed_key": seed_key, **({"outcome_q": custom_q(q_by_tier)} if custom_q(q_by_tier) else {}),
        **(said or {}),
        "timebox_effort": design_rows.TIMEBOX_EFFORT_COST,
        "timebox_terms": list(design_rows.TIMEBOX_LEVELS),
        "options": {"no_prior": no_prior, "without": list(without), "full": full, "eb": eb,
                    "benchmark_prior_weight": weight, "benchmark_weights": bench_weights},
        "runs_by_source": runs_by_source,
        "n_runs": {"prior": sum(v for k, v in runs_by_source.items() if k != "user"),
                   "user": runs_by_source.get("user", 0)},
        "shipped_overlap": overlap,
        "user_labels": labels,
        "dropped": dropped,
        "not_model_attempts": checks,
        "heads": {name: {"engine": h["engine"], "kind": h["kind"], "sigma": float(h["fit"].sigma),
                         "phi": h["phi"], "n_rows": h["n_rows"], "n_runs": h["n_runs"],
                         "rows_by_source": _rows_by_source(heads_rows[name]),
                         "rows_not_repriced": heads_rows[name].not_repriced,
                         "center": h["center"], "scale": h["scale"], "baseline": h["baseline"],
                         "iterations": h["fit"].iterations, "optimizer": h["fit"].info,
                         "log_evidence": _finite(h["fit"].log_evidence), "factors": h["factors"],
                         **({"recipe": h["recipe"]} if "recipe" in h else {}),
                         "seed": seed_for(seed_key, name)}
                  for name, h in fitted.items()},
        "scores": score_info,
        "draws": N_DRAWS,
        "design_version": DESIGN_VERSION,
        "features": {**tally.report, **({"error": features_error} if features_error else {})},
        "horizons": tally.horizon_report(),
        "price_offsets": heads_rows["cost"].prices,
        # the cheapest rate of each priced model, $ per token: a draw's tokens never cost less (spec 04 section 3)
        "rate_floors": rate_floors(design_rows._price_table()),
    }
    check = None
    if full:
        meta["full"] = _full_check({n: h for n, h in fitted.items() if "recipe" not in h})
        if setting_cost:
            meta["full"]["cost_note"] = "FrontierCost setting-mean Gaussian law; hierarchical PyMC check not applicable"
        check = meta["full"].pop("table", None)
    if success_head != "eb":  # an opt-in fit: 0.3.1 refuses design version 5
        meta["design_version"] = design_rows.OPT_IN_DESIGN_VERSION
        meta.setdefault("model_options", {})[SUCCESS_HEAD_KEY] = success_head
        if "success" in fitted:
            meta["heads"]["success"]["method"] = success_head
    if level.key():  # a store level or benchmark transfer: older loopmath refuses the fit (design version 5)
        meta["design_version"] = design_rows.OPT_IN_DESIGN_VERSION
        meta.setdefault("model_options", {}).update({"belief.level": level.level,
                                                     "belief.shipped_success": level.shipped_success,
                                                     "belief.benchmark_factors": level.benchmarks})
        meta["options"]["level"] = level.key()
    if seats != design_rows.SEAT_AVERAGE:  # rows by a role rule: 0.4.1 and older refuse the fit by name
        meta["design_version"] = design_rows.OPT_IN_DESIGN_VERSION
        meta.setdefault("model_options", {})[design_rows.SEAT_KEY] = seats
    if "recipe" in fitted.get("cost", {}):
        from .cost_recipe import METHOD, OPTION

        meta["design_version"] = design_rows.OPT_IN_DESIGN_VERSION
        meta.setdefault("model_options", {})[OPTION] = METHOD
    if any(design_rows.is_candidate(n) for n in forest.ids):  # nodes of candidates: 0.4.6 and older refuse it
        meta["design_version"] = design_rows.CANDIDATE_DESIGN_VERSION
    meta["seconds"] = round(time.monotonic() - started, 3)
    return Assembled(meta, design, arrays, check)


def _rows_by_source(hr: HeadRows) -> dict[str, int]:
    return dict(Counter(hr.sources))


def _finite(x: float):
    return float(x) if math.isfinite(x) else None


def _full_check(fitted: dict) -> dict:
    try:
        from .check_pymc import compare
    except ImportError as exc:
        return {"ran": False, "reason": f"the bayes extra is not installed ({exc.name})"}
    return compare(fitted)


# ---------------------------------------------------------------- reading a kept fit

def kept_fits(home: Path) -> list[str]:
    """Complete fits on disk, oldest first (D91 keeps the newest KEEP_FITS and the named ones)."""
    fits = Path(home) / "fits"
    if not fits.is_dir():
        return []
    return sorted(p.name for p in fits.glob("fit_*")
                  if p.is_dir() and not p.name.endswith(".partial") and (p / "meta.json").is_file())


def fit_folder(home: Path, fit_id: str) -> Path:
    """The folder of fit `fit_id` (`latest` is `fits/latest`); raises UnknownFit naming the kept fits."""
    fits = Path(home) / "fits"
    fid = str(fit_id or "").strip()
    if fid == "latest" and (fits / "latest" / "meta.json").is_file():
        return (fits / "latest").resolve()
    kept = kept_fits(home)
    if fid not in kept:
        listed = ", ".join(kept[-KEEP_FITS - 3:]) if kept else f"none yet (to make one, run `{refit_command(home)}`)"
        raise UnknownFit(f"no fit {fid} in {fits}; kept fits, newest last: {listed}")
    return fits / fid


def load_fit(home: Path, fit_id: str):
    """The belief state of a kept fit, for `recommend --fit ID` and `posterior --fit ID`; raises UnknownFit
    for a fit from another design version."""
    from .state import FitState, other_design

    folder = fit_folder(home, fit_id)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    why = other_design(meta)
    if why is not None:
        raise UnknownFit(why)
    return FitState(folder, meta=meta)


# ---------------------------------------------------------------- background

def remove_partials(home: Path) -> None:
    """Delete partial fits left by a crashed fit (called under the fit lock)."""
    for p in (Path(home) / "fits").glob("*.partial"):
        shutil.rmtree(p, ignore_errors=True)


def named_fits(home: Path) -> set[str] | None:
    """Fit ids a receipt (`fit`, `after.fit_after`) or a stored recommendation (`fit.id`) names,
    or None when a receipt or recommendation file could not be read (the store skips those)."""
    from ..store.home import Store

    store = Store(home)
    receipts = list(store.receipts())
    recs = [rec for _, rec in store.recs()]
    on_disk = [len(list((Path(home) / sub).glob(pattern)))
               for sub, pattern in (("receipts", "*.json"), ("recs", "rec_*.json"))]
    if [len(receipts), len(recs)] != on_disk:
        return None
    names: set[str] = set()
    for r in receipts:
        after = r.get("after") if isinstance(r.get("after"), dict) else {}
        names.update((str(r.get("fit") or ""), str(after.get("fit_after") or "")))
    for rec in recs:
        names.add(str((rec.get("fit") if isinstance(rec.get("fit"), dict) else {}).get("id") or ""))
    names.discard("")
    return names


def prune_fits(home: Path, keep: int = KEEP_FITS) -> list[str]:
    """Delete the complete fits other than the newest `keep`, the one `fits/latest` points at
    and any a receipt or stored recommendation names (called under the fit lock). Nothing is
    deleted when a receipt or recommendation cannot be read. Returns the deleted ids."""
    fits = Path(home) / "fits"
    done = sorted(p.name for p in fits.glob("fit_*") if p.is_dir() and not p.name.endswith(".partial"))
    if len(done) <= keep:
        return []
    try:
        named = named_fits(home)
    except (OSError, ValueError):
        return []
    if named is None:
        return []
    kept = set(done[-keep:]) | named
    latest = fits / "latest"
    if latest.is_symlink():
        kept.add(Path(os.readlink(latest)).name)
    removed = [fid for fid in done if fid not in kept]
    for fid in removed:
        shutil.rmtree(fits / fid, ignore_errors=True)
    return removed
