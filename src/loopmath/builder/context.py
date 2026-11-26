"""The builder's session: the fit and the recommendation it answers from, and `GET /api/context`.

At start `build_session` reads the task and rule as `recommend` does, loads the fit once and runs the
recommend engine once, with the same helpers in the same order as `recommend.commands.recommend`, so every
number the page shows is the one `recommend` gives. The session keeps the belief, the task as the belief
sees it, the rule and the recommendation in memory; `predict.py` answers edited configurations from them.
Nothing is written to the store.

`loopmath ui builder` gives the session a `Live`: the belief of what the log holds, with no fit to load, and the key
and fit block that name that state of the log.
"""

from __future__ import annotations

import argparse
import dataclasses
import re
import sys
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

from ..output import EXIT_NOT_FOUND, EXIT_OK, fail, home as home_dir
from ..recommend import commands as C
from ..recommend import engine, storeread
from ..store import run_names
from ..recommend.curve import accepted_within
from ..recommend.engine import Recommendation, r6
from ..recommend.storeread import Conf
from ..types import AcceptanceRule, Configuration, Task

SCHEMA = "loopmath.builder.context/1"
TOP_CANDIDATES = 60  # the page's candidates: the first 60 by cost per accepted result, plus recorded ones
KEEP_ORIGINS = ("usual", "user", "recorded")
MADE_UP_TASK_ID = re.compile(r"^tsk_[0-9A-HJKMNP-TV-Z]{26}$")  # `storeread.ulid()`: an id no user gave
TASK_KEYS = ("type", "repo", "title", "subtype", "org", "features", "base_commit")


@dataclass
class Session:
    belief: Any
    task: Task  # the task as the belief sees it (recommend's `asked`); predictions use this one
    rule: AcceptanceRule
    rec: Recommendation  # `rec.task` is the task as shown
    fit: dict[str, Any]
    rec_id: str | None = None  # `--rec`
    start: Configuration | None = None  # `--start`
    lock: threading.Lock = field(default_factory=threading.Lock)  # the belief caches rows; one predict at a time
    cache: OrderedDict = field(default_factory=OrderedDict)  # config id -> predict answer
    context: dict[str, Any] | None = None
    models: dict[str, int] | None = None  # `known_models`, read once
    home: Any = None  # the store, for the runs behind each model
    offered: list[str] = field(default_factory=list)  # `commands.offered_models`: the models the page offers


@dataclass(frozen=True)
class Live:
    """A belief given to the session in place of a fit it loads: `key` stands for the fit's seed key in the id of a
    made up task, so the same state asks the same question, and `fit` is the block the page shows. `recorded(type,
    repo)` gives the configurations the runs behind the belief used, and `own_runs` counts those runs, in place of
    what the store of today's runs says."""

    belief: Any
    key: str
    fit: dict[str, Any]
    home: Any = None  # the root folder of the application, where the config file is
    recorded: Any = None  # (task type, repo) -> [Configuration]
    own_runs: int | None = None


# The members of a fitted state that the carried search reads (`recommend.search`: `searchable`, `objective_for`,
# `Tables`). `tests/ui/test_ui_search.py` checks the list against the search's source.
SEARCH_READS = frozenset({"heads", "_task_parts", "_cached", "_score_support", "score_info", "effort_for",
                          "price_offsets", "seat_rule"})


class WithDraws:
    """A live belief as the carried calculation reads a fit. It gives the reads of the contract's `LiveBelief`, and
    the joint draws under the two names `recommend.engine` takes them by, `_predict_many` and `success_draws`, both
    from `predict_with_draws`, so the bands, medians and rescue cost come from the belief's own draws.

    Where the live belief has a `state`, the fit that it reads (`contracts.interfaces.LiveBelief`), the members of it
    that the carried search reads (`SEARCH_READS`) are taken from it as `route` takes them, `getattr(live, "state",
    live)`, so the search runs on that fitted state as the carried builder runs it. Nothing else of the belief or its
    state is reached. With no state, as with the fake, the search does not run."""

    def __init__(self, live: Any) -> None:
        self.live = live

    def __getattr__(self, name: str) -> Any:
        live = self.__dict__.get("live")  # read so, for a lookup before `__init__` has set it
        core = getattr(live, "state", live)
        if name in SEARCH_READS and core is not live:
            return getattr(core, name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def predict(self, task: Any, config: Any, rule: Any = None, *, rescue_usd: float | None = None,
                factors: Any = ()) -> Any:
        return self.live.predict(task, config, rule, rescue_usd=rescue_usd, factors=factors)

    def predict_many(self, task: Any, configs: Any, rule: Any = None, *, rescue_usd: float | None = None,
                     factors: Any = ()) -> list[Any]:
        return self.live.predict_many(task, configs, rule, rescue_usd=rescue_usd, factors=factors)

    def predict_with_draws(self, task: Any, configs: Any, rule: Any = None, *, rescue_usd: float | None = None,
                           factors: Any = ()) -> list[tuple[Any, dict]]:
        return self.live.predict_with_draws(task, configs, rule, rescue_usd=rescue_usd, factors=factors)

    def _predict_many(self, task: Any, configs: Any, rule: Any, rescue_usd: float | None,
                      factors: Any = ()) -> list[tuple[Any, dict]]:
        return self.predict_with_draws(task, list(configs), rule, rescue_usd=rescue_usd, factors=factors)

    def success_draws(self, task: Any, configs: Any, rule: Any = None, *, factors: Any = ()) -> list[Any]:
        return [d["g"] for _, d in self.predict_with_draws(task, list(configs), rule, factors=factors)]

    def lookahead(self, task: Any, explore: Any, goal: Any, candidates: Any, rule: Any = None, *,
                  rescue_usd: float | None = None) -> Any:
        return self.live.lookahead(task, explore, goal, candidates, rule, rescue_usd=rescue_usd)

    def conditioned(self, task: Any, config: Any, rule: Any = None, rescue_usd: float | None = None) -> "WithDraws":
        return WithDraws(self.live.conditioned(task, config, rule, rescue_usd))

    def support(self, task: Any) -> dict[str, int]:
        return self.live.support(task)

    def resolve_task(self, task: Any) -> tuple[Any, dict]:
        return self.live.resolve_task(task)

    def task_notes(self, task: Any) -> list[str]:
        return self.live.task_notes(task)


# ---------------------------------------------------------------- start
def rec_task(stored: dict[str, Any], args: argparse.Namespace) -> tuple[Task, bool]:
    """A stored recommendation's task, with the task flags given on top. Its id counts as the user's only
    when it is not one `recommend` made up, so the belief sees the same question."""
    t = stored.get("task") if isinstance(stored.get("task"), dict) else {}
    d = {k: t[k] for k in TASK_KEYS if t.get(k) is not None}
    tid = str(t.get("id") or "")
    given = bool(tid) and not MADE_UP_TASK_ID.match(tid)
    if given:
        d["id"] = tid
    return C.task_from_dict(d, overrides=args), given


def asked_task(task: Task, id_given: bool, belief: Any, rule: AcceptanceRule, configs: list,
               key: str | None = None) -> Task:
    """The task as `recommend` asks the belief: the user's when they named it, else `commands.question_task`
    keyed as `recommend` keys it, by `commands.question_key(belief)` once `recommend` has it (0.2.1:
    the fit's input seed key, so identical fits agree), else by the fit id as in 0.2.0. A `key` given is used
    in their place: a live belief has no fit."""
    if id_given:
        return task
    if key is not None:
        return C.question_task(task, key, rule, configs)
    key_of = getattr(C, "question_key", None)
    return C.question_task(task, key_of(belief) if callable(key_of) else belief.fit_id, rule, configs)


def offered_kw(models: list[str]) -> dict[str, Any]:
    """`offered=` for `engine.recommend` when it takes it (0.2.2), so the builder asks what `recommend` asks."""
    import inspect

    return {"offered": models} if "offered" in inspect.signature(engine.recommend).parameters else {}


def build_session(args: argparse.Namespace, live: Live | None = None) -> tuple[Session | None, int]:
    """The session, or None and the exit code after the message `recommend` would print. With `live`, its belief is
    used, no fit is loaded, and `--fit` and `--rec` are not read."""
    home = live.home if live is not None and live.home is not None else home_dir(getattr(args, "home", None))
    now = storeread.now_local()
    stored = None
    try:
        if live is None and getattr(args, "rec", None):
            stored = storeread.load_rec(home, args.rec)
            if stored is None:
                raise C.NotFound(f"recommendation {args.rec} not found in {home / 'recs'}")
            task, id_given = rec_task(stored, args)
            ref = stored.get("reference") or {}
            if not getattr(args, "usual", None) and ref.get("from") == "flag":
                args.usual = (ref.get("config") or {}).get("id")
            goal = (stored.get("goal") or {}).get("choice")
            if not getattr(args, "goal", None) and isinstance(goal, str) and goal.startswith("p"):
                args.goal = goal
        else:
            task, id_given = C.task_from_args(args)
        conf = Conf.load(home)
        if stored is not None and not (getattr(args, "rule", None) or getattr(args, "target", None)) \
                and isinstance(stored.get("rule"), dict):
            rule = AcceptanceRule.from_dict(stored["rule"])
        else:
            rule = C.rule_from_args(args, conf)
        spend, cap = C.budget(home, conf)
        settings = C.settings_from(conf, args, spend, cap)
        models = C.model_list(getattr(args, "models", None))
        offered = C.offered_models(conf, models)
    except C.NotFound as exc:
        return None, fail(str(exc), EXIT_NOT_FOUND)
    except ValueError as exc:
        return None, fail(str(exc))
    if live is not None:
        belief, key = WithDraws(live.belief), live.key
    else:
        fit_id, key = getattr(args, "fit", None), None
        if stored is not None and not fit_id:  # the recommendation's own fit while it is kept, else the latest
            fit_id = (stored.get("fit") or {}).get("id")
            if fit_id and not (home / "fits" / str(fit_id)).is_dir():
                print(f"warning: {args.rec} was made with fit {fit_id}, which is no longer kept; using the latest fit",
                      file=sys.stderr)
                fit_id = None
        belief, code = C.load_belief(home, fit_id)
        if belief is None:
            return None, code
    try:  # `recommend.commands.recommend`, step for step
        usual, usual_from = C.resolve_usual(home, conf, task, getattr(args, "usual", None), models)
        if live is not None and live.recorded is not None:
            recorded = list(live.recorded(task.type, task.repo))
        else:
            recorded = [c for c, _ in storeread.recorded_configs(home, task.type, task.repo)[0]]
        if usual_from == "default" and recorded:
            asked = asked_task(task, id_given, belief, rule, recorded, key)
            best = C.reference_for(belief, asked, rule, recorded, models)
            if best is not None:
                usual, usual_from = best, "recorded"
        user = [C.workflow_file_config(p, usual) for p in getattr(args, "workflow", None) or []]
        configs = C.candidate_configs(task, usual, conf, models, user + C.store_user_configs(home, usual), recorded)
        asked = asked_task(task, id_given, belief, rule, [usual, *(c for c, _ in configs)], key)
        rec = engine.recommend(belief, asked, rule, usual=usual, usual_from=usual_from, configs=configs,
                               settings=settings, diff=C.diff_fn(), keep=[*(u.id for u in user),
                                                                        *(r.id for r in recorded)],
                               own_runs=storeread.own_runs(home) if live is None or live.own_runs is None
                               else live.own_runs, **offered_kw(offered))
        rec.task = task
        start = None
        if getattr(args, "start", None):
            start = rec_config(rec, args.start) or storeread.find_config(home, args.start)
            if start is None:
                raise C.NotFound(f"configuration {args.start} not found in this recommendation, earlier "
                                 f"recommendations or stored runs")
    except C.NotFound as exc:
        return None, fail(str(exc), EXIT_NOT_FOUND)
    except ValueError as exc:
        return None, fail(str(exc))
    fit = dict(live.fit) if live is not None else {**C.fit_info(belief, now),
                                                    "runs": int(getattr(belief, "n_runs", 0) or 0)}
    return Session(belief, asked, rule, rec, fit, rec_id=None if live is not None else getattr(args, "rec", None),
                   start=start, home=home, offered=offered), EXIT_OK


def rec_config(rec: Recommendation, cfg_id: str) -> Configuration | None:
    """A configuration of the recommendation by id: a candidate (every choice is one), the reference or the
    rescue workflow."""
    found = rec.by_id(cfg_id)
    if found is not None:
        return found.config
    for cfg in (rec.usual.config, rec.rescue_config):
        if cfg is not None and cfg.id == cfg_id:
            return cfg
    return None


# ---------------------------------------------------------------- catalog
def fit_models(belief: Any) -> dict[str, int]:
    """Models the fit has a node for, with the most runs any head has behind that node."""
    design = getattr(belief, "design", None)
    support = (design.get("support") if isinstance(design, dict) else None) or {}
    out: dict[str, int] = {}
    for head in support.values():
        for node, val in (head or {}).items():
            if isinstance(node, str) and node.startswith("model:"):
                n = int(val[0]) if isinstance(val, (list, tuple)) and val else 0
                out[node[len("model:"):]] = max(out.get(node[len("model:"):], 0), n)
    return out


def rec_configs(rec: Recommendation) -> list[Configuration]:
    return [rec.usual.config, *(c.config for c in rec.candidates)]


def known_models(session: Session) -> dict[str, int]:
    """Model id -> runs the fit has behind it, for the offered models (0.2.2: `recommend`'s list, so a retired
    model is not offered), in offered order; without a list, the fit's models and any a candidate uses."""
    if session.models is None:
        fit = fit_models(session.belief)
        if session.offered:
            out = {m: fit.get(m, 0) for m in session.offered}
        else:
            out = fit
            for cfg in rec_configs(session.rec):
                for s in cfg.settings.values():
                    out.setdefault(s.model, 0)
        session.models = out
    return session.models


def retired_ids(rec: Recommendation) -> dict[str, list[str]]:
    return dict(getattr(rec, "retired", None) or {})


def recorded_runs(home: Any) -> list[tuple[Configuration, int]]:
    """Every configuration the store's runs used, with its number of runs (one run document read per
    configuration, as `storeread.recorded_configs` reads them)."""
    from collections import Counter

    if home is None:
        return []
    counts: Counter = Counter()
    run_of: dict[str, str] = {}
    for row in storeread.run_rows(home):
        cfg = row.get("config")
        if cfg:
            counts[str(cfg)] += 1
            if row.get("run"):
                run_of[str(cfg)] = str(row["run"])
    out = []
    for cfg_id, n in counts.items():
        doc = storeread.read_json(home / "runs" / run_names.file_name(run_of[cfg_id])) if cfg_id in run_of else None
        conf = doc.get("run", {}).get("configuration") if isinstance(doc, dict) else None
        cfg = storeread.config_from_any(conf) if conf else None
        if cfg is not None:
            out.append((cfg, n))
    return out


def runs_behind(home: Any) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """(by model: `{total, by_role, by_effort}`, by role: runs) from the user's recorded runs. A run counts
    once per model, once per (model, role), once per (model, role, effort) and once per role."""
    models: dict[str, dict[str, Any]] = {}
    roles: dict[str, int] = {}
    for cfg, n in recorded_runs(home):
        used: set[tuple[str, str, str]] = set()
        for p in cfg.workflow.pieces:
            s = cfg.settings.get(p.id)
            if s is not None and s.model:
                used.add((s.model, p.role, s.effort or ""))
        for role in {p.role for p in cfg.workflow.pieces}:
            roles[role] = roles.get(role, 0) + n
        for model in {m for m, _, _ in used}:
            m = models.setdefault(model, {"total": 0, "by_role": {}, "by_effort": {}})
            m["total"] += n
            for role in {r for mm, r, _ in used if mm == model}:
                m["by_role"][role] = m["by_role"].get(role, 0) + n
            for _, role, effort in (u for u in used if u[0] == model):
                e = m["by_effort"].setdefault(role, {})
                e[effort] = e.get(effort, 0) + n
    return models, roles


def catalog(session: Session) -> dict[str, Any]:
    from ..workflows.format import KNOWN_ROLES, catalog as shapes
    from ..workflows.models import DEFAULT_EFFORTS, efforts_for, family_of, harness_for, sort_efforts

    seen = [s for cfg in rec_configs(session.rec) for s in cfg.settings.values()]
    harnesses = list(dict.fromkeys([*DEFAULT_EFFORTS, *(s.harness for s in seen)]))
    behind, role_runs = runs_behind(session.home)
    empty = {"total": 0, "by_role": {}, "by_effort": {}}
    order = {m: i for i, m in enumerate(known_models(session))}
    models = sorted(order, key=lambda m: (-behind.get(m, empty)["total"], order[m]))
    by_harness = {h: list(efforts_for(h)) for h in harnesses}
    efforts = sort_efforts([e for v in by_harness.values() for e in v] + [s.effort for s in seen])
    return {
        "harnesses": harnesses,
        "models": [{"id": m, "family": family_of(m), "harness": harness_for(m),
                    "runs_behind": behind.get(m, empty)} for m in models],
        "efforts": list(efforts),
        "efforts_by_harness": by_harness,
        "roles": [{"id": r, "runs": role_runs.get(r, 0)} for r in dict.fromkeys([*KNOWN_ROLES, *role_runs])],
        "shapes": [{"id": wf.id, "title": wf.title,
                    "pieces": [{"id": p.id, "role": p.role, "width": p.width} for p in wf.pieces],
                    "edges": [list(e) for e in wf.edges],
                    "gates": [g.to_dict() for g in wf.control.gates],
                    "workflow": wf.to_dict()} for wf in shapes().values()],
    }


# ---------------------------------------------------------------- the context
def within_bands(bands: dict[str, Any], rescue: Any) -> dict[str, Any]:
    """`bands` with `p_accepted_within`, mapped end by end from the chance band (`g + (1 - g) p_fix` is
    increasing in `g`, as `Recommendation.within` reads its interval)."""
    chance = bands.get("chance") if isinstance(bands, dict) else None
    if not isinstance(chance, dict):
        return bands

    def f(g: Any) -> float | None:
        return None if g is None else r6(accepted_within(float(g), rescue))

    return {**bands, "p_accepted_within": {lv: [f(v[0]), f(v[1])] for lv, v in chance.items()}}


def numbers_of(rec: Recommendation, pred: Any) -> dict[str, Any]:
    """`Recommendation.numbers()` with the `p_accepted_within` band and the belief's chance, as an edited prediction
    has it, so the page never reads the chance from the middle of a band (with no rescue it has nothing else)."""
    n = rec.numbers(pred)
    return {**n, "bands": within_bands(n["bands"], rec.rescue), "chance": rec.chance(pred)}


def candidate_entry(rec: Recommendation, c: Any) -> dict[str, Any]:
    return {"config": c.config.to_dict(), "label": rec.label(c.config), "numbers": numbers_of(rec, c.prediction),
            "origin": c.origin, **rec.search_fields(c.config.id)}


def rescue_entry(session: Session, cfg: Configuration) -> dict[str, Any]:
    """The rescue workflow as a candidate when the search did not offer it (0.2.3): predicted as a
    candidate is, under the recommendation's task, rule and rescue, with origin `rescue`."""
    rec = session.rec
    bands: dict[str, Any] = {}
    preds, medians = engine.predict_with_medians(session.belief, session.task, [cfg], session.rule, rec.rescue, bands)
    view = with_numbers(rec, medians=medians, bands=bands)
    return {"config": cfg.to_dict(), "label": rec.label(cfg), "numbers": numbers_of(view, preds[0]),
            "origin": "rescue", **rec.search_fields(cfg.id)}


def context_payload(session: Session) -> dict[str, Any]:
    """`GET /api/context` (spec 02, `builder`), built once per session."""
    if session.context is not None:
        return session.context
    rec = session.rec
    core = rec.payload()
    choices = []
    for ch in core["choices"]:
        c = rec.by_id(ch["config"])
        choices.append({**ch, "bands": within_bands(ch["bands"], rec.rescue),
                        "configuration": c.config.to_dict() if c is not None else None})
    reference = {k: v for k, v in core["reference"].items() if k != "prediction"}
    reference["numbers"] = numbers_of(rec, rec.usual.prediction)
    retired = retired_ids(rec)  # 0.2.2: a workflow on a retired model is the reference at most, never a candidate
    offer = [c for c in rec.candidates if c.config.id not in retired]
    top = offer[:TOP_CANDIDATES]
    ids = {c.config.id for c in top}
    # every option's workflows (the pair's exploration one too) and the rescue workflow, whatever the cutoff
    wanted = {rec.usual.config.id, *(i for ch in core["choices"]
                                     for i in (ch["config"], *ch.get("members", ()), ch.get("explore_config")) if i)}
    if rec.rescue_config is not None:
        wanted.add(rec.rescue_config.id)
    top += [c for c in offer[TOP_CANDIDATES:]
            if c.config.id not in ids and (c.origin in KEEP_ORIGINS or c.config.id in wanted)]
    candidates = [candidate_entry(rec, c) for c in top]
    fix = rec.rescue_config
    if fix is not None and fix.id not in retired and rec.by_id(fix.id) is None:
        candidates.append(rescue_entry(session, fix))
    session.context = {
        "schema": SCHEMA,
        "task": C.task_block(rec.task, session.belief),
        "rule": core["rule"],
        "fit": session.fit,
        "rec": session.rec_id,
        "goal_config_id": rec.goal.config.id,
        "rescue": core["rescue"],
        "reference": reference,
        "choices": choices,
        "candidates": candidates,
        "catalog": catalog(session),
        "start": session.start.to_dict() if session.start is not None else None,
        "own_runs": rec.own_runs,  # 0.2.3: the user's recorded runs; 0 leads each run cost with the typical run
    }
    return session.context


def with_numbers(rec: Recommendation, **by_id: dict[str, Any]) -> Recommendation:
    """The recommendation with more medians (and bands) by config id, so `numbers()` formats a new prediction
    exactly as it formats a candidate's."""
    changes = {k: {**getattr(rec, k), **v} for k, v in by_id.items() if v and hasattr(rec, k)}
    return dataclasses.replace(rec, **changes) if changes else rec
