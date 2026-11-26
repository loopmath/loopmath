"""Handlers for recording commands, status and report (design/0.1/02-commands.md, sections 3 and 5).

Each handler prints a short terminal summary, or exactly one JSON object with
`--json` (`schema` first). Exit codes: 0 ok, 1 user error, 2 not found,
4 store locked for more than 30 s.
"""

from __future__ import annotations

import argparse
import copy
import functools
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

from ..ocp import finite
from ..ocp.conformance import SIMULATE_KEY
from ..output import (EXIT_LOCKED, EXIT_NOT_FOUND, EXIT_OK, EXIT_USER, emit_json, fmt_time, fmt_usd, html_path,
                      write_html)
from ..taskmodel import BUILTIN_FEATURES, HORIZON_KEY, FeatureSet, horizon_value, parse_horizon
from ..types import TASK_TYPE_IDS, TIERS, AcceptanceRule, Configuration, Setting, Signal, Task
from . import run_names
from . import runs as R
from .config import KNOWN_ROOTS, ConfigError, coerce, split_key
from .home import DollarsPastFloat, EndBeforeStart, FlowChanged, NotFound, Store, StoreError, ValidationFailed
from .ids import new_id, normalize_ts, now_iso, observed_iso, parse_since, parse_ts
from .lock import StoreLocked

VERDICTS = ("accept", "reject", "pass", "fail", "error")


class UserError(StoreError):
    pass


def _schema(name: str) -> str:
    return f"loopmath.{name}/1"


def handler(schema: str) -> Callable:
    """Map store exceptions to exit codes; with --json, errors are one JSON object too."""

    def wrap(fn: Callable[[argparse.Namespace], int]) -> Callable[[argparse.Namespace], int]:
        @functools.wraps(fn)
        def run(args: argparse.Namespace) -> int:
            try:
                return fn(args)
            except StoreLocked as exc:
                return _error(args, schema, str(exc), EXIT_LOCKED)
            except (NotFound, EndBeforeStart) as exc:  # An end before the start exits 2 too
                return _error(args, schema, str(exc), EXIT_NOT_FOUND)
            except ValidationFailed as exc:
                return _error(args, schema, str(exc), EXIT_USER, validation=exc.result)
            except (StoreError, ConfigError, ValueError) as exc:  # a ValueError may carry its code (--since 3m exits 2)
                return _error(args, schema, str(exc), getattr(exc, "exit_code", EXIT_USER))

        return run

    return wrap


def _error(args: argparse.Namespace, schema: str, message: str, code: int, **extra: Any) -> int:
    print(f"error: {message}", file=sys.stderr)
    if extra.get("validation"):
        for e in extra["validation"].get("errors", [])[:20]:
            print(f"  {e.get('code', '')} {e.get('path', '')} {e.get('message', '')}".rstrip(), file=sys.stderr)
    if getattr(args, "json", False):
        emit_json(_schema(schema), {"ok": False, "error": message, "exit": code, **extra})
    return code


def _store(args: argparse.Namespace) -> Store:
    store = Store(getattr(args, "home", None))
    for path in (store.home, *store.home.parents):  # the nearest existing folder on the way must be a folder
        if path.exists():
            if not path.is_dir():
                where = "it" if path == store.home else f"{path} on its path"
                raise UserError(f"the store path {store.home} is not a folder: {where} is a file; point --home or "
                                "LOOPMATH_HOME at a folder")
            break
    return store


def _out(args: argparse.Namespace, schema: str, payload: dict[str, Any], lines: list[str]) -> int:
    if args.json:
        emit_json(_schema(schema), payload)
    else:
        for line in lines[:25]:
            print(line)
    return EXIT_OK


def _count(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _money(usd: float | None, tokens: float | int | None) -> str:
    u = "unknown" if usd is None else fmt_usd(usd)
    t = "unknown tokens" if tokens is None else f"{int(tokens):,} tokens"
    return f"{u}, {t}"


def _outcome_word(z: float | None) -> str:
    return "accepted" if z == 1 else "not accepted" if z == 0 else "unknown so far"


# ================================================================ run start
def _features(pairs: list[str], features: FeatureSet | None = None) -> dict[str, str]:
    raw: dict[str, str] = {}
    for p in pairs or []:
        if "=" not in p:
            raise UserError(f"--feature takes K=V, got {p!r}")
        k, v = p.split("=", 1)
        raw[k] = v
    return (features or BUILTIN_FEATURES).store(raw)


# What recommend's task block adds to the task for the view; a run never stores them. The horizon and the
# inherited values come back as features (rec_features).
REC_TASK_VIEW = ("group_chain", "support", "horizon", "inherited_features", "notes")


def rec_features(rec: dict[str, Any] | None, task_type: Any, repo: Any) -> dict[str, str]:
    """What a stored recommendation priced its task with beyond the given features: the horizon it
    used (given, or inherited from the fit) and the values the fit filled in. A run started from it
    keeps them, as it keeps its rule (`rec_rule`). Empty for a task of another type or repo."""
    block = (rec or {}).get("task")
    if not isinstance(block, dict) or block.get("type") != task_type or block.get("repo") != repo:
        return {}
    out = {str(k): str(v) for k, v in (block.get("inherited_features") or {}).items()}
    h = block.get("horizon") if isinstance(block.get("horizon"), dict) else {}
    if h.get("from") not in (None, "none"):
        out[HORIZON_KEY] = horizon_value(h.get("seconds")) or "none"
    return out


def task_from_args(args: argparse.Namespace, org: str | None, loaded: dict[str, Any] | None = None,
                   features: FeatureSet | None = None, rec: dict[str, Any] | None = None) -> Task:
    """The task from --task-file, or from `loaded` (a stored recommendation, for --choice), then the flags.
    With a recommendation (`loaded`, or `rec` for plain --rec) the features it priced fill the keys the
    task and the flags leave out (`rec_features`). Declared values are stored raw (`FeatureSet.store`)."""
    data: dict[str, Any] = {}
    priced_by = loaded if loaded is not None else rec  # the recommendation, never the task file
    source = loaded  # what the task is read from: the recommendation (--choice) or the task file
    if loaded is not None:
        data = dict(loaded.get("task") if isinstance(loaded.get("task"), dict) else loaded)
    elif args.task_file:
        try:
            source = from_file = finite.loads(Path(args.task_file).expanduser().read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise NotFound(f"no task file {args.task_file}") from None
        except finite.NotFinite as exc:
            raise UserError(f"{args.task_file}: {exc}") from None
        except ValueError as exc:
            raise UserError(f"{args.task_file}: not JSON: {exc}") from None
        if not isinstance(from_file, dict):
            raise UserError(f"{args.task_file}: a task is a JSON object")
        data = dict(from_file.get("task") if isinstance(from_file.get("task"), dict) else from_file)
    if isinstance(source, dict) and isinstance(source.get("task"), dict):  # a recommendation's task block
        for key in REC_TASK_VIEW:
            data.pop(key, None)
    for key, attr in (("type", "task_type"), ("repo", "repo"), ("subtype", "subtype"), ("title", "title"),
                      ("base_commit", "base_commit")):
        value = getattr(args, attr, None)
        if value:
            data[key] = value
    if not data.get("type") or not data.get("repo"):
        raise UserError("a task needs a type and a repo (--type T --repo R, or --task-file)")
    if data["type"] not in TASK_TYPE_IDS:
        raise UserError(f"task type {data['type']!r} is not one of {', '.join(TASK_TYPE_IDS)}")
    fs = features or BUILTIN_FEATURES
    given = data.get("features") if isinstance(data.get("features"), dict) else {}
    feats = fs.store(rec_features(priced_by, data["type"], data["repo"]))
    feats.update(fs.store(given or {}))
    feats.update(_features(args.feature, features))
    if getattr(args, "horizon", None) is not None:  # `none` is a given open-ended horizon (spec 04 section 1)
        try:
            parse_horizon(args.horizon)
        except ValueError as exc:
            raise UserError(f"--horizon: {exc}") from None
        feats[HORIZON_KEY] = horizon_value(args.horizon) or "none"
    data["features"] = feats
    data.setdefault("id", new_id("tsk"))
    if org and not data.get("org"):
        data["org"] = org
    data.setdefault("labeled_by", "orchestrator")
    data.pop("history", None)  # backlog lines carry it for the RQ1 runner; the run keeps the task only
    return Task.from_dict(data)


def _walk(obj: Any):
    stack = [obj]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            yield node
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)


def _config_in(obj: Any, cfg: str) -> dict[str, Any] | None:
    for node in _walk(obj):
        if node.get("id") == cfg and isinstance(node.get("workflow"), dict) and isinstance(node.get("settings"), dict):
            return node
    return None


def _as_config(data: dict[str, Any]) -> Configuration | dict[str, Any]:
    """A spec 03 Configuration when the dict has that shape (recs and plans), else the OCP configuration as stored."""
    if R.is_types_configuration(data):
        return Configuration.from_dict(data)
    return {k: v for k, v in data.items() if k not in ("source", "rec")}


def resolve_config(store: Store, value: str, rec: str | None) -> Configuration | dict[str, Any]:
    """A configuration id seen in a stored recommendation or a stored run; or a JSON file holding one."""
    path = Path(value).expanduser()
    if value.endswith(".json") and path.is_file():
        try:
            data = finite.loads(path.read_text(encoding="utf-8"))
        except finite.NotFinite as exc:
            raise UserError(f"{value}: {exc}") from None
        except ValueError as exc:
            raise UserError(f"{value}: not JSON: {exc}") from None
        if isinstance(data, dict) and isinstance(data.get("config"), dict):
            data = data["config"]
        if not isinstance(data, dict) or "workflow" not in data or "settings" not in data:
            raise UserError(f"{value} does not hold a configuration (workflow and settings)")
        if R.is_types_configuration(data) and not data.get("id"):
            from ..workflows.ids import config_id

            cfg = Configuration.from_dict({**data, "id": "cfg_pending"})
            data = {**data, "id": config_id(cfg.workflow, cfg.settings)}
        return _as_config(data)
    if rec:
        payload = store.rec(rec)
        if payload is None:
            raise NotFound(f"no recommendation {rec} in {store.home}")
        found = _config_in(payload, value)
        if found:
            return _as_config(found)
    for _, payload in store.recs():
        found = _config_in(payload, value)
        if found:
            return _as_config(found)
    for row in reversed(list(store.runs(config=value))):
        try:
            doc = store._read(row["run"])
        except NotFound:
            continue
        cfg = (doc.get("run") or {}).get("configuration")
        if isinstance(cfg, dict) and cfg.get("id") == value:
            return _as_config(cfg)
    raise NotFound(f"configuration {value} is not in any stored recommendation or run; "
                   "pass --rec REC, a configuration JSON file, or --workflow FILE.toml (with --set for unset pieces)")


def _load_workflow(value: str, home: Path):
    """A file, a catalog name or a user workflow in the store, as a `WorkflowFile` (with any file settings)."""
    from ..workflows import format as wf_format

    path = Path(value).expanduser()
    if path.is_file():
        return wf_format.load_workflow_file(path)
    shapes = wf_format.catalog()
    if value in shapes:
        return wf_format.WorkflowFile(workflow=shapes[value])
    user = home / "workflows" / f"{value}.toml"
    if user.is_file():
        return wf_format.load_workflow_file(user)
    raise NotFound(f"no workflow file or catalog workflow named {value!r}")


def parse_set(items: list[str]) -> dict[str, Setting]:
    out: dict[str, Setting] = {}
    for item in items or []:
        if "=" not in item:
            raise UserError(f"--set takes PIECE=HARNESS:MODEL:EFFORT, got {item!r}")
        piece, spec = item.split("=", 1)
        parts = spec.split(":")
        if len(parts) == 2:
            harness, model, effort = parts[0], parts[1], "default"
        elif len(parts) >= 3:
            harness, model, effort = parts[0], ":".join(parts[1:-1]), parts[-1]
        else:
            raise UserError(f"--set takes PIECE=HARNESS:MODEL:EFFORT, got {item!r}")
        if not piece or not harness or not model:
            raise UserError(f"--set takes PIECE=HARNESS:MODEL:EFFORT, got {item!r}")
        out[piece.strip()] = Setting(harness=harness.strip(), model=model.strip(), effort=effort.strip() or "default")
    return out


def parse_labels(items: list[str] | None) -> dict[str, str]:
    """`--label KEY=VALUE`, repeatable, into `run.labels` (OCP string labels)."""
    out: dict[str, str] = {}
    for item in items or []:
        key, sep, value = item.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not key or not value:
            raise UserError(f"--label takes KEY=VALUE, such as config=new; got {item!r}")
        if len(value) > 500:
            raise UserError(f"--label {key}: a label value is at most 500 characters")
        if out.get(key, value) != value:
            raise UserError(f"--label {key} is given twice, as {out[key]!r} and {value!r}")
        out[key] = value
    return out


def config_from_workflow(value: str, sets: list[str], home: Path) -> Configuration:
    """The file's `[settings.<piece>]` first, `--set` overriding per piece; `--set` is needed only for
    the pieces the file leaves unset. The id is the workflows module's, as `workflows validate` prints it."""
    from ..workflows.ids import make_config

    wf_file = _load_workflow(value, home)
    wf = wf_file.workflow
    given = parse_set(sets)
    pieces = [p.id for p in wf.pieces]
    unknown = [p for p in given if p not in pieces]
    if unknown:
        raise UserError(f"workflow {wf.id} has no piece(s) {', '.join(unknown)} (pieces: {', '.join(pieces)})")
    settings = {**wf_file.settings, **given}
    missing = [p for p in pieces if p not in settings]
    if missing:
        raise UserError(f"no setting for piece(s) {', '.join(missing)}: the workflow leaves them unset, "
                        "so give --set PIECE=HARNESS:MODEL:EFFORT for each")
    return make_config(wf, settings)


def _rec_picks(store: Store, rec: str) -> str:
    """The configuration ids a stored recommendation offers, for an error that lacks --config."""
    payload = store.rec(rec) or {}

    def cfg(node: Any) -> str | None:
        c = node.get("config") if isinstance(node, dict) else None
        return c if isinstance(c, str) else c.get("id") if isinstance(c, dict) else None

    explore = payload.get("exploration") or {}
    picks = [("goal", cfg(payload.get("goal"))), ("usual", cfg(payload.get("usual")))]
    picks += [(f"exploration {k}", cfg((explore.get(k) or {}).get("candidate"))) for k in ("best_value", "max_gain")]
    named = [f"{label} {cid}" for label, cid in picks if cid]
    return f" ({rec} offers {', '.join(named)})" if named else ""


def _model_id(model: Any) -> Any:
    return (model.get("id") or model.get("raw")) if isinstance(model, dict) else model


def piece_settings(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Each piece in workflow order with its setting, so an orchestrator never reads the configuration."""
    settings = cfg.get("settings") or {}
    out = []
    for piece in (cfg.get("workflow") or {}).get("pieces") or []:
        s = settings.get(piece.get("id")) or {}
        out.append({"piece": piece.get("id"), "role": piece.get("role"), "width": piece.get("width", 1),
                    "harness": s.get("harness"), "model": _model_id(s.get("model")), "effort": s.get("effort")})
    return out


def config_label(cfg: dict[str, Any]) -> str:
    """'implement_review: claude-opus-5-5/high, gpt-6-astra/xhigh', with each piece's width when it runs more than
    one agent ('best_of_n: 2 x gpt-5.6-sol/xhigh'), as the recommender's choices and the pages write it (0.2.1)."""
    parts = [f"{p['width']} x {p['model']}/{p['effort']}" if (p.get("width") or 1) > 1 else f"{p['model']}/{p['effort']}"
             for p in piece_settings(cfg) if p["model"]]
    return f"{(cfg.get('workflow') or {}).get('id')}: " + ", ".join(parts)


def _open_run(store: Store, args: argparse.Namespace, task: Task, cfg: Any, *, source: str, slate: str | None,
              rule: Any, base_commit: str | None, started_at: str | None = None) -> dict[str, Any]:
    """Store one run and its before-receipt; the run start JSON for it."""
    run = store.new_run(task, cfg, source=source, rec=args.rec, slate=slate, rule=rule, base_commit=base_commit,
                        started_at=started_at)
    doc = store.run_doc(run)
    stored = doc["run"]["configuration"]
    cfg_id = stored["id"]
    requested = cfg.id if isinstance(cfg, Configuration) else (cfg or {}).get("id")
    if requested and requested != cfg_id:  # the stored id is always the canonical hash (E190)
        print(f"note: configuration {requested} is recorded under its canonical id {cfg_id}", file=sys.stderr)
    receipt: dict[str, Any] = {"receipt": None, "reason": "no --rec"}
    if args.rec:
        from .finish import before_receipt

        receipt = before_receipt(store, doc, args.rec, task=task,
                                 config=cfg if isinstance(cfg, Configuration) else None, rule=rule)
        if receipt["receipt"] is None:
            print(f"note: no receipt: {receipt['reason']}", file=sys.stderr)
    return {"run": run, "slate": slate, "path": str(store.run_path(run)), "config": cfg_id,
            "config_requested": requested if requested and requested != cfg_id else None,
            "task": doc["run"].get("task", {}).get("id"), "rule": rule.name, "source": source,
            "label": config_label(stored), "pieces": [n.get("id") for n in doc.get("nodes") or []],
            "piece_settings": piece_settings(stored), "receipt": receipt}


def _choice_members(payload: dict[str, Any], choice: dict[str, Any]) -> list[tuple[str, str]]:
    """(configuration id, source) per run of a choice. A configuration is `usual` only when it is the
    reference and the reference is the user's habit (recommend/2 `reference.kind`); a pair's second
    member is the exploration pick."""
    ref = payload.get("reference") or {}
    ref_cfg = ref.get("config")
    ref_id = ref_cfg.get("id") if isinstance(ref_cfg, dict) else ref_cfg
    habit = ref.get("kind") == "usual"
    members = [m for m in choice.get("members") or [choice.get("config")] if m]
    if not members:
        raise UserError(f"choice {choice.get('key')!r} names no configuration")
    first = (members[0], "usual" if habit and members[0] == ref_id else "alternative")
    return [first] + ([(m, "exploration") for m in members[1:]] if choice.get("key") == "pair" else [])


def rec_rule(args: argparse.Namespace, payload: dict[str, Any] | None, conf: Any) -> AcceptanceRule:
    """The acceptance rule a run is judged by. For a run from a recommendation (`--rec`), the rule the
    recommendation was made for, as stored, so the receipt compares the prediction with an outcome
    under the same rule. `--rule NAME` replaces it on purpose. The configured default applies when
    there is no recommendation or it was stored without a rule."""
    if args.rule:
        return conf.rule(args.rule)
    stored = (payload or {}).get("rule")
    return AcceptanceRule.from_dict(stored) if isinstance(stored, dict) and stored.get("name") else conf.rule(None)


def start_choice(args: argparse.Namespace, store: Store, conf: Any, *, single: str | None = None,
                 started_at: str | None = None) -> dict[str, Any]:
    """`run start --rec REC --choice KEY`: the task from the recommendation, configurations and sources
    from the choice; a pair opens a slate with both runs. `single` is the error for a choice of several
    runs when the caller opens one (`run record`)."""
    if args.config or args.workflow or args.set or args.task_file:
        raise UserError("--choice takes the task and configuration from the recommendation; drop --task-file, "
                        "--config, --workflow and --set")
    if args.source:
        raise UserError("--choice sets the source itself; drop --source")
    if not args.rec:
        raise UserError("--choice KEY needs --rec REC, the recommendation it comes from")
    payload = store.rec(args.rec)
    if payload is None:
        raise NotFound(f"no recommendation {args.rec} in {store.home}")
    choices = [c for c in payload.get("choices") or [] if isinstance(c, dict)]
    choice = next((c for c in choices if c.get("key") == args.choice), None)
    if choice is None:
        keys = ", ".join(str(c.get("key")) for c in choices) or "none"
        raise UserError(f"{args.rec} has no choice {args.choice!r} (its choices: {keys})")
    members = _choice_members(payload, choice)
    if single and len(members) > 1:
        raise UserError(single)
    if len(members) > 1 and (args.slate or args.new_slate):
        raise UserError("a pair opens its own slate; drop --slate and --new-slate")
    task = task_from_args(args, conf.get("org") or None, loaded=payload, features=conf.features_or_builtin())
    configs = [(resolve_config(store, cfg_id, args.rec), source) for cfg_id, source in members]  # all found first
    slate = new_id("slt") if len(members) > 1 or args.new_slate else None
    if args.slate:
        if not any(True for _ in store.runs(slate=args.slate)):
            raise NotFound(f"no slate {args.slate}; start the first member with --new-slate")
        slate = args.slate
    rule = rec_rule(args, payload, conf)
    base = args.base_commit or getattr(task, "base_commit", None)
    runs = [_open_run(store, args, task, cfg, source=source, slate=slate, rule=rule, base_commit=base,
                      started_at=started_at) for cfg, source in configs]
    return {"choice": args.choice, "rec": args.rec, "task": runs[0]["task"], "slate": slate, "rule": rule.name,
            "runs": [{k: v for k, v in r.items() if k not in ("slate", "task", "rule")} for r in runs]}


def start_plain(args: argparse.Namespace, store: Store, conf: Any, *, started_at: str | None = None) -> dict[str, Any]:
    """`run start` from task flags or a task file, and --config or --workflow with --source."""
    if (getattr(args, "check", None) or getattr(args, "screen", None) or getattr(args, "arm", None)
            or getattr(args, "pair", None)):
        # Into a check or a screen: from the claim to the commit under one store lock, so a pair's second arm
        # sees the first arm's slate and joins it, and a second start of one arm takes the next pair or is refused.
        with store.lock():
            return _start_plain(args, store, conf, started_at=started_at)
    return _start_plain(args, store, conf, started_at=started_at)


def _start_plain(args: argparse.Namespace, store: Store, conf: Any, *, started_at: str | None = None) -> dict[str, Any]:
    if not args.source:
        raise UserError("give --source (usual, alternative, exploration, user_edit, habit or designed), "
                        "or --rec REC --choice KEY")
    labels = parse_labels(getattr(args, "label", None))
    claimed = screened = None
    if getattr(args, "screen", None):
        from ..screen import record as screens

        screened = screens.claim(store, args)  # points the task file and the slate at the screen's pair
    elif getattr(args, "check", None) or getattr(args, "arm", None) or getattr(args, "pair", None):
        from ..compare import checks

        if not getattr(args, "check", None):
            raise UserError("--arm and --pair record into a check or a screen: give --check CHK or --screen SCR too")
        checks.arm_settings(store, args)  # before the claim writes the pair's task file
        claimed = checks.claim(store, args)  # points the task file and the slate at the check's pair
    payload = store.rec(args.rec) if args.rec else None
    task = task_from_args(args, conf.get("org") or None, features=conf.features_or_builtin(), rec=payload)
    if args.rec and not args.config and not args.workflow:  # name the configurations the recommendation offers
        raise UserError(f"give --config CFG{_rec_picks(store, args.rec)}, or --workflow FILE.toml")
    if args.config:
        cfg: Any = resolve_config(store, args.config, args.rec)
    elif args.workflow:
        cfg = config_from_workflow(args.workflow, args.set, store.home)
    else:
        raise UserError("give --config CFG, or --workflow FILE.toml (with --set PIECE=HARNESS:MODEL:EFFORT "
                        "for the pieces it leaves unset)")
    slate = None
    if args.new_slate:
        slate = new_id("slt")
    elif args.slate:
        if not any(True for _ in store.runs(slate=args.slate)):
            raise NotFound(f"no slate {args.slate}; start the first member with --new-slate")
        slate = args.slate
    rule = rec_rule(args, payload, conf)
    out = _open_run(store, args, task, cfg, source=args.source, slate=slate, rule=rule,
                    base_commit=args.base_commit, started_at=started_at)
    if labels:
        store.tag_run(out["run"], labels=labels)
    if claimed is not None:
        warning = checks.commit(store, claimed, out["run"])
        if warning:
            print(f"warning: {warning}", file=sys.stderr)
        out["check"] = claimed
    if screened is not None:
        warning = screens.commit(store, screened, out["run"])
        if warning:
            print(f"warning: {warning}", file=sys.stderr)
        out["screen"] = screened
    return out


def check_flags_refused(args: argparse.Namespace, why: str) -> None:
    given = [flag for flag, attr in (("--check", "check"), ("--screen", "screen"), ("--arm", "arm"), ("--pair", "pair"),
                                     ("--label", "label")) if getattr(args, attr, None)]
    if given:
        raise UserError(f"{why}; {', '.join(given)} apply to a run that opens from task flags or a task file")


@handler("run.start")
def run_start(args: argparse.Namespace) -> int:
    store = _store(args)
    conf = store.config()
    if getattr(args, "choice", None):
        check_flags_refused(args, "--choice opens the runs of a recommendation")
        out = start_choice(args, store, conf)
        slate = out["slate"]
        lines = [f"{r['run']}  {r['label']} ({r['source']})" for r in out["runs"]] + ([slate] if slate else [])
        return _out(args, "run.start", out, lines)
    payload = start_plain(args, store, conf)
    lines = [payload["run"]] + ([payload["slate"]] if args.new_slate else [])
    return _out(args, "run.start", payload, lines)


# ================================================================ run attempt, artifact
def _self_session(harness: str) -> str:
    """Exact under Claude Code; outside it, the one Claude Code session in this folder active in the last
    minutes (a note on stderr says so); an error anywhere else, naming `run sessions`."""
    from ..logmatch.match import SESSIONS_HINT, SessionError, default_roots, resolve_session

    if harness != "claude-code":
        raise UserError("--session self names the Claude Code session running this command; "
                        f"for a {harness} attempt pass its session id ({SESSIONS_HINT})")
    notes: list[str] = []
    try:
        sid = resolve_session("self", "claude-code", cwd=os.getcwd(), roots=default_roots(), notes=notes)
    except SessionError as exc:
        raise UserError(str(exc)) from None
    for note in notes:
        print(f"note: {note}", file=sys.stderr)
    return sid


@handler("run.sessions")
def run_sessions(args: argparse.Namespace) -> int:
    """Recent Claude Code and Codex sessions in a folder, newest first, so a session id can be passed."""
    from ..logmatch.match import ACTIVE_S, default_roots, recent_sessions

    folder = Path(args.cwd).expanduser() if args.cwd else Path.cwd()
    if not folder.is_dir():
        raise NotFound(f"--cwd {args.cwd}: no such folder")
    if args.days <= 0 or args.limit < 1:
        raise UserError("--days and --limit take a number above 0")
    rows = recent_sessions(str(folder.resolve()), default_roots(), days=args.days)
    shown = rows[:args.limit]
    payload = {"cwd": str(folder.resolve()), "days": args.days, "sessions": shown, "more": len(rows) - len(shown)}
    if not rows:
        lines = [f"no Claude Code or Codex session ran in {folder.resolve()} in the last {args.days:g} day(s)"]
    else:
        lines = [f"sessions in {folder.resolve()}, last written first:"]
        for r in shown:
            active = " (active)" if r["active_s"] <= ACTIVE_S else ""
            lines.append(f"  {r['harness']:<11}  {r['session']}  started {fmt_time(r['started_at'])}, "
                         f"last written {fmt_time(r['last_at'])}{active}")
        if payload["more"]:
            lines.append(f"  and {payload['more']} more (--limit)")
        lines.append("pass one to run record or run attempt with --session ID (or --session PIECE=ID)")
    return _out(args, "run.sessions", payload, lines)


@handler("run.attempt")
def run_attempt(args: argparse.Namespace) -> int:
    store = _store(args)
    if args.end:
        status = args.status or "done"
        ended = store.end_attempt(args.run, args.end, status, normalize_ts(args.ended_at))
        return _out(args, "run.attempt", {"run": args.run, "attempt": args.end, "status": status,
                                          "ended_at": ended}, [args.end])
    if not args.piece:
        raise UserError("a new attempt needs --piece (or --end ATT to settle one)")
    setting = R.piece_setting(store.run_doc(args.run), args.piece) or {}  # the run's configuration for the piece
    model = setting.get("model")
    model = (model.get("raw") or model.get("id")) if isinstance(model, dict) else model  # as typed at run start
    harness, model = args.harness or setting.get("harness"), args.model or model
    missing = [f for f, v in (("--harness", harness), ("--model", model)) if not v]
    if missing:
        raise UserError(f"a new attempt needs {', '.join(missing)}: the run's configuration gives no "
                        f"{' or '.join(m[2:] for m in missing)} for piece {args.piece} (or --end ATT to settle one)")
    args.harness, args.model = harness, model
    if args.status or args.ended_at:
        raise UserError("--status and --ended-at settle an attempt; use them with --end ATT")
    session, session_from = args.session, None
    if session == "self":
        session, session_from = _self_session(args.harness), "self"
    if not args.cwd and not session:
        raise UserError("give --cwd (the agent's working folder) or --session, so the attempt can be matched to its log")
    cwd = str(Path(args.cwd).expanduser().resolve()) if args.cwd else None
    effort = args.effort or setting.get("effort")
    att = store.add_attempt(args.run, {
        "piece": args.piece, "harness": args.harness, "model": args.model, "effort": effort, "cwd": cwd,
        "session": session, "round": args.round, "cause": args.cause,
        "started_at": normalize_ts(args.started_at), "session_from": session_from,
    })
    payload = {"run": args.run, "attempt": att, "piece": args.piece, "session": session, "round": args.round}
    return _out(args, "run.attempt", payload, [att])


def _artifact_line(art: str, kind: str, path: str, run: str, by: str, version: Any) -> str:
    """`art_...: commit d0296af2c1 on run RUN, by ATT` (the id first, so a script can still take it)."""
    shown = path[:10] if kind == "commit" and R.HEX_RE.match(path.strip().lower()) else path
    return f"{art}: {kind} {shown} on run {run}, by {by}" + (f", version {version}" if isinstance(version, int)
                                                             and version > 1 else "")


@handler("run.artifact")
def run_artifact(args: argparse.Namespace) -> int:
    store = _store(args)
    art = store.add_artifact(args.run, {"kind": args.kind, "path": args.path, "by": args.by,
                                        "read_by": list(args.read_by or []), "supersedes": args.supersedes})
    doc = store.run_doc(args.run)
    version = next((a.get("version") for a in doc.get("artifacts") or [] if a.get("id") == art), None)
    return _out(args, "run.artifact", {"run": args.run, "artifact": art, "version": version},
                [_artifact_line(art, args.kind, args.path, args.run, args.by, version)])


# ================================================================ run finish, import
def _finish_lines(res: dict[str, Any]) -> list[str]:
    m = res["matched"]
    c = res["cost"]
    known = f"; {fmt_usd(c['usd_known'])} known" if c["usd"] is None and c.get("usd_known") is not None else ""
    lines = [f"run {res['run']} finished",
             f"cost: {_money(c['usd'], c['tokens'])}"
             + (f" ({_count(c['attempts_not_costed'], 'attempt')} without dollars{known})" if c["attempts_not_costed"] else ""),
             f"matched: {m['verified']} verified, {m['heuristic']} heuristic, {len(m['unmatched'])} unmatched"]
    for s in res.get("shared") or []:  # A session that several attempts name
        names = s["attempts"]
        both = f"{', '.join(names[:-1])} and {names[-1]}" if len(names) > 1 else ", ".join(names)
        how = "its cost is split" if s.get("split") else "its cost is counted once in the run total"
        lines.append(f"  session {s['session']} is shared by attempts {both}; {how}")
    for u in m["unmatched"][:8]:
        lines.append(f"  unmatched {u['attempt']}: {u['reason']}")
    warnings = res["validation"]["warnings"]
    lines.append(f"validation: ok, {_count(len(warnings), 'warning')}")
    for w in warnings[:5]:
        lines.append(f"  warning {w.get('code', '')} {w.get('path', '')}: {w.get('message', '')}")
    if len(warnings) > 5:
        lines.append(f"  and {len(warnings) - 5} more: loopmath ocp validate on runs/{run_names.file_name(res['run'])} in the store")
    ev = res.get("evidence") or {}
    lines.append(f"outcome: {_outcome_word(ev.get('z'))} (tier {ev.get('tier')}, q {ev.get('q')})")
    lines.append(f"receipt: {res['receipt']}" if res["receipt"] else "receipt: none (no stored recommendation for this configuration)")
    if res.get("harness"):
        lines.append(_harness_line(res["harness"]))
    if res.get("harness_note"):
        lines.append(res["harness_note"])
    lines.append(_fit_line(res.get("fit") or {}))
    return lines


def _harness_line(recorded: dict[str, Any]) -> str:
    """The record `--harness` wrote (`finish.record_harness`), and the tree it was read from."""
    from ..harness_record import describe

    return f"harness: recorded {describe(recorded)} from {recorded['tree']}"


def _fit_line(fit: dict[str, Any]) -> str:
    if fit.get("started"):
        return f"refit: started in the background (pid {fit.get('pid')})"
    if fit.get("queued"):
        return "refit: queued behind the fit already running"
    return f"refit: not started ({fit.get('reason', 'no fit')})"


@handler("run.finish")
def run_finish(args: argparse.Namespace) -> int:
    from .finish import finish_run, harness_setting

    store = _store(args)
    res = finish_run(store, args.run, no_fit=args.no_fit, harness=harness_setting(store, args.harness),
                     harness_default=args.harness is None)
    lines = _finish_lines(res)
    res.pop("harness_note", None)  # a text line only: --json stays as it is without the config key
    return _out(args, "run.finish", res, lines)


def _fail_line(f: dict[str, Any]) -> str:
    """A failed file's line, naming its path once: many errors lead with it, or end with it."""
    label, err = f["file"], f["error"].replace(f"{f['file']}: ", "", 1)
    if err.startswith(f"{label} ") or err.endswith(f" {label}"):
        return f"FAIL  {err}"
    return f"FAIL  {label}: {err}"


class ImportRefused(UserError):
    """A document whose run id is in the store with different imported content (without --replace)."""

    def __init__(self, label: str, run: str, differs: list[str], harness2: bool) -> None:
        shown = ", ".join(differs[:DIFFERS_SHOWN]) + (f" and {len(differs) - DIFFERS_SHOWN} more"
                                                       if len(differs) > DIFFERS_SHOWN else "")
        super().__init__(f"{label}: run {run} is in the store with different content ({shown}); not imported")
        self.run, self.differs, self.harness2 = run, differs, harness2


class SimulatedRefused(UserError):
    """A simulated run (`is_simulated`) without --allow-simulated: a simulated run never reaches a fit unasked."""

    def __init__(self, label: str, run: Any) -> None:
        super().__init__(f"{label}: run {run} is simulated (run.ext[{SIMULATE_KEY!r}]); not imported: pass "
                         "--allow-simulated to store simulated runs")
        self.run = run


class ReplaceRefused(UserError):
    """`--replace` of a run whose new copy holds an outcome recorded after the import, under the same id, with
    another value: a later outcome is never overwritten."""

    def __init__(self, label: str, run: str, outcomes: list[str]) -> None:
        shown = ", ".join(outcomes[:DIFFERS_SHOWN]) + (f" and {len(outcomes) - DIFFERS_SHOWN} more"
                                                         if len(outcomes) > DIFFERS_SHOWN else "")
        super().__init__(f"{label}: run {run} not replaced: the new copy has {_count(len(outcomes), 'outcome')} "
                         f"recorded after the import under the same id with another value ({shown}); --replace "
                         "never overwrites a later outcome")
        self.run, self.outcomes = run, outcomes


DIFFERS_SHOWN = 6
CONTENT_DEPTH = 3   # parts recorded per imported run, to name the fields a later copy differs in


def _refused_hint(harness2: bool) -> str:
    return ("a second harness2 runs folder with the same config makes the same run ids: re-adapt it with "
            "`loopmath adapt harness2 PATH --experiment NAME` to keep both, or pass --replace to take the new copy"
            if harness2 else "pass --replace to take the new copy (outcomes added after the import are kept)")


def _canon(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _parts(value: Any, prefix: str = "", depth: int = CONTENT_DEPTH) -> dict[str, Any]:
    """Path -> value, `depth` steps down (a key or a list index each); deeper values stay whole."""
    if depth and isinstance(value, (dict, list)) and value:
        items = value.items() if isinstance(value, dict) else enumerate(value)
        out: dict[str, Any] = {}
        for k, v in items:
            out.update(_parts(v, f"{prefix}[{k}]" if isinstance(value, list) else f"{prefix}.{k}" if prefix else str(k),
                              depth - 1))
        return out
    return {prefix: value}


def _imported_content(doc: dict[str, Any]) -> dict[str, Any]:
    """A document as its producer wrote it: without the store's own ext members, which a run copied from
    another store carries."""
    out = copy.deepcopy(doc)
    ext = (out.get("run") or {}).get("ext")
    if isinstance(ext, dict):
        ext.pop(R.EXT_STORE, None)
        ext.pop(EXT_IMPORT, None)
    return out


def _outcome_ids(items: Any) -> list[str]:
    """Signal or preference ids (a canonical hash for one without an id)."""
    return [str(x["id"]) if isinstance(x.get("id"), str) and x["id"] else
            "sha256:" + hashlib.sha256(_canon(x).encode("utf-8")).hexdigest()[:16]
            for x in items or [] if isinstance(x, dict)]


def _content_record(content: dict[str, Any]) -> dict[str, Any]:
    """What `run import` keeps of the content it imported (`run.ext["dev.loopmath.import"].content`): a digest,
    a short digest per part, and the ids of the signals and preferences it brought. A replace adds `later`, the
    ids of the outcomes recorded after the import that it kept (`_record_later`)."""
    run = content.get("run") or {}
    return {"digest": "sha256:" + hashlib.sha256(_canon(content).encode("utf-8")).hexdigest(),
            "parts": {p: hashlib.sha256(_canon(v).encode("utf-8")).hexdigest()[:16] for p, v in _parts(content).items()},
            "signals": _outcome_ids(run.get("signals")), "preferences": _outcome_ids(run.get("preferences"))}


def _recorded(stored: dict[str, Any]) -> dict[str, Any] | None:
    ext = ((stored.get("run") or {}).get("ext") or {}).get(EXT_IMPORT)
    content = ext.get("content") if isinstance(ext, dict) else None
    return content if isinstance(content, dict) and isinstance(content.get("digest"), str) else None


def _imported_before(stored: dict[str, Any]) -> bool:
    """Whether `run import` stored this run (its mark from 0.2.7, or a content record)."""
    ext = ((stored.get("run") or {}).get("ext") or {}).get(EXT_IMPORT)
    return isinstance(ext, dict) and bool(ext.get("stored_by") or ext.get("content"))


def _leaves(value: Any, prefix: str = "") -> tuple[dict[str, Any], set[str]]:
    """Every leaf by path, and the paths of the non-empty containers."""
    leaves, inner = {}, set()
    if isinstance(value, (dict, list)) and value:
        inner.add(prefix)
        items = value.items() if isinstance(value, dict) else enumerate(value)
        for k, v in items:
            sub_leaves, sub_inner = _leaves(v, f"{prefix}[{k}]" if isinstance(value, list) else f"{prefix}.{k}" if prefix else str(k))
            leaves.update(sub_leaves)
            inner |= sub_inner
    else:
        leaves[prefix] = value
    return leaves, inner


def _differs(stored: dict[str, Any], record: dict[str, Any], lifted: dict[str, Any]) -> list[str]:
    """The parts in which a new copy differs from what was imported for its id, [] when it is the same.

    A run imported with its content record is compared with that record, never with the store's current
    state, so outcomes added since do not count. A run stored before records were kept is compared with the
    stored document: every value the new copy has must be stored as it is (the store only adds)."""
    prev = _recorded(stored)
    if prev is not None:
        if prev["digest"] == record["digest"]:
            return []
        a, b = prev.get("parts") or {}, record["parts"]
        return sorted(p for p in a.keys() | b.keys() if a.get(p) != b.get(p)) or ["(the document)"]
    have, inner = _leaves(_imported_content(stored))
    new, _ = _leaves(_imported_content(lifted))
    return sorted(p for p, v in new.items()
                  if not ((p in have and have[p] == v) or (v in ({}, []) and p in inner)))


def _later_outcomes(stored: dict[str, Any], content: dict[str, Any]) -> tuple[list[dict], list[dict], int]:
    """Signals and preferences recorded after the import, which --replace keeps: those its content record does
    not list, and those it keeps as later (`later`), which an earlier copy that carried an equal outcome did not
    make imported. A run stored before records were kept cannot tell them from imported ones: the count of stored
    signals and preferences the new copy lacks is returned as dropped."""
    run = stored.get("run") or {}
    sigs = [x for x in run.get("signals") or [] if isinstance(x, dict)]
    prefs = [x for x in run.get("preferences") or [] if isinstance(x, dict)]
    prev = _recorded(stored)
    if prev is not None:
        own = prev.get("later") if isinstance(prev.get("later"), dict) else {}

        def after(items: list[dict], key: str) -> list[dict]:
            had, later = set(prev.get(key) or []), set(own.get(key) or [])
            return [x for x, i in zip(items, _outcome_ids(items)) if i not in had or i in later]

        return after(sigs, "signals"), after(prefs, "preferences"), 0
    new = content.get("run") or {}
    keep_s, keep_p = set(_outcome_ids(new.get("signals"))), set(_outcome_ids(new.get("preferences")))
    return [], [], (sum(i not in keep_s for i in _outcome_ids(sigs)) + sum(i not in keep_p for i in _outcome_ids(prefs)))


def _keep_later(doc: dict[str, Any], key: str, later: list[dict]) -> tuple[int, list[str]]:
    """Add each later outcome to the new copy's `run.<key>`: (how many it now holds, the ids it already held
    with another value)."""
    items = doc.setdefault("run", {}).setdefault(key, [])
    held = dict(zip(_outcome_ids(items), items))
    kept, clash = 0, []
    for item, oid in zip(later, _outcome_ids(later)):
        item = {k: v for k, v in item.items() if k != "run"} if key == "signals" else dict(item)
        if oid not in held:
            items.append(item)
            held[oid] = item
            kept += 1
        elif _canon(held[oid]) == _canon(item):
            kept += 1
        else:
            clash.append(oid)
    return kept, clash


def _record_later(doc: dict[str, Any], record: dict[str, Any], signals: list[dict], preferences: list[dict]) -> None:
    """Keep in the new copy's content record the ids of the outcomes recorded after the import, so each stays
    later through every replace, even one whose copy carries it equal."""
    later = {key: ids for key, ids in (("signals", _outcome_ids(signals)), ("preferences", _outcome_ids(preferences)))
             if ids}
    if later:
        _mark_import(doc, {**record, "later": later})


def is_simulated(doc: dict[str, Any]) -> bool:
    """Whether a run document is simulated: its `run.ext["dev.loopmath.simulate"]` is an object (`{}` too). The
    marker is read, not the costs' `basis`."""
    run = doc.get("run")
    ext = run.get("ext") if isinstance(run, dict) else None
    return isinstance(ext, dict) and isinstance(ext.get(SIMULATE_KEY), dict)


def _load_import(path: Path, label: str) -> dict[str, Any]:
    """One document file as a JSON object."""
    try:
        doc = finite.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise NotFound(f"no file {label}") from None
    except finite.NotFinite as exc:
        raise UserError(f"{label}: {exc}") from None
    except ValueError as exc:
        raise UserError(f"{label}: not JSON: {exc}") from None
    if not isinstance(doc, dict):
        raise UserError(f"{label}: an OCP document is a JSON object")
    return doc


def _prepare_import(store: Store, doc: dict[str, Any], label: str) -> dict[str, Any]:
    """What `run import` does to one document before storing it, writing nothing and leaving `doc` as it is: the
    version checks (0.1 and 0.2 migrated), the record of the producer's content, and a copy with the store's
    capabilities lifted and the import mark. `{doc, content, record, run, migrated_from, existed, differs}`:
    `doc` the copy to store, `existed` whether its run id is in the store, `differs` what `_differs` gives for
    that stored run (None for a run not there)."""
    from ..ocp.emit import is_flow_document, run_uses_v04

    if is_flow_document(doc):
        raise UserError(f"{label} is a flow document (kind 'flow'), not a run: the store keeps runs; give it to "
                        "the flow commands as FLOW")
    version = str(doc.get("ocp", ""))
    migrated = False
    if version in ("0.1", "0.2"):
        from ..ocp.migrate import migrate_doc
        doc = migrate_doc(copy.deepcopy(doc))
        migrated = True
    elif version == "0.4" and not run_uses_v04(doc):
        raise UserError(f"{label} declares OCP '0.4' but names no flow (run.flow) and states no control.checks; "
                        "run import reads 0.3, and 0.4 runs that do either")
    elif version not in ("0.3", "0.4"):
        raise UserError(f"{label} declares OCP {version!r}; run import reads 0.3, and 0.4 runs that name a flow or "
                        "state checks (0.1 and 0.2 are migrated)")
    else:
        doc = copy.deepcopy(doc)

    shape = _shape_problem(doc)
    if shape is not None:
        raise UserError(shape)
    content = _imported_content(doc)
    record = _content_record(content)
    _lift_store_capabilities(doc)
    _mark_import(doc, record)
    given = (doc.get("run") or {}).get("id")
    existed = run_names.file_stem(given) is not None and store.exists(given)
    differs = None
    if existed:
        try:
            stored = store.run_doc(given)
        except RecursionError:
            raise StoreError(f"run {given}: the stored run file {store.run_path(given)} nests deeper than the JSON "
                             "reader can read; nothing was written") from None
        differs = _differs(stored, record, doc)
    return {"doc": doc, "content": content, "record": record, "run": given,
            "migrated_from": version if migrated else None, "existed": existed, "differs": differs}


def _shape_problem(doc: dict[str, Any]) -> str | None:
    """A member `_prepare_import` reads before the strict check, in a shape it cannot read: `run.signals` or
    `run.preferences` that is not a list, or `producer` that is not an object. A null one is left to the strict
    check, which names it. The words name the member and its JSON type, as E104 does; None when each can be read."""
    run = doc.get("run") if isinstance(doc.get("run"), dict) else {}
    for name, value, want, words in (("run.signals", run.get("signals"), list, "a list"),
                                     ("run.preferences", run.get("preferences"), list, "a list"),
                                     ("producer", doc.get("producer"), dict, "an object")):
        if value is not None and not isinstance(value, want):
            return f"{name} is {type(value).__name__}, not {words}"
    return None


def _read_import(store: Store, path: Path, label: str, *, replace: bool = False,
                 allow_simulated: bool = False, finish: bool = False) -> dict[str, Any]:
    """Read, migrate when needed and store one document:
    `{run, path, migrated_from, state, already_in_store, import, finished: None}`, `import` being new, unchanged
    or replaced. A document whose run is in the store with the same imported content changes nothing; with
    different content it is refused (ImportRefused) unless `replace`. A simulated run is refused
    (SimulatedRefused) unless `allow_simulated`. A run to be finished (`finish`, or its store ext says finished)
    whose dollars no float holds is refused (DollarsPastFloat) before it is stored open. A document for a stored
    run of another flow is refused (FlowChanged), `replace` or not."""
    prepared = _prepare_import(store, _load_import(path, label), label)
    if is_simulated(prepared["doc"]) and not allow_simulated:
        raise SimulatedRefused(label, prepared["run"])
    where = R.dollars_past_float(prepared["doc"])
    if where is not None and (finish or R.store_ext(prepared["doc"]).get("state") == R.FINISHED):
        raise DollarsPastFloat(prepared["run"], where)
    return _store_import(store, prepared, label, replace=replace)


def _store_import(store: Store, prepared: dict[str, Any], label: str, *, replace: bool = False) -> dict[str, Any]:
    """Store a document `_prepare_import` gave, comparing it again with the store under the store's lock. A stored
    run of another flow is refused first, so it never gets ImportRefused's offer of --replace."""
    doc, content, record, given = prepared["doc"], prepared["content"], prepared["record"], prepared["run"]
    entry = {"migrated_from": prepared["migrated_from"], "finished": None}
    with store.lock():
        existed = run_names.file_stem(given) is not None and store.exists(given)
        kept = dropped = 0
        if existed:
            store.refuse_other_flow(doc)
            stored = store.run_doc(given)
            differs = _differs(stored, record, doc)
            done = R.is_finished(stored)
            if not differs:
                mark = ((doc.get("run") or {}).get("ext") or {}).get(EXT_IMPORT)
                if not done and not _imported_before(stored) and isinstance(mark, dict):
                    # The first import into a run that `run start` made: from now on it holds imported content.
                    store.tag_run(given, ext={EXT_IMPORT: mark})
                return {"run": given, "path": str(store.run_path(given)), **entry,
                        "state": R.FINISHED if done else R.OPEN, "already_in_store": True, "import": "unchanged"}
            # An open run that loopmath started and never imported is the producer's to fill (run start, then
            # run import of the orchestrator's document); its pending signals stay in their own file.
            if not replace and (done or _imported_before(stored)):
                producer = doc.get("producer") if isinstance(doc.get("producer"), dict) else {}
                raise ImportRefused(label, given, differs, producer.get("framework") == "harness2")
            later_s, later_p, dropped = _later_outcomes(stored, content)
            kept_s, clash_s = _keep_later(doc, "signals", later_s)
            kept_p, clash_p = _keep_later(doc, "preferences", later_p)
            if clash_s or clash_p:
                raise ReplaceRefused(label, given, clash_s + clash_p)
            kept = kept_s + kept_p
            _record_later(doc, record, later_s, later_p)
        run = store.import_run(doc, finished=False)
        done = R.is_finished(store.run_doc(run))
    out = {"run": run, "path": str(store.run_path(run)), **entry, "state": R.FINISHED if done else R.OPEN,
           "already_in_store": existed, "import": "replaced" if existed else "new"}
    if existed:
        out.update(kept_outcomes=kept, dropped_outcomes=dropped)
    return out


# Elements the store itself writes into a stored run: the run_finished event, the outcome of an
# attempt it settles at finish, and signals from `outcome`.
STORE_WRITES = ("events", "outcome_evidence", "signals")
EXT_IMPORT = "dev.loopmath.import"


def _lift_store_capabilities(doc: dict[str, Any]) -> None:
    """A producer capability set to false promises that element is absent, and the store adds these
    elements to a run it stores (adapters declare `events: false`, for example). Such a false becomes
    true, and `run.ext["dev.loopmath.import"].capabilities_false` keeps what the producer declared."""
    caps = (doc.get("producer") or {}).get("capabilities")
    if not isinstance(caps, dict):
        return
    lifted = [name for name in STORE_WRITES if caps.get(name) is False]
    if not lifted:
        return
    for name in lifted:
        caps[name] = True
    ext = doc.setdefault("run", {}).setdefault("ext", {})
    if isinstance(ext, dict):
        prev = ext.get(EXT_IMPORT) if isinstance(ext.get(EXT_IMPORT), dict) else {}
        ext[EXT_IMPORT] = {**prev, "capabilities_false": sorted(set(prev.get("capabilities_false") or []) | set(lifted))}


def _mark_import(doc: dict[str, Any], record: dict[str, Any] | None = None) -> None:
    """From 0.2.7 `run import` marks what it stored (`run.ext["dev.loopmath.import"].stored_by`), so a run whose
    rule cannot read its review verdict is read by the review rule (`belief.rules`). `Store.import_run` itself
    does not mark, and runs imported before 0.2.7 carry no mark. The mark also keeps the record of the imported
    content (`content`), which tells a later copy of the same run apart from a changed one."""
    from ..belief.rules import STORED_BY_IMPORT

    ext = doc.setdefault("run", {}).setdefault("ext", {})
    if isinstance(ext, dict):
        prev = ext.get(EXT_IMPORT) if isinstance(ext.get(EXT_IMPORT), dict) else {}
        ext[EXT_IMPORT] = {**prev, "stored_by": STORED_BY_IMPORT, **({"content": record} if record else {})}


def _import_fit(store: Store, args: argparse.Namespace, changed: int, stored_finished: int) -> dict[str, Any]:
    """One refit when this import gave the fit something new (a run finished now, or a finished run the
    store did not have); a re-import of runs already there and finished refits only a store with no fit."""
    if args.no_fit:
        return {"started": False, "reason": "--no-fit"}
    if changed or (stored_finished and store.latest_fit() is None):
        from .fitjob import spawn_fit

        return spawn_fit(store.home)
    if stored_finished:
        return {"started": False, "reason": "every run was already in the store and finished, and the store has a fit"}
    return {"started": False, "reason": "no run was finished by this import" + ("" if args.finish else "; use --finish")}


def _import_items(names: list[str]) -> list[tuple[str, Path | None]]:
    """(label, path) per document: a directory gives its *.ocp.json files in name order, or (label, None) when it has none."""
    items: list[tuple[str, Path | None]] = []
    for name in names:
        path = Path(name).expanduser()
        if path.is_dir():
            found = sorted(path.glob("*.ocp.json"))
            items += [(str(f), f) for f in found] if found else [(name, None)]
        else:
            items.append((name, path))
    return items


@handler("run.import")
def run_import(args: argparse.Namespace) -> int:
    from .finish import finish_run

    store = _store(args)
    if len(args.files) != 1 or Path(args.files[0]).expanduser().is_dir() or _brief(args):
        return _import_many(args, store, _import_items(args.files))
    try:
        payload = _read_import(store, Path(args.files[0]).expanduser(), args.files[0], replace=args.replace,
                               allow_simulated=args.allow_simulated, finish=args.finish)
    except ImportRefused as exc:
        raise UserError(f"{exc}; {_refused_hint(exc.harness2)}") from None
    run = payload["run"]
    lines = [run + _import_note(payload)]
    from ..priors import overlap_note, shipped_overlap  # Say once when the prior holds this run
    payload["shipped_overlap"] = shipped_overlap([run])
    lines += [n for n in [overlap_note(payload["shipped_overlap"])] if n]
    if args.finish and payload["state"] == R.FINISHED:
        print(f"note: {run} was already finished by loopmath; stored as finished, --finish skipped", file=sys.stderr)
        payload["fit"] = _import_fit(store, args, 0 if payload["import"] == "unchanged" else 1, 1)
        lines.append(_fit_line(payload["fit"]))
    elif args.finish:
        res = finish_run(store, run, no_fit=args.no_fit)
        payload["finished"] = res
        lines += _finish_lines(res)
    elif payload["state"] == R.OPEN:
        lines.append(f"next: stored open: import again with --finish to finish it "
                     f"({_again(list(args.files), allow_simulated=args.allow_simulated)}); "
                     "outcomes added since are kept")
    return _out(args, "run.import", payload, lines)


FAILED_SHOWN = 10


def _import_note(entry: dict[str, Any]) -> str:
    """What happened to a run that was already in the store, after its id."""
    if entry.get("import") == "unchanged":
        return "  (already in the store, unchanged)"
    if entry.get("import") != "replaced":
        return ""
    note = "  (already in the store; replaced by this file"
    if entry.get("kept_outcomes"):
        note += f", keeping {_count(entry['kept_outcomes'], 'later outcome')}"
    if entry.get("dropped_outcomes"):
        note += (f"; dropped {_count(entry['dropped_outcomes'], 'later outcome')}: stored before loopmath recorded "
                 "imported content, so it cannot tell them from imported ones")
    return note + ")"


def _brief(args: argparse.Namespace) -> bool:
    """`run import --json --brief`: the short object, with one file too."""
    return bool(getattr(args, "brief", False) and args.json)


def _again(files: list[str], *, allow_simulated: bool) -> str:
    """The import to run again to finish the runs it stored open, with --allow-simulated when this one had it."""
    shown = " ".join(files[:3]) + (" ..." if len(files) > 3 else "")
    return f"loopmath run import {shown} --finish" + (" --allow-simulated" if allow_simulated else "")


def _import_next(payload: dict[str, Any], files: list[str], *, allow_simulated: bool) -> str:
    """The one step to take after an import, for `--brief`."""
    if not payload["imported"]:
        return "nothing was imported: fix the failed files and import them again"
    open_runs = sum(1 for f in payload["files"] if f["ok"] and f.get("state") == R.OPEN)
    if open_runs:
        return (f"{_count(open_runs, 'run')} stored open: import again with --finish to finish them "
                f"({_again(files, allow_simulated=allow_simulated)}); outcomes added since are kept")
    if payload["fit"].get("started"):
        return "loopmath posterior --html once the background fit ends (loopmath status --json: fit.running)"
    return "loopmath fit --json"


def _import_brief(payload: dict[str, Any], failed: list[dict[str, Any]], note: str | None,
                  files: list[str], *, allow_simulated: bool) -> dict[str, Any]:
    """Counts, failures (file and error), the overlap with the shipped prior and the next step."""
    fit = payload["fit"]
    return {"imported": payload["imported"], "new": payload["new"], "unchanged": payload["unchanged"],
            "replaced": payload["replaced"], "failed": payload["failed"], "refused": payload["refused"],
            "finished": payload["finished"], "already_finished": payload["already_finished"],
            "failures": [{"file": f["file"], "error": f["error"]} for f in failed[:FAILED_SHOWN]],
            "more_failures": max(0, len(failed) - FAILED_SHOWN),
            "shipped_overlap": payload["shipped_overlap"], "overlap_note": note,
            "fit": {k: fit[k] for k in ("started", "reason") if k in fit},
            "next": _import_next(payload, files, allow_simulated=allow_simulated),
            **({"hint": payload["hint"]} if payload.get("hint") else {})}


def _import_many(args: argparse.Namespace, store: Store, items: list[tuple[str, Path | None]]) -> int:
    """Several documents in one call. Each is stored on its own (a bad one does not stop the rest); with
    --finish each run is finished without its own refit, and one refit starts at the end unless --no-fit."""
    from .finish import finish_run

    def deferred(_home: Path) -> dict[str, Any]:
        return {"started": False, "reason": "one refit after the import"}

    files: list[dict[str, Any]] = []
    already = finished = changed = 0
    for label, path in items:
        entry: dict[str, Any] = {"file": label}
        try:
            if path is None:
                raise NotFound(f"no *.ocp.json files in {label}")
            entry.update(_read_import(store, path, label, replace=args.replace, allow_simulated=args.allow_simulated,
                                      finish=args.finish))
            if args.finish and entry["state"] == R.FINISHED:
                already += 1
            elif args.finish:
                entry["finished"] = finish_run(store, entry["run"], no_fit=args.no_fit, spawn=deferred)
                entry["state"] = R.FINISHED
                finished += 1
            changed += int(entry["state"] == R.FINISHED and (entry["finished"] is not None or entry["import"] != "unchanged"))
            entry = {"file": label, "ok": True, **{k: v for k, v in entry.items() if k != "file"}}
        except StoreLocked:
            raise
        except (NotFound, EndBeforeStart) as exc:
            entry.update(ok=False, error=str(exc), exit=EXIT_NOT_FOUND)
        except ImportRefused as exc:
            entry.update(ok=False, error=str(exc), exit=EXIT_USER, refused={"run": exc.run, "differs": exc.differs},
                         harness2=exc.harness2)
        except ReplaceRefused as exc:
            entry.update(ok=False, error=str(exc), exit=EXIT_USER, refused={"run": exc.run, "outcomes": exc.outcomes})
        except SimulatedRefused as exc:
            entry.update(ok=False, error=str(exc), exit=EXIT_USER, refused={"run": exc.run, "simulated": True})
        except DollarsPastFloat as exc:
            entry.update(ok=False, error=str(exc), exit=EXIT_USER, refused={"run": exc.run, "past_float": exc.path})
        except FlowChanged as exc:
            entry.update(ok=False, error=str(exc), exit=EXIT_USER,
                         refused={"run": exc.run, "flow": {"stored": exc.stored, "given": exc.given}})
        except ValidationFailed as exc:
            first = (exc.result.get("errors") or [{}])[0] if isinstance(exc.result, dict) else {}
            detail = f": {first.get('code', '')} {first.get('path', '')} {first.get('message', '')}".rstrip() if first else ""
            entry.update(ok=False, error=f"{exc}{detail}", exit=EXIT_USER, validation=exc.result)
        except (StoreError, ConfigError, ValueError, OSError) as exc:
            entry.update(ok=False, error=f"{label}: {exc}" if isinstance(exc, OSError) else str(exc),
                         exit=getattr(exc, "exit_code", EXIT_USER))
        if not entry["ok"] and entry["error"].startswith(f"{label}: "):  # the path is in `file` already
            entry["error"] = entry["error"][len(label) + 2:]
        if not entry["ok"] and entry.get("run"):
            entry["error"] = f"stored as {entry['run']} ({entry.get('state')}), then: {entry['error']}"
        files.append(entry)

    ok = [f for f in files if f["ok"]]
    failed = [f for f in files if not f["ok"]]
    fit = _import_fit(store, args, changed, sum(1 for f in ok if f["state"] == R.FINISHED))
    imported_runs = [f["run"] for f in ok]  # every run this call stored, for notes over the whole import
    old = sum(1 for f in ok if f["already_in_store"])
    refused = [f for f in failed if f.get("refused")]
    payload = {"files": [{k: v for k, v in f.items() if k != "harness2"} for f in files], "runs": imported_runs,
               "imported": len(ok), "new": len(ok) - old, "already_in_store": old,
               "unchanged": sum(1 for f in ok if f.get("import") == "unchanged"),
               "replaced": sum(1 for f in ok if f.get("import") == "replaced"), "failed": len(failed),
               "refused": len(refused), "finished": finished, "already_finished": already, "fit": fit}
    if any("differs" in f["refused"] for f in refused):
        payload["hint"] = _refused_hint(any(f.get("harness2") for f in refused))
    from ..priors import overlap_note, shipped_overlap

    payload["shipped_overlap"] = shipped_overlap(imported_runs)  # once for the whole import
    code = EXIT_NOT_FOUND if any(f["exit"] == EXIT_NOT_FOUND for f in failed) else EXIT_USER if failed else EXIT_OK
    if _brief(args):
        brief = _import_brief(payload, failed, overlap_note(payload["shipped_overlap"]), list(args.files),
                              allow_simulated=args.allow_simulated)
        emit_json(_schema("run.import"), brief)
        return code
    if args.json:
        emit_json(_schema("run.import"), payload)
        return code
    lines = [_fail_line(f) for f in failed[:FAILED_SHOWN]]
    if len(failed) > FAILED_SHOWN:
        lines.append(f"  and {len(failed) - FAILED_SHOWN} more failed (use --json for all)")
    each = len(lines) + len(ok) + 2 <= 25
    if each:
        lines += [f"{f['run']}  {f['state']}" + (_import_note(f) if f.get("import") == "replaced" else "") for f in ok]
    kinds = ", ".join([f"{payload['new']} new"] + [f"{payload[k]} {k}" for k in ("unchanged", "replaced") if payload[k]])
    summary = f"{_count(len(ok), 'run')} imported ({kinds}), {len(failed)} failed"
    if args.finish:
        summary += f"; {finished} finished" + (f", {already} already finished" if already else "")
    lines += [summary, _fit_line(fit)]
    lines += [n for n in [overlap_note(payload["shipped_overlap"])] if n]
    if any(f.get("state") == R.OPEN for f in ok):
        lines.append(f"next: {_import_next(payload, list(args.files), allow_simulated=args.allow_simulated)}")
    if payload.get("hint"):
        lines.append(f"hint: {payload['hint']}")
    dropped =sum(f.get("dropped_outcomes") or 0 for f in ok)
    if dropped and not each:
        lines.append(f"note: --replace dropped {_count(dropped, 'later outcome')} of runs stored before loopmath "
                     "recorded imported content")
    for line in lines:
        print(line)
    return code


# ================================================================ outcome
def _signal_value(kind: str, raw: str, scale: str) -> float | str | None:
    if kind == "verdict":
        v = raw.strip().lower()
        if v not in VERDICTS:
            raise UserError(f"a verdict is one of {', '.join(VERDICTS)}; got {raw!r}")
        return v
    if kind == "score":
        if raw.strip() == "":
            return None
        try:
            value = float(raw)
        except ValueError:
            raise UserError(f"a score is a number (or empty to declare it); got {raw!r}") from None
        if value != value or value in (float("inf"), float("-inf")):
            raise UserError("a score is a finite number")
        if scale == "fraction" and not 0.0 <= value <= 1.0:
            raise UserError(f"a fraction score is in [0, 1]; got {value}")
        if scale == "log" and value <= 0:
            raise UserError(f"a log-scale score is positive; got {value}")
        return value
    if not raw.strip():
        raise UserError("an event needs a reference value, for example incident=INC-42")
    return raw.strip()


def _observed_at(text: str | None) -> str | None:
    """`--observed-at` in its stored form (`observed_iso`). Text that is no ISO 8601 time keeps `normalize_ts`'s
    words; a naive time that local time cannot hold in UTC (a year edge, which `parse_ts` raises on) gets
    `observed_iso`'s, which name the flag and the value."""
    try:
        parse_ts(text)
    except (OverflowError, ValueError):
        pass
    else:
        normalize_ts(text)
    return observed_iso(text, flag="--observed-at", need_offset=False)


def _build_signal(args: argparse.Namespace, run: str, *, tier: str | None = None,
                  source_ref: str | None = None) -> Signal:
    if not args.signal or "=" not in args.signal:
        raise UserError("--signal takes NAME=VALUE (NAME= declares a score not measured yet)")
    name, raw = args.signal.split("=", 1)
    name = name.strip()
    if not name:
        raise UserError("--signal needs a name")
    value = _signal_value(args.kind, raw, args.scale)
    source: dict[str, Any] = {"kind": args.source}
    if source_ref:
        source["ref"] = source_ref
    return Signal(id=new_id("sig"), run=run, kind=args.kind, name=name, value=value,
                  unit=args.unit if args.kind == "score" else None,
                  better=args.better if args.kind == "score" else None,
                  target=args.target if args.kind == "score" else None,
                  scale=args.scale if args.kind == "score" else "linear",
                  at_attempt=args.at_attempt,
                  observed_at=_observed_at(args.observed_at) or now_iso(),
                  source=source, tier=tier or args.tier)


def _signal_line(sig: Signal, state: str) -> str:
    """`sig_...: verdict tests=pass (verified) on run RUN` (the id first, so a script can still take it)."""
    value = "not measured yet" if sig.value is None else _fmt_value(sig.value)
    unit = f" {sig.unit}" if sig.unit and sig.value is not None else ""
    late = " (late: the run was already finished)" if state == "late" else ""
    return f"{sig.id}: {sig.kind} {sig.name}={value}{unit} ({sig.tier}) on run {sig.run}{late}"


def _weaker(a: str, b: str) -> str:
    order = ["asserted", "heuristic", "reported", "verified"]
    return min(a, b, key=lambda t: order.index(t) if t in order else 0)


def _git_parent(cwd: str, sha: str) -> str | None:
    """Read-only: the parent of `sha` in the repository at `cwd`, or None."""
    try:
        out = subprocess.run(["git", "-C", cwd, "rev-parse", "--verify", "--quiet", f"{sha}^"],
                             capture_output=True, text=True, timeout=10, check=False,
                             env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
    except (OSError, subprocess.TimeoutExpired):
        return None
    value = out.stdout.strip()
    return value if out.returncode == 0 and value else None


def find_runs_by_commit(store: Store, sha: str) -> dict[str, Any]:
    """Artifact records first; else runs whose base commit is the parent of `sha` (heuristic).

    Several heuristic candidates and no artifact match is no match.
    """
    sha = sha.strip().lower()
    if not R.HEX_RE.match(sha):
        raise UserError(f"--commit takes a commit sha (7 to 64 hex characters); got {sha!r}")
    docs: list[dict[str, Any]] = []
    for row in store.runs():
        try:
            docs.append(store.run_doc(row["run"]))
        except (NotFound, StoreError, ValueError):
            continue
    direct = [d["run"]["id"] for d in docs if R.artifact_names_commit(d, sha)]
    if direct:
        return {"runs": direct, "via": "artifact", "tier": None, "candidates": direct}
    parents: dict[str, str | None] = {}
    candidates: list[str] = []
    for d in docs:
        base = R.base_commit(d)
        if not base:
            continue
        for cwd in R.attempt_cwds(d):
            if not Path(cwd).is_dir():
                continue
            if cwd not in parents:
                parents[cwd] = _git_parent(cwd, sha)
            parent = parents[cwd]
            if parent and R.same_commit(parent, base):
                candidates.append(d["run"]["id"])
                break
    if len(candidates) == 1:
        return {"runs": candidates, "via": "base_commit", "tier": "heuristic", "candidates": candidates}
    reason = ("several runs start from the parent of this commit; record `loopmath run artifact --kind commit "
              "--path SHA --by ATT` on the run that made it" if candidates else "no run names this commit")
    return {"runs": [], "via": None, "tier": None, "candidates": candidates, "reason": reason}


def _late(store: Store, run: str) -> dict[str, Any]:
    """After a late signal: re-score the run's receipts now (under the store lock), and refit in the background.
    The background job also re-scores any receipt still flagged, so an interrupted re-score is not lost."""
    from .finish import rescore_run
    from .fitjob import spawn_fit

    out = rescore_run(store, run)
    fit = spawn_fit(store.home)
    return {"rescored": out["rescored"], "fit": fit, "z": out["z"]}


def _late_line(late: dict[str, Any]) -> str:
    fit = late["fit"]
    return (f"late signal: outcome now {_outcome_word(late['z'])}; {len(late['rescored'])} receipt(s) re-scored, refit "
            + ("started" if fit.get("started") else "queued" if fit.get("queued") else "not started"))


def _event_note(store: Store, run: str, sig: Signal) -> str | None:
    """An event name the run's rule does not count (a typo such as `reverted`) changes no outcome: say so."""
    from .finish import rule_of

    if sig.kind != "event":
        return None
    rule = rule_of(store.run_doc(run))
    if sig.name in rule.excludes_events:
        return None
    return (f"note: event {sig.name!r} does not change the outcome under rule {rule.name} "
            f"(events that do: {', '.join(rule.excludes_events) or 'none'})")


def _rule_change(store: Store, args: argparse.Namespace) -> int:
    """`outcome --rule NAME RUN...` and `outcome --undo-rule RUN...` (0.2.7): move the runs to the review rule or
    back, re-score, refit once."""
    from .fitjob import spawn_fit
    from .rule_change import UNDO_COMMAND, change_rule

    flag = "--rule" if args.rule else "--undo-rule"
    given = [f"--{k.replace('_', '-')}" for k in ("signal", "prefer", "at_attempt") if getattr(args, k, None)]
    if given:
        raise UserError(f"{flag} takes run ids only, not {', '.join(given)}")
    moved = change_rule(store, args.rule or None, list(args.rule_runs or []))
    changed = [m for m in moved if m["action"] != "unchanged"]
    fit = spawn_fit(store.home) if any(m["finished"] for m in changed) else {"started": False, "reason": "no finished run moved"}
    lines = []
    for m in moved:
        if m["action"] == "unchanged":
            lines.append(f"{m['run']}: already under rule review"
                         + (f"; `{UNDO_COMMAND} {m['run']}` restores the rule it had before" if m["restorable"] else ""))
            continue
        line = f"{m['run']}: {m['detail'].removeprefix('acceptance ')}"  # the run's note
        if m["finished"]:
            line += f"; outcome now {_outcome_word(m['z'])}, {_count(len(m['rescored']), 'receipt')} re-scored"
        lines.append(line)
    if changed:
        lines.append("refit " + ("started" if fit.get("started") else "queued" if fit.get("queued") else "not started"))
    payload = {"rule": args.rule, "undo": not args.rule,
               "runs": [{"run": m["run"], "rule": m["rule"], "previous": m["previous"], "changed": m["action"] != "unchanged",
                         "rescored": m["rescored"], "z": m["z"]} for m in moved], "fit": fit}
    return _out(args, "outcome", payload, lines)


@handler("outcome")
def outcome(args: argparse.Namespace) -> int:
    store = _store(args)
    if getattr(args, "rule", None) or getattr(args, "undo_rule", False):
        return _rule_change(store, args)
    if getattr(args, "rule_runs", None):
        raise UserError(f"run ids go with --rule NAME or --undo-rule, as in "
                        f"`{' '.join(['loopmath outcome --rule review'] + args.rule_runs)}`; for one run's signal give --run RUN")
    if args.slate:
        if not args.prefer:
            raise UserError("--slate needs --prefer RUN|tie")
        winner = None if args.prefer == "tie" else args.prefer
        judge = args.judge or "referee"
        pref = store.add_preference(args.slate, winner, judge, args.blinded,
                                    observed_at=_observed_at(args.observed_at), tier=args.tier)
        members = [r["run"] for r in store.runs(slate=args.slate)]
        payload = {"slate": args.slate, "preference": pref, "winner": args.prefer, "members": members, "judge": judge,
                   "blinded": bool(args.blinded)}
        return _out(args, "outcome", payload, [pref, f"preference for {args.prefer} copied into {len(members)} run(s)"])
    if args.prefer:
        raise UserError("--prefer goes with --slate SLT")
    if args.commit:
        found = find_runs_by_commit(store, args.commit)
        if not found["runs"]:
            detail = found["reason"] + (f" (candidates: {', '.join(found['candidates'])})" if found["candidates"] else "")
            raise NotFound(f"commit {args.commit}: {detail}")
        results = []
        notes: list[str] = []
        lines = []
        for run in found["runs"]:
            tier = _weaker(args.tier, found["tier"]) if found["tier"] else args.tier
            sig = _build_signal(args, run, tier=tier, source_ref=f"commit:{args.commit}")
            state = store.add_signal(run, sig)
            results.append({"run": run, "signal": sig.id, "state": state,
                            **({"late": _late(store, run)} if state == "late" else {})})
            lines.append(f"{_signal_line(sig, state)}, found via {found['via']}"
                         + (f"; outcome now {_outcome_word(results[-1]['late']['z'])}" if state == "late" else ""))
            note = _event_note(store, run, sig)
            if note and note not in notes:
                notes.append(note)
        for note in notes:
            print(note, file=sys.stderr)
        payload = {"commit": args.commit, "via": found["via"], "runs": results}
        return _out(args, "outcome", payload, lines)
    if not args.run:
        raise UserError("give --run RUN, --slate SLT or --commit SHA")
    if args.at_attempt:
        doc = store.run_doc(args.run)
        if R.attempt(doc, args.at_attempt) is None:
            raise NotFound(f"run {args.run} has no attempt {args.at_attempt}")
    sig = _build_signal(args, args.run)
    state = store.add_signal(args.run, sig)
    payload: dict[str, Any] = {"run": args.run, "signal": sig.id, "kind": sig.kind, "name": sig.name,
                               "value": sig.value, "state": state}
    lines = [_signal_line(sig, state)]
    if state == "late":
        late = _late(store, args.run)
        payload["late"] = late
        lines.append(_late_line(late))
    note = _event_note(store, args.run, sig)
    if note:
        print(note, file=sys.stderr)
    return _out(args, "outcome", payload, lines)


# ================================================================ budget, config
@handler("budget")
def budget(args: argparse.Namespace) -> int:
    from .budget import budget_state, history_line, since_text, spend_amounts, spend_parts

    store = _store(args)
    if args.usd is not None or args.period is not None:
        if args.usd is not None and args.usd < 0:
            raise UserError("--usd is a cap in dollars, at least 0")
        with store.lock():
            conf = store.config()
            if args.usd is not None:
                conf.set("budget.usd", float(args.usd))
            if args.period is not None:
                conf.set("budget.period", args.period)
            conf.save()
    state = budget_state(store)
    s = state["spent"]
    period = state["period"]
    since = since_text(s.get("since"))
    lines = []
    if state["cap_usd"] is None:
        lines.append("budget: no cap set (loopmath budget --usd X --period week|month|none)")
    else:
        lines.append(f"budget: {fmt_usd(state['cap_usd'])} per {period}" if period != "none" else f"budget: {fmt_usd(state['cap_usd'])} in total")
    dollars, tokens = spend_amounts(s)  # an unknown cost is never $0
    lines.append(f"spent{since}: {dollars}, {tokens}; {spend_parts(s)}; exploration {fmt_usd(s['exploration_usd'])}")
    if state["remaining_usd"] is not None:
        lines.append("cap reached: exploration picks are paused" if state["reached"]
                     else f"remaining: {fmt_usd(state['remaining_usd'])}")
    if s["attempts_not_costed"]:
        lines.append(f"{s['attempts_not_costed']} attempt(s) in {s['runs_not_costed']} run(s) have no dollars "
                     "(unpriced model or no requests); spend above counts known dollars only")
    if (s.get("labeling") or {}).get("not_costed"):
        lines.append(f"{s['labeling']['not_costed']} labelling record(s) report no dollars; spend above counts known dollars only")
    if s["open_runs"]:
        lines.append(f"{s['open_runs']} open run(s) not yet costed")
    if s.get("history_runs"):
        lines.append(history_line(s))
    return _out(args, "budget", state, lines)



def _fmt_value(v: Any) -> str:
    if isinstance(v, str):
        return v
    return json.dumps(v, ensure_ascii=False)


@handler("config")
def config_get(args: argparse.Namespace) -> int:
    import textwrap

    from .config import dumps, unset_keys

    store = _store(args)
    conf = store.config()
    if args.key is None:
        merged = conf.merged()
        unset = unset_keys(merged)
        lines = dumps(merged).rstrip("\n").splitlines()
        if unset:  # TOML comments, so the text still reads as a config file
            lines += ["", "# not set (loopmath config set KEY VALUE sets one; <...> is a name of your choice):"]
            lines += ["#   " + ln for ln in textwrap.wrap(", ".join(unset), 96, break_on_hyphens=False)]
        if args.json:
            emit_json(_schema("config"), {"path": str(conf.path), "config": merged, "unset": unset})
        else:
            print("\n".join(lines))  # every line: `_out` stops at 25, which cut the defaults short
        return EXIT_OK
    bad = _unknown_key(args.key)
    if bad:
        print(f"warning: {bad}", file=sys.stderr)
    value = conf.get(args.key)
    payload = {"key": args.key, "value": value, "set": conf.get(args.key, default=None) is not None and _in_file(conf, args.key)}
    if args.json:
        emit_json(_schema("config"), payload)
    else:
        if isinstance(value, dict):
            print(dumps(value).rstrip("\n"))
        elif value is None:
            print("(not set)")
        else:
            print(_fmt_value(value))
    return EXIT_OK


def _in_file(conf, key: str) -> bool:
    node: Any = conf.data
    for p in split_key(key):
        if not isinstance(node, dict) or p not in node:
            return False
        node = node[p]
    return True


def _unknown_key(key: str) -> str | None:
    """Why loopmath does not read `key`, or None when it does. `get` warns with it (a typo such as `budgt.usd`
    would otherwise read as merely unset) and `set` refuses (the value would be written and never read)."""
    from .config import KEYS, known_key

    if known_key(key):
        return None
    parts = split_key(key)
    if parts[0] not in KNOWN_ROOTS:
        return f"{parts[0]!r} is not a key loopmath reads (known: {', '.join(KNOWN_ROOTS)})"
    under = [k for k in KEYS if k.split(".")[0] == parts[0]] or [parts[0]]
    return f"{'.'.join(parts)!r} is not a key loopmath reads (known under {parts[0]}: {', '.join(under)})"


@handler("config")
def config_set(args: argparse.Namespace) -> int:
    store = _store(args)
    bad = _unknown_key(args.key)
    if bad and not (args.value.strip() == "null" and _in_file(store.config(), args.key)):  # removing is fine
        print(f"error: {bad}; nothing was written (loopmath config get lists every key)", file=sys.stderr)
        return EXIT_NOT_FOUND
    value = coerce(args.key, args.value)
    with store.lock():
        conf = store.config()
        conf.set(args.key, value)
        conf.save()
    payload = {"key": args.key, "value": value, "path": str(conf.path)}
    return _out(args, "config", payload, [f"{args.key} = {_fmt_value(value)}" if value is not None else f"{args.key} removed"])


@handler("config")
def config_unset(args: argparse.Namespace) -> int:
    """`config unset KEY` (0.2.7): remove the key from config.toml, so it reads its default."""
    store = _store(args)
    bad = _unknown_key(args.key)
    if bad:
        print(f"warning: {bad}", file=sys.stderr)
    with store.lock():
        conf = store.config()
        removed = _in_file(conf, args.key)
        if removed:
            conf.set(args.key, None)
            conf.save()
    value = conf.get(args.key)
    payload = {"key": args.key, "removed": removed, "value": value, "path": str(conf.path)}
    shown = "(not set)" if value is None else _fmt_value(value)
    line = (f"{args.key} removed; it now reads {shown}" if removed
            else f"{args.key} is not in {conf.path}; nothing to remove (it reads {shown})")
    return _out(args, "config", payload, [line])


# ================================================================ status, report
@handler("status")
def status(args: argparse.Namespace) -> int:
    from ..update import status_object
    from .status import status_payload, status_lines

    store = _store(args)
    reindexed = store.reindex() if args.reindex else None
    payload = status_payload(store)
    if reindexed is not None:
        payload["reindex"] = reindexed
    payload["update"] = status_object()  # the daily check, here so the first status of the day has it
    return _out(args, "status", payload, status_lines(payload))


@handler("report")
def report(args: argparse.Namespace) -> int:
    from .report import report_html, report_lines, report_payload

    store = _store(args)
    since = parse_since(args.since)
    payload = report_payload(store, since=since)
    target = html_path("report", getattr(args, "html", None), getattr(args, "home", None))
    if target is not None:
        payload["html"] = str(target)
        page = report_html(payload)
        if args.json:
            from .lock import atomic_write_text

            atomic_write_text(target, page)
        else:
            write_html(target, page)
    if args.json:
        emit_json(_schema("report"), payload)
        return EXIT_OK
    for line in report_lines(payload)[:25]:
        print(line)
    return EXIT_OK


__all__ = ["run_start", "run_attempt", "run_artifact", "run_finish", "run_import", "outcome", "budget",
           "config_get", "config_set", "config_unset", "status", "report", "find_runs_by_commit", "resolve_config",
           "TIERS"]
