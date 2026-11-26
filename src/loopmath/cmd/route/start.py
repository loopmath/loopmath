"""`route start`: open a run (today's `run start`). An open run is kept under the root folder, outside the log, until
`route finish` writes it."""

from __future__ import annotations

from typing import Any

SCHEMA = "loopmath.start/1"
SOURCES = ("usual", "alternative", "exploration", "user_edit", "habit", "designed")
TASK_VIEW = ("group_chain", "support", "horizon", "inherited_features", "notes")  # what a pick adds to its task


def add(group: Any) -> None:
    """Add the command."""
    from .pick import task_flags

    parser = group.command("start", run, "open a run, kept under the root folder until route finish")
    task_flags(parser)
    parser.add_argument("--pick", default=None, metavar="ANS", help="the pick this run follows (its answer id)")
    parser.add_argument("--choice", default=None, metavar="KEY", help="with --pick: start one of its choices (goal, "
                        "pair, reference, most_likely, cheapest_run); the task, configuration and source come from "
                        "it, and a pair opens both runs in a slate")
    parser.add_argument("--config", default=None, metavar="CFG", help="a configuration id from a pick or a run in "
                        "the log, or a JSON file holding one")
    parser.add_argument("--workflow", default=None, metavar="FILE.toml", help="a workflow TOML file, a catalog name "
                        "or one of your workflows; its settings are used, and --set sets or overrides a piece")
    parser.add_argument("--set", action="append", default=[], metavar="PIECE=HARNESS:MODEL:EFFORT",
                        help="a piece's setting (repeatable)")
    parser.add_argument("--source", default=None, choices=SOURCES, help="why this configuration was chosen (not "
                        "with --choice)")
    parser.add_argument("--rule", default=None, metavar="RULE", help="a named acceptance rule from config; with "
                        "--pick it replaces the rule the pick was made for")


def parse_set(items: list[str]) -> dict[str, Any]:
    """`--set PIECE=HARNESS:MODEL:EFFORT` items. ValueError for one that is not."""
    from ...types import Setting

    out: dict[str, Any] = {}
    for item in items or []:
        piece, _, spec = item.partition("=")
        parts = spec.split(":")
        if len(parts) == 2:
            harness, model, effort = parts[0], parts[1], "default"
        elif len(parts) >= 3:
            harness, model, effort = parts[0], ":".join(parts[1:-1]), parts[-1]
        else:
            harness = model = effort = ""
        if not piece.strip() or not harness.strip() or not model.strip():
            raise ValueError(f"--set takes PIECE=HARNESS:MODEL:EFFORT, got {item!r}")
        out[piece.strip()] = Setting(harness=harness.strip(), model=model.strip(), effort=effort.strip() or "default")
    return out


def task_of(args: Any) -> Any:
    """The task from the flags or from --task-file: a task, or a saved pick, whose task is read without the view."""
    import json
    from pathlib import Path

    from ...recommend import commands as rc

    if args.task_file:
        try:
            data = json.loads(Path(args.task_file).expanduser().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = None  # task_from_args says what is wrong with the file
        if isinstance(data, dict) and isinstance(data.get("task"), dict):
            return rc.task_from_dict({k: v for k, v in data["task"].items() if k not in TASK_VIEW}, overrides=args)
    return rc.task_from_args(args)[0]


def from_workflow(value: str, sets: list[str], home: Any) -> Any:
    """The workflow's own settings, with `--set` over them piece by piece. ValueError, LookupError."""
    from pathlib import Path

    from ...workflows import format as wf_format
    from ...workflows.ids import make_config

    path = Path(value).expanduser()
    if path.is_file():
        found = wf_format.load_workflow_file(path)
    elif value in wf_format.catalog():
        found = wf_format.WorkflowFile(workflow=wf_format.catalog()[value])
    elif home is not None and (Path(home) / "workflows" / f"{value}.toml").is_file():
        found = wf_format.load_workflow_file(Path(home) / "workflows" / f"{value}.toml")
    else:
        raise LookupError(f"no workflow file, catalog workflow or workflow of yours named {value!r}")
    wf, given = found.workflow, parse_set(sets)
    pieces = [p.id for p in wf.pieces]
    unknown = [p for p in given if p not in pieces]
    if unknown:
        raise ValueError(f"workflow {wf.id} has no piece(s) {', '.join(unknown)} (pieces: {', '.join(pieces)})")
    settings = {**found.settings, **given}
    missing = [p for p in pieces if p not in settings]
    if missing:
        raise ValueError(f"no setting for piece(s) {', '.join(missing)}: the workflow leaves them unset, so give "
                         "--set PIECE=HARNESS:MODEL:EFFORT for each")
    return make_config(wf, settings)


def from_json(value: str) -> Any:
    """A configuration held in a JSON file, or None when `value` names no such file. ValueError."""
    from pathlib import Path

    from ...ocp import finite
    from ...recommend import storeread

    path = Path(value).expanduser()
    if not (value.endswith(".json") and path.is_file()):
        return None
    try:
        data = finite.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"{value}: not JSON: {exc}") from None
    if isinstance(data, dict) and isinstance(data.get("config"), dict):
        data = data["config"]
    found = storeread.config_from_any(data) if isinstance(data, dict) else None
    if found is None:
        raise ValueError(f"{value} does not hold a configuration (workflow and settings)")
    return found


def config_in(answer: Any, cfg_id: str) -> Any:
    """A configuration of a pick's answer, by id, or None."""
    from ...recommend import storeread

    for d in storeread._walk_configs(answer):
        if d["id"] == cfg_id:
            found = storeread.config_from_any(d)
            if found is not None:
                return found
    return None


def find_config(value: str, answer: Any, history: Any) -> Any:
    """A configuration from a JSON file, the pick, or the picks and runs of the log. LookupError, ValueError."""
    from ...recommend import storeread

    found = from_json(value)
    if found is None and answer is not None:
        found = config_in(answer, value)
    if found is None:
        found = storeread.find_config(history, value)
    if found is None:
        raise LookupError(f"configuration {value} is in no pick or run of the log; give --pick ANS, a configuration "
                          "JSON file, or --workflow FILE.toml (with --set for the pieces it leaves unset)")
    return found


def members(answer: dict[str, Any], key: str) -> list[tuple[str, str]]:
    """(configuration id, source) for each run of a choice. A configuration is `usual` only when it is the reference
    and the reference is the user's habit; a pair's second member is the exploration pick. ValueError."""
    choices = [c for c in answer.get("choices") or [] if isinstance(c, dict)]
    choice = next((c for c in choices if c.get("key") == key), None)
    if choice is None:
        keys = ", ".join(str(c.get("key")) for c in choices) or "none"
        raise ValueError(f"pick {answer['id']} has no choice {key!r} (its choices: {keys})")
    ref = answer.get("reference") or {}
    ref_cfg = ref.get("config")
    ref_id = ref_cfg.get("id") if isinstance(ref_cfg, dict) else ref_cfg
    named = [m for m in choice.get("members") or [choice.get("config")] if m]
    if not named:
        raise ValueError(f"choice {key!r} names no configuration")
    first = (named[0], "usual" if ref.get("kind") == "usual" and named[0] == ref_id else "alternative")
    return [first] + ([(m, "exploration") for m in named[1:]] if key == "pair" else [])


def piece_settings(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Each piece in workflow order with its setting, so an orchestrator never reads the configuration."""
    settings = cfg.get("settings") or {}
    out = []
    for piece in (cfg.get("workflow") or {}).get("pieces") or []:
        s = settings.get(piece.get("id")) or {}
        model = s.get("model")
        out.append({"piece": piece.get("id"), "role": piece.get("role"), "width": piece.get("width", 1),
                    "harness": s.get("harness"),
                    "model": (model.get("id") or model.get("raw")) if isinstance(model, dict) else model,
                    "effort": s.get("effort")})
    return out


def label(cfg: dict[str, Any]) -> str:
    """`implement_review: claude-opus-5-5/high, gpt-6-astra/xhigh`, with a width above one written `2 x`."""
    parts = [f"{p['width']} x {p['model']}/{p['effort']}" if (p.get("width") or 1) > 1 else f"{p['model']}/{p['effort']}"
             for p in piece_settings(cfg) if p["model"]]
    return f"{(cfg.get('workflow') or {}).get('id')}: " + ", ".join(parts)


def run(args: Any, app: Any) -> int:
    """Open the runs, and print them."""
    from ...contracts import pipeline
    from ...output import EXIT_NOT_FOUND, EXIT_USER
    from ...recommend import commands as rc
    from ...recommend import storeread
    from ...route import live
    from ...route.history import LogHistory, pick_answers
    from ...store import runs as R
    from ...store.ids import new_id, now_iso
    from ...types import AcceptanceRule, Task
    from ..common import Stop, emit

    if app.home is None:
        raise Stop("an open run is kept under the root folder; name it with --home")
    pipeline.refresh(app)
    history = LogHistory(app.store, app.home)
    answer = None
    if args.pick:
        answer = next((a for a in pick_answers(app.store) if a.get("id") == args.pick), None)
        if answer is None:
            raise Stop(f"the log has no pick {args.pick}", EXIT_NOT_FOUND, "route pick prints the id of its answer")
    conf = storeread.Conf.load(app.home)
    try:
        if args.choice:
            if args.config or args.workflow or args.set or args.task_file or args.source:
                raise ValueError("--choice takes the task, configuration and source from the pick; drop --task-file, "
                                 "--config, --workflow, --set and --source")
            if answer is None:
                raise ValueError("--choice KEY needs --pick ANS, the pick it comes from")
            data = {k: v for k, v in (answer.get("task") or {}).items() if k not in TASK_VIEW}
            task = Task.from_dict(data)
            chosen = [(find_config(cfg_id, answer, history), source) for cfg_id, source in members(answer, args.choice)]
        else:
            if not args.source:
                raise ValueError("give --source (usual, alternative, exploration, user_edit, habit or designed), or "
                                 "--pick ANS --choice KEY")
            task = task_of(args)
            if args.config:
                cfg = find_config(args.config, answer, history)
            elif args.workflow:
                cfg = from_workflow(args.workflow, args.set, app.home)
            else:
                raise ValueError("give --config CFG, or --workflow FILE.toml (with --set PIECE=HARNESS:MODEL:EFFORT "
                                 "for the pieces it leaves unset)")
            chosen = [(cfg, args.source)]
        if args.rule or answer is None or not isinstance(answer.get("rule"), dict):
            rule = rc.rule_from_args(args, conf)
        else:
            rule = AcceptanceRule.from_dict(answer["rule"])
    except (LookupError, rc.NotFound) as exc:
        raise Stop(str(exc).strip("'\""), EXIT_NOT_FOUND) from None
    except ValueError as exc:
        raise Stop(str(exc), EXIT_USER) from None
    if args.base_commit:
        task = Task.from_dict({**task.to_dict(), "base_commit": args.base_commit})
    ocp = [R.configuration_to_ocp(cfg) for cfg, _ in chosen]
    for c in ocp:
        missing = [p["id"] for p in R.pieces_of(c) if p["id"] not in (c.get("settings") or {})]
        if not R.pieces_of(c) or missing:
            raise Stop(f"configuration {c.get('id')} has no pieces or no setting for {', '.join(missing)}", EXIT_USER)
    ids = [live.new_run_id() for _ in chosen]
    slate = {"id": new_id("slt"), "members": ids} if len(ids) > 1 else None
    if slate is not None and task.base_commit:
        slate["base_commit"] = task.base_commit
    started = now_iso()
    docs = [R.new_doc(run_id=ident, task=task, cfg_ocp=c, source=source, rec=args.pick, rule=rule, slate=slate,
                      started_at=started) for ident, c, (_, source) in zip(ids, ocp, chosen)]
    for doc in docs:
        doc["ocp"] = live.OCP  # new_doc writes the carried store's 0.3; route's runs are 0.4 (D20)
    try:
        paths = live.keep(app.home, docs)
    except (OSError, ValueError) as exc:
        raise Stop(f"the run cannot be kept: {exc}", EXIT_USER) from None
    runs = []
    for doc, path, (_, source) in zip(docs, paths, chosen):
        stored = doc["run"]["configuration"]
        runs.append({"run": doc["run"]["id"], "path": str(path), "config": stored["id"], "source": source,
                     "label": label(stored), "pieces": [n.get("id") for n in doc.get("nodes") or []],
                     "piece_settings": piece_settings(stored)})
    payload = {"schema": SCHEMA, "pick": args.pick, "choice": args.choice, "task": task.id, "rule": rule.name,
               "slate": slate["id"] if slate else None, "runs": runs}
    text = [f"{r['run']}  {r['label']} ({r['source']})" for r in runs] + ([f"slate: {slate['id']}"] if slate else [])
    text.append("when the work is done: loopmath route finish --run RUN")
    return emit(args, payload, "\n".join(text))
