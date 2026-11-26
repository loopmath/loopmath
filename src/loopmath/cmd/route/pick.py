"""`route pick`: the choices for one task, with chance and cost, on the live belief (today's `recommend`). A pick is
a decision line with `did: pick` and the whole answer."""

from __future__ import annotations

from typing import Any

SCHEMA = "loopmath.pick/1"
TRIES = 10  # how often the line is written again when the log moved in between
HORIZON_HELP = ("how long the work may take: 8h, 90m, a number of seconds, or none for open-ended (see route "
                "task-types)")


def task_flags(parser: Any) -> None:
    """The flags that name a task."""
    parser.add_argument("--task-file", default=None, metavar="FILE", help="the task as a JSON file, instead of the "
                        "flags below")
    parser.add_argument("--type", dest="task_type", default=None, metavar="T", help="task type (see route task-types)")
    parser.add_argument("--repo", default=None, metavar="R", help="repository as owner/name, e.g. acme/api")
    parser.add_argument("--subtype", default=None, metavar="S", help="your own subtype of the task type")
    parser.add_argument("--title", default=None, metavar="TEXT", help="a short title for the task")
    parser.add_argument("--feature", action="append", default=[], metavar="K=V", help="task feature (repeatable)")
    parser.add_argument("--horizon", default=None, metavar="TIME", help=HORIZON_HELP)
    parser.add_argument("--base-commit", default=None, metavar="SHA", help="the commit the work starts from")


def rule_flags(parser: Any) -> None:
    """The flags that name the acceptance rule."""
    rule = parser.add_mutually_exclusive_group()
    rule.add_argument("--rule", default=None, metavar="RULE", help="a named acceptance rule from config")
    rule.add_argument("--target", default=None, metavar="NAME>=X", help="a score-target rule for this call, quoted, "
                      "such as 'heldout_perf>=2400' or 'runtime_s<=200'")


def add(group: Any) -> None:
    """Add the command."""
    parser = group.command("pick", run, "the choices for one task with chance and cost, written as a pick")
    task_flags(parser)
    rule_flags(parser)
    parser.add_argument("--goal", default=None, choices=["default", "p50", "p70", "p80", "p90", "p95", "p99"],
                        help="the pick to aim for: default (lowest expected dollars to an accepted result) or the "
                             "curve row for that chance of success (default: config goal)")
    parser.add_argument("--usual", default=None, metavar="CFG", help="a configuration id to treat as the usual one")
    parser.add_argument("--workflow", action="append", default=[], metavar="FILE.toml",
                        help="also consider this workflow (repeatable)")
    parser.add_argument("--models", default=None, metavar="M,M,...", help="restrict candidate models")
    parser.add_argument("--brief", action="store_true", help="with --json: a short object for agents")
    parser.add_argument("--by", default="user", metavar="NAME", help="who asks for the pick (default: user)")


def fit_block(live: Any, core: Any) -> dict[str, Any]:
    """Which belief the pick came from. No clock time: the belief is of the log as the pick's `as_of` names it."""
    out: dict[str, Any] = {"engine": type(live).__name__, "kind": "quick"}
    ident = getattr(core, "fit_id", None)
    if isinstance(ident, str) and ident:
        out["id"] = ident
    return out


def question_key(core: Any, as_of: dict[str, Any]) -> str:
    """What the belief draws an unseen task's effect from: its seed key, its fit id, else the state of the log."""
    return getattr(core, "seed_key", None) or getattr(core, "fit_id", None) or f"{as_of['log']}/{as_of['prices']}"


def make(args: Any, app: Any) -> tuple[dict[str, Any], Any]:
    """(the sealed answer, the recommendation it holds). Raises Stop."""
    from ...contracts import answers, pipeline
    from ...output import EXIT_LOCKED, EXIT_NOT_FOUND, EXIT_USER
    from ...recommend import commands as rc
    from ...recommend import engine, storeread
    from ...route import spend as spending
    from ...route.history import LogHistory
    from ..common import Stop

    # The belief and the history are read again when the store moves while they are read, as `pipeline` makes an
    # answer again, so the answer's `as_of` names the state its evidence is of (D9).
    for _ in range(pipeline.TRIES):
        table = pipeline.refresh(app)  # the active price table
        as_of = answers.plain_as_of(app.store.as_of)
        history = LogHistory(app.store, app.home)
        try:
            task, id_given = rc.task_from_args(args)
            conf = storeread.Conf.load(app.home) if app.home is not None else storeread.Conf({})
            rule = rc.rule_from_args(args, conf)
            cap = conf.float("budget.usd")
            spent = 0.0 if cap is None else spending.spend(app.store, app.home,
                                                           conf.get("budget.period", "month") or "month",
                                                           prices=table)["usd"]
            settings = rc.settings_from(conf, args, spent, cap)
            models = rc.model_list(args.models)
        except rc.NotFound as exc:
            raise Stop(str(exc), EXIT_NOT_FOUND) from None
        except ValueError as exc:
            raise Stop(str(exc), EXIT_USER) from None
        live = app.live_belief()
        core = getattr(live, "state", live)  # the carried search reads more of the main belief than the interface
        if answers.plain_as_of(app.store.as_of) != as_of:  # the belief read a later log: read it all again
            continue
        key = question_key(core, as_of)
        try:
            usual, usual_from = rc.resolve_usual(history, conf, task, args.usual, models)
            recorded = [c for c, _ in storeread.recorded_configs(history, task.type, task.repo)[0]]
            if usual_from == "default" and recorded:
                asked = task if id_given else rc.question_task(task, key, rule, recorded)
                best = rc.reference_for(core, asked, rule, recorded, models)
                if best is not None:
                    usual, usual_from = best, "recorded"
            user = [rc.workflow_file_config(p, usual) for p in args.workflow or []]
            configs = rc.candidate_configs(task, usual, conf, models, user + rc.store_user_configs(history, usual),
                                           recorded)
            asked = task if id_given else rc.question_task(task, key, rule, [usual, *(c for c, _ in configs)])
            rec = engine.recommend(core, asked, rule, usual=usual, usual_from=usual_from, configs=configs,
                                   settings=settings, diff=rc.diff_fn(), keep=[*(u.id for u in user),
                                                                                *(r.id for r in recorded)],
                                   offered=rc.offered_models(conf, models), own_runs=storeread.own_runs(history))
            rec.task = task
        except rc.NotFound as exc:
            raise Stop(str(exc), EXIT_NOT_FOUND) from None
        except ValueError as exc:
            raise Stop(str(exc), EXIT_USER) from None
        if answers.plain_as_of(app.store.as_of) == as_of:
            break
    else:
        raise Stop(f"the log moved {pipeline.TRIES} times while the pick was read, so there is none", EXIT_LOCKED,
                   "try again")
    core_payload = rec.payload()
    body: dict[str, Any] = {"task": rc.task_block(rec.task, core), "asked_task": asked.id, "rule": core_payload["rule"],
                            "fit": fit_block(live, core)}
    for name in ("usual", "curve", "default_pick", "goal", "alternatives", "exploration", "pair", "message",
                 "rescue"):
        body[name] = core_payload[name]
    if core_payload.get("notes"):
        body["notes"] = core_payload["notes"]
    body.update(reference=core_payload["reference"], choices=core_payload["choices"], search=core_payload["search"])
    if rec.own_runs is not None:
        body["own_runs"] = rec.own_runs
    body["candidates"] = [rec.candidate_dict(c) for c in rec.candidates]  # the configurations `route start` takes
    body["as_of"] = as_of
    try:
        return answers.seal({"schema": SCHEMA, **_plain(body)}), rec
    except ValueError as exc:  # a value JSON cannot hold, such as a number that is not finite
        raise Stop(f"the pick cannot be written: {exc}", EXIT_USER) from None


def _plain(value: Any) -> Any:
    """The value as JSON reads it back: tuples are lists, keys are text."""
    import json

    return json.loads(json.dumps(value, allow_nan=True))


def write(args: Any, app: Any, answer: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Write the pick line. (the line, whether the log moved since the answer was made). Raises Stop."""
    from ...contracts import answers, pipeline
    from ...output import EXIT_LOCKED, EXIT_USER
    from ..common import Stop, now

    at = now()

    def made() -> Any:
        return answers.act_line("pick", answer, by=args.by, at=at, now=app.store.as_of)

    try:
        line = made()
    except ValueError as exc:
        raise Stop(str(exc), EXIT_USER) from None
    for _ in range(TRIES):
        report = app.log.append([line], expect=line["as_of"]["log"])
        if not report.moved:
            break
        pipeline.refresh(app)
        line = made()
    else:
        raise Stop(f"the log moved {TRIES} times while the pick was written, so nothing was written", EXIT_LOCKED,
                   "try again")
    if not report.ok:
        raise Stop("; ".join(i.reason or "" for i in report.items), EXIT_USER)
    return line, answers.plain_as_of(answer["as_of"]) != line["as_of"]


def text(answer: dict[str, Any], rec: Any, line: dict[str, Any], moved: bool) -> str:
    """Today's summary of a recommendation, with the pick's id where the rec id was."""
    from ...recommend import commands as rc

    shown = {**answer, "rec": answer["id"], "fit": {"id": answer["fit"].get("id") or answer["fit"]["engine"]}}
    lines = rc.summary(shown, rec)
    lines = [x.replace(" (age unknown)", " (of the log now)").replace("(recommend --json)", "(route pick --json)")
             for x in lines]
    lines[-1] = f"pick: {answer['id']} (written as {line['id']})"
    if moved:
        lines.append("warning: the log changed while the pick was made")
    return "\n".join(lines)


def run(args: Any, app: Any) -> int:
    """Make the answer, write it as a pick, and print it."""
    from ...recommend import commands as rc
    from ..common import emit

    answer, rec = make(args, app)
    line, moved = write(args, app, answer)
    if args.json and args.brief:
        return emit(args, {"schema": SCHEMA, "id": answer["id"], **rc.brief(answer)}, "")
    return emit(args, answer, text(answer, rec, line, moved))
