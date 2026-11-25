"""`next act`: act on an answer of `next`, and write the decision."""

from __future__ import annotations

from typing import Any


TRIES = 10  # how often an act is written again when the log moved in between


def add(group: Any) -> None:
    """Add the command."""
    parser = group.command("act", run, "act on an answer: adopt a candidate, keep the base, or overrule a decision")
    parser.add_argument("--did", required=True, choices=["adopt", "keep", "overrule"], help="what you did")
    parser.add_argument("--by", required=True, metavar="NAME", help="who acts")
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--answer", metavar="FILE", help="the answer, as next --json printed it, or - for standard input")
    which.add_argument("--id", metavar="ID", help="the id of an answer that is still kept")
    parser.add_argument("--experiment", metavar="ID", help="the experiment (default: that of the answer)")
    parser.add_argument("--candidate", metavar="NAME",
                        help="the candidate to adopt against the answer (default: the one it adopts)")
    parser.add_argument("--target", metavar="ID", help="the decision to overrule")
    parser.add_argument("--why", metavar="TEXT", help="the reason, kept in the line")


def run(args: Any, app: Any) -> int:
    """Write the decision line, and say what `next` answers now."""
    from ...contracts import answers, pipeline
    from ...output import EXIT_LOCKED, EXIT_NOT_FOUND, EXIT_USER
    from ..common import Stop, emit, experiment_of, now

    answer = _answer(args, app)
    if answer is not None and args.experiment not in (None, answer.get("experiment")):
        raise Stop(f"the answer is about experiment {answer.get('experiment')!r}", EXIT_USER)
    if answer is not None:
        args.experiment = answer["experiment"]
    ident = experiment_of(args, app)
    found = app.store.experiment(ident)
    if args.did == "overrule":
        if args.target is None:
            raise Stop("name the decision to overrule with --target", EXIT_USER)
        if args.target not in {d["id"] for d in app.store.decisions(ident)}:
            raise Stop(f"experiment {ident!r} has no decision {args.target!r}", EXIT_NOT_FOUND)
    elif answer is None:
        raise Stop("give the answer you act on, with --answer FILE or --id ID", EXIT_USER)
    if args.did == "keep" and found.base is None:
        raise Stop(f"experiment {ident!r} has no base to keep", EXIT_USER)
    names, at = f"the candidates are {', '.join(found.names)}; name one with --candidate", now()

    def made() -> Any:
        return answers.act_line(args.did, answer, by=args.by, at=at, now=app.store.as_of, experiment=ident,
                                candidate=args.candidate, target=args.target, why=args.why)

    try:
        line = made()
    except ValueError as exc:
        raise Stop(str(exc), EXIT_USER, names if args.did == "adopt" and args.candidate is None else None) from None
    if args.did == "adopt" and args.candidate is None and answers.against(line):
        raise Stop(f"the answer does not say to adopt {line['candidate']}", EXIT_USER, names)
    if args.did == "adopt" and line["candidate"] not in found.names:
        raise Stop(f"{line['candidate']!r} is not a candidate of experiment {ident!r}", EXIT_USER, names)
    for _ in range(TRIES):  # the line's own stamp is that of the moment it is written
        report = app.log.append([line], expect=line["as_of"]["log"])
        if not report.moved:
            break
        pipeline.refresh(app)
        line = made()
    else:
        raise Stop(f"the log moved {TRIES} times while the line was written, so nothing was written", EXIT_LOCKED,
                   "try again")
    if not report.ok:
        raise Stop("; ".join(i.reason or "" for i in report.items), EXIT_USER)
    moved = answer is not None and answers.plain_as_of(answer["as_of"]) != line["as_of"]
    after = pipeline.next_answer(app, ident)
    stop = after["stop"] or {}
    text = [f"{args.did} is written: {line['id']}"]
    if moved:
        text.append("warning: the log, the prices or the software changed since that answer")
    if answers.against(line):
        text.append("warning: this goes against the answer")
    text.append(f"next says: {after['action']}" + (f", {stop['verdict']} {stop['candidate'] or ''}" if stop else ""))
    return emit(args, {"schema": "loopmath.act/1", "line": line, "moved": moved, "against": answers.against(line),
                       "now": {"id": after["id"], "action": after["action"], "verdict": stop.get("verdict"),
                               "candidate": stop.get("candidate")}}, "\n".join(text))


def _answer(args: Any, app: Any) -> Any:
    from ...contracts.answers import answer_problems, next_problems
    from ...output import EXIT_NOT_FOUND, EXIT_USER
    from ..common import Stop, read_json

    if args.answer is not None:
        answer = read_json(args.answer)
    elif args.id is not None:
        answer = app.store.answer(args.id)
        if answer is None:
            raise Stop(f"no answer {args.id!r} is kept", EXIT_NOT_FOUND, "give the answer itself with --answer FILE")
    else:
        return None
    problems = answer_problems(answer) if args.did == "overrule" else next_problems(answer)
    if problems:
        raise Stop("; ".join(problems), EXIT_USER)
    return answer
