"""The commands of `loopmath generate`, and what they share. A command asks a generator for candidates, prints them, and
with `--add` writes a candidate line for each. The command of a plugin's generator can do so with `options` and `give`.
"""

from __future__ import annotations

from typing import Any, Mapping


def options(parser: Any) -> None:
    """Add the options that every command of the group takes."""
    parser.add_argument("--experiment", metavar="ID", help="the experiment (default: the only one there is)")
    parser.add_argument("--part", action="append", nargs="+", metavar=("NAME", "VALUE"),
                        help="a part and the values it may take; give it again for another part (default: the parts "
                        "and values of the candidates). A value is text, or JSON")
    parser.add_argument("--count", type=int, metavar="N", help="the most candidates to give (default: 200)")
    parser.add_argument("--add", action="store_true", help="add the candidates to the experiment")


def flow_option(parser: Any) -> None:
    """Add the option that reads allowed edits."""
    parser.add_argument("--flow", metavar="FILE", help="an OCP flow document, whose allowed edits are tried")


def flow(args: Any) -> dict[str, Any]:
    """The generator's option for the allowed edits."""
    from ..common import read_json

    return {} if args.flow is None else {"flow": read_json(args.flow)}


def give(args: Any, app: Any, how: str, generator: Any, more: Mapping[str, Any]) -> int:
    """Ask a generator for candidates, print them, and add them when that was asked for. The report and the experiment
    are of one stamp of the log, and the lines are written only to the log of that stamp, so no candidate is added
    twice."""
    from ...contracts import pipeline
    from ...output import EXIT_LOCKED, EXIT_OK, EXIT_USER
    from ..common import Stop, emit, experiment_of

    ident, report = experiment_of(args, app), None
    for _ in range(pipeline.TRIES):
        answer = pipeline.describe_answer(app, ident)
        stamp, found = _at(app.log, ident)
        if found is None or stamp != answer["as_of"]["log"]:
            continue
        try:
            got, said = _ask(generator, found, answer, {**_options(args, found), **more})
            lines = [_line(ident, one) for one in got]
        except ValueError as exc:
            raise Stop(str(exc), EXIT_USER) from None
        report = app.log.append(lines, expect=stamp) if args.add and lines else None
        if report is None or not report.moved:
            break
    else:
        raise Stop(f"the log moved {pipeline.TRIES} times while the candidates were made, so nothing was written",
                   EXIT_LOCKED, "try again")
    payload = {"schema": "loopmath.generate/1", "experiment": ident, "how": how,
               "candidates": [{"name": one.name, "parts": one.parts} for one in got], "warnings": said,
               "added": None if report is None else report.to_dict()}
    emit(args, payload, _text(payload))
    return EXIT_OK if report is None or report.ok else EXIT_USER


def _at(log: Any, ident: str) -> tuple[str, Any]:
    """The stamp of the log, and the experiment that the lines of that stamp give. It is the one that a store at that
    stamp holds. The application's store does not tell: another call may refresh it between its stamp and its
    experiment, to a newer state or back to an older one."""
    from ...contracts.lines import resolve

    snapshot = log.snapshot()
    return snapshot.stamp, resolve(snapshot.lines, log.attached).experiments.get(ident)


def _ask(generator: Any, found: Any, report: Any, given: Mapping[str, Any]) -> tuple[list[Any], list[dict[str, Any]]]:
    """What a generator gives. One from outside has no more than `propose`, and so no warnings."""
    if not hasattr(generator, "proposal"):
        return list(generator.propose(found, report, given)), []
    made = generator.proposal(found, report, given)
    return made.candidates, made.warnings


def _options(args: Any, found: Any) -> dict[str, Any]:
    from ...output import EXIT_USER
    from ..common import Stop

    out: dict[str, Any] = {} if args.count is None else {"count": args.count}
    for name, *texts in args.part or ():
        if not texts:
            raise Stop(f"--part {name}: name its values too", EXIT_USER)
        held = [c.parts[name] for c in found.candidates if name in c.parts]
        out.setdefault("parts", {}).setdefault(name, []).extend(_value(text, held) for text in texts)
    return out


def _value(text: str, held: list[Any]) -> Any:
    """A value as it is typed: the value of a candidate that reads the same, else JSON, else text. A number that JSON
    would write in another way, such as 1.10, is text."""
    from ...contracts.canon import canonical
    from ...contracts.values import loads

    for value in held:
        if _shown(value) == text:
            return value
    try:
        value = loads(text)
        return value if isinstance(value, (str, list, dict)) or canonical(value) == text else text
    except ValueError:
        return text


def _shown(value: Any) -> str:
    from ...contracts.canon import canonical

    return value if isinstance(value, str) else canonical(value)


def _line(ident: str, one: Any) -> dict[str, Any]:
    """The candidate line of a candidate. Each has a time of its own, so that the candidates keep their order."""
    from ...contracts import LOG_SCHEMA
    from ...contracts.lines import new_id
    from ..common import now

    held = {"name": one.name, "parts": one.parts}
    if one.cost_hint_usd is not None:
        held["cost_hint_usd"] = one.cost_hint_usd
    line = {"schema": LOG_SCHEMA, "kind": "experiment", "event": "candidate", "experiment": ident, "candidate": held,
            "at": now()}
    return {**line, "id": new_id("e_", line)}


def _text(payload: Mapping[str, Any]) -> str:
    from ...output import counted

    many = len(payload["candidates"])
    out = [f"experiment  {payload['experiment']}",
           f"{payload['how']:<11} {counted(many, 'candidate') if many else 'no candidate that is new'}"]
    for one in payload["candidates"]:
        out += [f"candidate   {one['name']}",
                "  parts     " + ", ".join(f"{k}={_shown(v)}" for k, v in sorted(one["parts"].items()))]
    for said in payload["warnings"]:
        out += [f"warning     {said['text']}", f"  hint      {said['hint']}"]
    added = payload["added"]
    if added is None:
        return "\n".join(out + (["added       none; add them with --add"] if many else []))
    out.append(f"added       {added['written']}")
    return "\n".join(out + [f"refused     {line['id']}: {line['reason']}" for line in added["lines"]
                            if line["status"] == "refused"])
