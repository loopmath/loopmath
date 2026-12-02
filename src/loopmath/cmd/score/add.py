"""`score add`: append score lines, from a file, from standard input, or one reading from the options."""

from __future__ import annotations

from typing import Any

from ...judge_kinds import ALIAS_NOTE, INPUT_KINDS

NEEDED = ("run", "judge", "name", "value")
MORE = ("by", "criterion", "sd", "range", "better", "rubric", "call", "setup", "replaces", "at", "id")


def add(group: Any) -> None:
    """Add the command."""
    parser = group.command("add", run, "append score lines to the log")
    parser.add_argument("file", nargs="?", metavar="FILE",
                        help="JSON lines, or - for standard input (default: standard input, with none of the options)")
    one = parser.add_argument_group("one reading, in place of a file")
    one.add_argument("--run", metavar="ID", help="the run that was read")
    one.add_argument("--judge", metavar="ID", help="who read it")
    one.add_argument("--name", metavar="NAME", help="the name of the score")
    one.add_argument("--value", metavar="NUMBER", help="the value, or null when the judge gave none")
    one.add_argument("--range", nargs=2, metavar=("LOW", "HIGH"), help="the ends of the scale (default: a fraction)")
    one.add_argument("--better", choices=["higher", "lower"], help="which way is better (default: higher)")
    one.add_argument("--sd", metavar="NUMBER", help="the judge's own sd, on the scale of the value")
    one.add_argument("--by", choices=INPUT_KINDS, help=f"what the judge is ({ALIAS_NOTE})")
    one.add_argument("--criterion", metavar="NAME", help="the criterion that was read (default: the total)")
    one.add_argument("--rubric", metavar="NAME", help="the rubric the judge read with")
    one.add_argument("--call", metavar="NAME", help="which of the judge's calls this is")
    one.add_argument("--setup", metavar="JSON", help="a JSON object describing the judge's setup")
    one.add_argument("--replaces", metavar="ID", help="the reading this one corrects")
    one.add_argument("--at", metavar="TIME", help="when it was read (default: now)")
    one.add_argument("--id", metavar="ID", help="the id of the reading (default: made from what it says)")


def run(args: Any, app: Any) -> int:
    """Append the score lines of a file, and no other kind of line, or the one reading that the options give. A broken
    line is refused by itself, whatever its kind, and the others are written."""
    from ...contracts.lines import check_line, kind_of, line_id
    from ...output import EXIT_USER
    from ..common import Stop, append, read_lines

    if any(getattr(args, m) is not None for m in (*NEEDED, *MORE)):
        if args.file is not None:
            raise Stop("give a file or the options of one reading, not both", EXIT_USER)
        return append(args, app, [_reading(args)])
    lines = read_lines("-" if args.file is None else args.file)
    other = [x for x in lines if kind_of(x) not in ("score", None) and not check_line(x)]
    if other:
        named = ", ".join(f"{kind_of(x)} {line_id(x)}" for x in other[:5]) + (", and more" if len(other) > 5 else "")
        raise Stop(f"{len(other)} lines are not score lines, and nothing was written: {named}", EXIT_USER,
                   "write them with: record add")
    return append(args, app, lines)


def _reading(args: Any) -> dict[str, Any]:
    from ...contracts import LOG_SCHEMA
    from ...contracts.lines import new_id
    from ...contracts.values import loads
    from ...output import EXIT_USER
    from ..common import Stop, now, score_input

    missing = [f"--{m}" for m in NEEDED if getattr(args, m) is None]
    if missing:
        raise Stop(f"a reading needs {', '.join(missing)}", EXIT_USER)
    value = None if args.value == "null" else _number("--value", args.value)
    line: dict[str, Any] = {"schema": LOG_SCHEMA, "kind": "score", "run": args.run, "judge": args.judge,
                            "name": args.name, "value": value, "scale": "fraction" if args.range is None else "linear"}
    if args.range is not None:
        line["range"] = [_number("--range", end) for end in args.range]
    if args.sd is not None:
        line["sd"] = _number("--sd", args.sd)
    if args.setup is not None:
        try:
            line["setup"] = loads(args.setup)
        except ValueError as exc:
            raise Stop(f"--setup needs a JSON object: {exc}", EXIT_USER) from None
    line.update((m, getattr(args, m)) for m in ("by", "criterion", "better", "rubric", "call", "replaces")
                if getattr(args, m) is not None)
    line["at"] = now() if args.at is None else args.at
    line["id"] = new_id("s_", score_input(line)) if args.id is None else args.id
    return line


def _number(option: str, text: str) -> int | float:
    from ...contracts.values import is_number
    from ...ocp import finite
    from ...output import EXIT_USER
    from ..common import Stop

    try:
        value = finite.loads(text)
    except ValueError:
        value = None
    if not is_number(value):
        raise Stop(f"{option}: {text!r} is not a number", EXIT_USER)
    return value
