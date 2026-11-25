"""`score add`: append score lines, from a file, from standard input, or one reading from the options."""

from __future__ import annotations

from typing import Any

NEEDED = ("run", "judge", "name", "value")
MORE = ("by", "criterion", "sd", "range", "better", "rubric", "call", "replaces", "at", "id")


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
    one.add_argument("--by", choices=["model", "person", "program"], help="what the judge is")
    one.add_argument("--criterion", metavar="NAME", help="the criterion that was read (default: the total)")
    one.add_argument("--rubric", metavar="NAME", help="the rubric the judge read with")
    one.add_argument("--call", metavar="NAME", help="which of the judge's calls this is")
    one.add_argument("--replaces", metavar="ID", help="the reading this one corrects")
    one.add_argument("--at", metavar="TIME", help="when it was read (default: now)")
    one.add_argument("--id", metavar="ID", help="the id of the reading (default: made from what it says)")


def run(args: Any, app: Any) -> int:
    """Append the score lines of a file, or the one reading that the options give."""
    from types import SimpleNamespace

    from ...output import EXIT_USER
    from ..common import Stop, append, read_lines

    if any(getattr(args, m) is not None for m in (*NEEDED, *MORE)):
        if args.file is not None:
            raise Stop("give a file or the options of one reading, not both", EXIT_USER)
        return append(args, app, [_reading(args)])
    return append(args, SimpleNamespace(log=_ScoresOnly(app.log)), read_lines("-" if args.file is None else args.file))


class _ScoresOnly:
    """A log that refuses each line of another kind by itself, so that one report holds every line in its order."""

    def __init__(self, log: Any) -> None:
        self.log = log

    def append(self, lines: list[Any]) -> Any:
        """Append the score lines. What is no line at all is for the log to refuse."""
        from dataclasses import replace

        from ...contracts.lines import AppendItem, kind_of, line_id

        other = [kind_of(line) not in ("score", None) for line in lines]
        report = self.log.append([line for line, no_score in zip(lines, other) if not no_score])
        taken = iter(report.items)
        return replace(report, items=[
            AppendItem(kind_of(line), line_id(line), "refused", "it is not a score line; write it with: record add")
            if no_score else next(taken) for line, no_score in zip(lines, other)])


def _reading(args: Any) -> dict[str, Any]:
    from ...contracts import LOG_SCHEMA
    from ...contracts.lines import new_id
    from ...output import EXIT_USER
    from ..common import Stop, now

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
    line.update((m, getattr(args, m)) for m in ("by", "criterion", "better", "rubric", "call", "replaces")
                if getattr(args, m) is not None)
    line["at"] = now() if args.at is None else args.at
    line["id"] = new_id("s_", line) if args.id is None else args.id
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
