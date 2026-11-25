"""`prior from-scores`: start from scores that were there before the experiment."""

from __future__ import annotations

from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    parser = group.command("from-scores", run, "start from earlier scores of the candidates")
    parser.add_argument("--experiment", metavar="ID", help="the experiment (default: the only one there is)")
    parser.add_argument("--file", required=True, metavar="FILE",
                        help="JSON lines with a candidate and a value each, the value on the scale of the goal's score, "
                             "or - for standard input")
    parser.add_argument("--weight", metavar="N",
                        help="the most runs the scores of one candidate weigh (default, and at most: the experiment's "
                             "min_runs)")


def run(args: Any, app: Any) -> int:
    """Write one statement for each candidate with earlier scores. With a candidate that cannot be taken, nothing is
    written."""
    from pathlib import PurePath

    from ...contracts.canon import sha256
    from ...output import counted
    from ...prior import scores, show, source, state
    from ..common import Stop, emit, experiment_of, now, read_bytes
    from . import number, put

    weight = None if args.weight is None else number("--weight", args.weight)
    if weight is not None and weight < scores.LEAST:
        raise Stop(f"--weight: a number of runs above 0 is required, {scores.LEAST:g} at least, got {args.weight}")
    data = read_bytes(args.file)
    rows = _rows(data)
    name = "standard input" if args.file == "-" else PurePath(args.file).name
    come_from = {"file": name.encode("utf-8", errors="replace").decode("utf-8"), "sha256": sha256(data)}
    ident, at = experiment_of(args, app), now()
    held: dict[str, Any] = {}

    def make() -> list[dict[str, Any]]:
        found = app.store.experiment(ident)
        keys, alike = app.designer.design(found, ()).keys, source.candidates(found)
        earlier, held["empty"] = scores.read(found, rows)
        new = [state.line_of(found, said, at) for said in scores.statements(found, keys, earlier, weight, come_from)]

        def ours(line: Any) -> bool:
            name = line["statement"]["candidate"]
            return any(keys.get(name) == keys[n] or alike.get(name) == alike[n] for n in earlier)

        mine = [x for x in source.earlier_of(found) if ours(x)]
        held["most"], held["lines"] = scores.most_runs(found, weight), new
        if not mine:
            return new

        def made(line: Any) -> tuple[Any, ...]:
            return *state.says(line["statement"]), source.source_of(line["statement"]).get("sha256")

        if {made(x) for x in mine} == {made(x) for x in new}:  # the same file again
            used = {x["id"] for x in source.select(found)[0]}
            held["lines"] = [x for n in found.names for x in mine if x["statement"]["candidate"] == n and x["id"] in used]
            return []
        raise Stop("earlier scores of " + ", ".join(dict.fromkeys(x["statement"]["candidate"] for x in mine)) +
                   " are in already, and to count some twice would weigh too much", hint="take them out first: "
                   + " and ".join(f"prior remove {x['id']}" for x in mine))

    try:
        written = bool(put(app, make))
    except scores.BadScores as exc:
        raise Stop(f"{name}: {exc}") from None
    lines = held["lines"]
    text = [f"{counted(len(lines), 'statement')} {'written' if written else 'there already, so nothing was written'}"]
    if weight is not None and weight > held["most"]:
        text.append(f"The weight is {held['most']:g} runs: the experiment's min_runs is the most it can be.")
    if held["empty"]:
        text.append(f"{counted(held['empty'], 'line')} with no value left out")
    out = [show.statement(line) for line in lines]
    text += [f"  {one['line']}  {show.sentence(one)}" for one in out]
    text.append("They move the first answers and count as no run, so a verdict rests on the experiment's own runs.")
    return emit(args, {"schema": "loopmath.prior_from_scores/1", "experiment": ident, "written": written,
                       "most_runs": held["most"], "left_out": held["empty"], "statements": out}, "\n".join(text))


def _rows(data: bytes) -> list[tuple[int, Any]]:
    """The numbered JSON values of the lines. One that is not JSON is given as its text, so it is named by its number."""
    from ...contracts.lines import split
    from ...contracts.values import loads

    out: list[tuple[int, Any]] = []
    for n, text in split(data + b"\n")[0]:
        try:
            out.append((n, loads(text)))
        except (ValueError, RecursionError):
            out.append((n, text))
    return out
