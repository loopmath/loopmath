"""`prior state`: state one thing that is known before the first run."""

from __future__ import annotations

from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    parser = group.command("state", run, "state the quality or the cost of a candidate, before its first run")
    parser.add_argument("--experiment", metavar="ID", help="the experiment (default: the only one there is)")
    parser.add_argument("--about", required=True, choices=["quality", "cost"], help="what the statement is about")
    parser.add_argument("--candidate", required=True, metavar="NAME", help="the candidate it is about")
    parser.add_argument("--versus", metavar="NAME",
                        help="another candidate: the value is how much more the first one has than this one")
    parser.add_argument("--value", required=True, metavar="NUMBER",
                        help="a quality on the scale of the goal's score, or the dollars of a run")
    parser.add_argument("--sd", required=True, metavar="NUMBER",
                        help="how far off it may be, as one standard deviation in the unit of the value")
    parser.add_argument("--by", metavar="NAME", help="who states it")
    parser.add_argument("--why", metavar="TEXT", help="where it comes from, kept in the line")


def run(args: Any, app: Any) -> int:
    """Check the statement and write its line, unless one that says the same holds already."""
    from ...prior import show, state
    from ..common import Stop, emit, experiment_of, now
    from . import number, put, words

    value, sd = number("--value", args.value), number("--sd", args.sd)
    source = {m: v for m, v in (("by", words("--by", args.by)), ("why", words("--why", args.why))) if v is not None}
    ident, at = experiment_of(args, app), now()
    held: dict[str, Any] = {}

    def make() -> list[dict[str, Any]]:
        found = app.store.experiment(ident)
        said = state.stated(found, app.designer.design(found, ()).keys, about=args.about, candidate=args.candidate,
                            versus=args.versus, value=value, sd=sd)
        said["source"] = {"kind": "stated", **source, **state.given(found, args.about, value, sd)}
        same = [x for x in found.priors if x["event"] == "prior" and state.says(x["statement"]) == state.says(said)]
        held["beside"] = [x["id"] for x in found.priors if x["event"] == "prior" and x not in same and
                          all(x["statement"].get(m) == said[m] for m in ("about", "candidate", "versus"))]
        held["line"] = same[0] if same else state.line_of(found, said, at)
        return [] if same else [held["line"]]

    try:
        written = bool(put(app, make))
    except state.BadStatement as exc:
        raise Stop(str(exc)) from None
    said = show.statement(held["line"])
    text = [f"{said['line']} {'is written' if written else 'says this already, so nothing was written'}",
            show.sentence(said)]
    if held["beside"]:
        text.append(f"It holds beside {', '.join(held['beside'])}, about the same. Take one out with: prior remove ID")
    return emit(args, {"schema": "loopmath.prior_state/1", "experiment": ident, "written": written, "statement": said,
                       "beside": held["beside"]}, "\n".join(text))
