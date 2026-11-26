"""`experiment size`: how many runs an experiment needs to find a gain, from the size table of the error study."""

from __future__ import annotations

from typing import Any

GOALS = ("best_under_cost", "cheapest_within_margin", "cost_per_accepted")


def add(group: Any) -> None:
    """Add the command."""
    parser = group.command("size", run, "how many runs find a gain, as the error study measured it")
    parser.add_argument("--experiment", metavar="ID", help="read the goal, the candidates and the budget of this "
                        "experiment in the log")
    parser.add_argument("--goal", choices=GOALS, help="the goal (default: best_under_cost)")
    parser.add_argument("--candidates", type=int, metavar="N", help="how many candidates, the base counted "
                        "(default: 2)")
    parser.add_argument("--gain", type=float, metavar="G", default=0.1, help="the gain in quality to find, on 0 "
                        "to 1 (default: 0.1); under cost_per_accepted, the rise in the share of runs accepted; the "
                        "margin goal reads a candidate as good and 30%% cheaper")
    parser.add_argument("--power", type=float, metavar="P", default=0.8, help="the share of experiments that must "
                        "find it (default: 0.8)")


def run(args: Any, app: Any) -> int:
    """Print what the size table says. Nothing is written to the log."""
    from ...errors import size, table
    from ..common import Stop, emit, experiment_of

    if not 0 < args.power < 1:
        raise Stop("--power is a share between 0 and 1")
    if args.gain <= 0:
        raise Stop("--gain must be above 0")
    goal, candidates, budget, ident = args.goal or "best_under_cost", args.candidates or 2, None, None
    sure = None
    if args.experiment is not None:
        found = app.store.experiment(experiment_of(args, app))
        ident, goal, candidates = found.id, args.goal or found.goal.kind, args.candidates or len(found.names)
        budget = (found.budget or {}).get("runs") if isinstance(found.budget, dict) else None
        sure = found.sure
    if candidates < 2:
        raise Stop("--candidates counts the base, so it is at least 2")
    gain = None if goal == "cheapest_within_margin" else args.gain
    if sure is not None:  # the contract honours it; the size table was measured with the table's line
        said = {"goal": goal, "candidates": candidates, "gain": gain, "power": args.power, "rows": [],
                "blocks": None, "runs": None,
                "why": f"the experiment states its own sure, {sure:g}: its error rate and the runs it needs are not "
                       f"measured (the size table and the error rates were measured with the table's line)"}
        line, rate = sure, None
    else:
        said = size.advice(goal, candidates, gain, args.power)
        looks = None if said["blocks"] is None else -(-said["blocks"] // 4)
        line, rate = None if looks is None else table.line(goal, candidates, looks), table.ALPHA
    held = {"schema": "loopmath.experiment_size/1", "experiment": ident, **said, "budget_runs": budget,
            "error_rate": rate, "line": line, "sure_stated": sure is not None,
            "measured": "simulated experiments with the real policy and engine; see docs/error-rates.md"}
    return emit(args, held, text(held))


def text(held: dict[str, Any]) -> str:
    """The answer in words, with the measured rows."""
    gain = held.get("gain_read", held["gain"])
    if held["goal"] == "cheapest_within_margin":
        what = "a candidate 30% cheaper and as good"
    elif held["goal"] == "cost_per_accepted":
        what = f"a rise of {gain:g} in the share of runs accepted"
    else:
        what = f"a gain of {gain:g} in quality"
    cut = next((r.get("effect") for r in held["rows"] if r.get("effect") is not None), None)
    if held["goal"] == "cost_per_accepted" and cut is not None:
        what += f" ({cut:.0%} fewer dollars for each accepted result, on average)"
    out = [f"{held['goal']}, {held['candidates']} candidates, {what}:"]
    if held["blocks"] is not None:
        out.append(f"  {held['blocks']} blocks ({held['runs']} runs) found it in at least {held['power']:.0%} of "
                   f"experiments; the line aims at wrong adoptions in {held['error_rate']:.0%} of experiments when "
                   f"nothing is better (a target: docs/error-rates.md gives the measured rates)")
    else:
        out.append(f"  {held['why']}")
    if held["sure_stated"]:
        out.append(f"  the line of its verdicts is its own: {held['line']:g}")
    if held["rows"]:
        out.append("  blocks  runs  found  runs used  dollars")
        for row in held["rows"]:
            found = "n/a" if row["found"] is None else f"{row['found']:.0%}"
            out.append(f"  {row['blocks']:>6}  {row['runs']:>4}  {found:>5}  {row['runs_mean'] or 0:>9.1f}  "
                       f"{row['usd_mean'] or 0:>7.2f}")
    if held["budget_runs"] is not None:
        out.append(f"  the experiment's budget is {held['budget_runs']} runs")
    if held.get("candidates_read", held["candidates"]) != held["candidates"]:
        out.append(f"  read from the rows of {held['candidates_read']} candidates")
    return "\n".join(out)
