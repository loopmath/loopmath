"""`route finish`: close an open run and write it to the log as one run line with its document (D1)."""

from __future__ import annotations

from typing import Any

SCHEMA = "loopmath.finish/1"


def add(group: Any) -> None:
    """Add the command."""
    parser = group.command("finish", run, "close an open run, and write it to the log")
    parser.add_argument("--run", default=None, metavar="RUN", help="the run route start opened (default: the only "
                        "open one)")
    parser.add_argument("--status", default="done", choices=["done", "failed"], help="how the run ended: failed when "
                        "an agent failed to finish, whatever the verdict (default: done)")
    parser.add_argument("--usd", type=float, default=None, metavar="X", help="what the run cost, in dollars")
    parser.add_argument("--verified", action="append", default=[], metavar="NAME=VERDICT",
                        help="a verdict checked by a program, such as tests=pass (repeatable)")
    parser.add_argument("--reported", action="append", default=[], metavar="NAME=VERDICT",
                        help="a verdict someone reported, such as referee=accept (repeatable)")
    parser.add_argument("--score", action="append", default=[], metavar="NAME=VALUE",
                        help="a score, such as heldout_perf=2412 (repeatable)")
    parser.add_argument("--ended-at", default=None, metavar="TIME", help="when the run ended (default: now)")


def run(args: Any, app: Any) -> int:
    """Close the run, write its line, and say what it was."""
    from ...belief.rules import resolve_rule_or_default
    from ...contracts import cost
    from ...output import EXIT_LOCKED, EXIT_NOT_FOUND, EXIT_USER, fmt_usd
    from ...route import live
    from ...store.lock import StoreLocked
    from ..common import Stop, emit

    import math

    if app.home is None:
        raise Stop("an open run is kept under the root folder; name it with --home")
    if args.usd is not None and not (math.isfinite(args.usd) and args.usd >= 0):
        raise Stop(f"--usd is what the run cost in dollars, a finite number at least 0; got {args.usd}", EXIT_USER)
    ident = args.run
    if ident is None:
        held = [d["run"].get("id") for d in live.open_runs(app.home)]
        if len(held) != 1:
            raise Stop("name the run with --run" + (f"; the open runs are {', '.join(map(str, held))}" if held
                                                    else "; no run is open"), EXIT_USER)
        ident = held[0]
    try:
        at = live.end_of(args.ended_at)  # one time, at one precision, for the end, these signals and the event
        doc = live.load(app.home, ident)
        rule = resolve_rule_or_default(doc)
        signals = [live.signal(ident, "verdict", name, value, tier, at=at)
                   for tier, items in (("verified", args.verified), ("reported", args.reported))
                   for name, value in live.pairs(items, f"--{tier}")]
        signals += [live.signal(ident, "score", name, value, "reported", at=at, rule=rule)
                    for name, value in live.pairs(args.score, "--score")]
        done = live.finish(app, ident, status=args.status, ended_at=at, usd=args.usd, signals=signals)
    except live.NotOpen as exc:
        raise Stop(exc.args[0], EXIT_NOT_FOUND) from None
    except StoreLocked as exc:  # a RuntimeError, so before those: lock contention is exit 4 (contracts 3.14)
        raise Stop(str(exc), EXIT_LOCKED, "try again") from None
    except (ValueError, RuntimeError) as exc:
        raise Stop(str(exc), EXIT_USER) from None
    except OSError as exc:
        raise Stop(f"the run cannot be written: {exc}", EXIT_USER, "run the same finish again") from None
    outcome, evidence = live.evidence(done.document)
    usd, _ = cost.run_usd(done.document)
    payload = {"schema": SCHEMA, "run": ident, "status": done.line["status"], "outcome": outcome,
               "z": getattr(evidence, "z", None), "usd": usd, "line": done.line, "written": done.written,
               "again": done.again, "signals": [s["id"] for s in signals] if not done.again else []}
    text = [f"{ident} finished: {done.line['status']}, outcome {outcome}, "
            f"{fmt_usd(usd) if usd is not None else 'cost unknown'}; the log has its line ({done.written})"]
    if done.again:
        text.append("note: an earlier finish had closed this run; its document is written as that finish made it, "
                    "and the flags of this one are not used")
    return emit(args, payload, "\n".join(text))
