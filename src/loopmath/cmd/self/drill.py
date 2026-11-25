"""`self drill`: play a made up customer through the loop on this installation, and check every answer."""

from __future__ import annotations

from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    parser = group.command("drill", run, "play a made up customer through the loop, and check every answer")
    parser.add_argument("--tier", choices=["quick", "full"], default="quick",
                        help="quick: the base scenario and every single change; full: every pair of changes on "
                             "three seeds (default: quick)")
    parser.add_argument("--only", metavar="TEXT",
                        help="only the scenarios and stories whose name holds this text, as fault=")
    parser.add_argument("--every", type=int, default=1, metavar="N",
                        help="check every Nth answer and every stop (default: 1, every answer)")
    parser.add_argument("--runner", metavar="CMD",
                        help="make the runs with this command, as your own adapter would; what it reads and prints "
                             "is in loopmath/kit/thin/runner.py")
    parser.add_argument("--keep", metavar="DIR", help="keep the scratch folders in this folder")


def run(args: Any, app: Any) -> int:
    """Play the tier in scratch folders, on the implementations of this application. Its own log and store are
    not touched."""
    import sys

    from ...kit.thin.drill import drill
    from ...output import EXIT_OK, EXIT_USER
    from ..common import Stop, emit

    if args.every < 1:
        raise Stop("--every: a whole number above 0", EXIT_USER)

    def said(played: Any) -> None:
        end = played.skipped or played.verdict or "no stop"
        print(f"{played.scenario.name}: {end}, {len(played.problems)} problems", file=sys.stderr)

    report = drill(args.tier, use=dict(app.use), only=args.only, deep=args.every, keep=args.keep,
                   runner=args.runner, said=None if args.json else said)
    if not report.played and not report.stories:
        raise Stop(f"no scenario of the {args.tier} tier has {args.only!r} in its name", EXIT_USER)
    emit(args, {"schema": "loopmath.drill/1", "tier": args.tier, **report.data()}, report.text())
    return EXIT_OK if report.ok else EXIT_USER
