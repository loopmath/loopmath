"""`route plan`: slates worth running over a backlog, within a budget, on the live belief (today's `plan`,
experimental)."""

from __future__ import annotations

from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    from .pick import rule_flags

    parser = group.command("plan", run, "experimental: slates worth running over a backlog, within a budget")
    parser.add_argument("--backlog", required=True, metavar="tasks.jsonl", help='one task as JSON per line, such as '
                        '{"type": "bug_fix", "repo": "acme/api", "title": "..."}')
    parser.add_argument("--budget-usd", required=True, type=float, metavar="X",
                        help="dollars to spend over the whole backlog")
    parser.add_argument("--slate-size", type=int, default=2, help="runs per slate (default 2)")
    parser.add_argument("--max-slates", type=int, default=None, metavar="N", help="stop after N slates")
    parser.add_argument("--members", default="goal+explore", choices=["goal+explore", "grid"],
                        help="the goal plus exploration picks from the belief, or a covering grid over the catalog")
    parser.add_argument("--models", default=None, metavar="M,M,...", help="restrict candidate models")
    rule_flags(parser)


def run(args: Any, app: Any) -> int:
    """Plan on the live belief, with the log as the history."""
    from ...contracts import pipeline
    from ...recommend.backlog import plan_command
    from ...route.history import LogHistory

    pipeline.refresh(app)
    live = app.live_belief()
    args.home = None if app.home is None else str(app.home)
    return plan_command(args, belief=getattr(live, "state", live), history=LogHistory(app.store, app.home))
