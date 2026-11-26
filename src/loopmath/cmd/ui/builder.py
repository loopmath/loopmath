"""`ui builder`: build a workflow on a local page and see its estimates change, from the live belief."""

from __future__ import annotations

from typing import Any

HORIZON = ("the run's wall-clock time budget: 8h, 90m or seconds; none for open-ended (default: the one the belief "
           "recorded for this task, else open-ended)")


def add(group: Any) -> None:
    """Add the command, with the task and rule options of the builder of today, less `--fit` and `--rec`: the live
    belief has no fit, and so no recommendation of one."""
    p = group.command("builder", run, "build a workflow on a local page and see its estimates change, from the "
                                      "belief of what the log holds (on 127.0.0.1, Ctrl+C stops it)")
    p.add_argument("--task-file", default=None, metavar="FILE", help="the task as a JSON file, instead of the flags "
                                                                     "below")
    p.add_argument("--type", dest="task_type", default=None, metavar="T", help="task type")
    p.add_argument("--repo", default=None, metavar="R", help="repository as owner/name, e.g. acme/api")
    p.add_argument("--subtype", default=None, metavar="S", help="your own subtype of the task type")
    p.add_argument("--title", default=None, metavar="TEXT", help="a short title for the task")
    p.add_argument("--feature", action="append", default=[], metavar="K=V", help="task feature (repeatable)")
    p.add_argument("--horizon", default=None, metavar="TIME", help=HORIZON)
    p.add_argument("--base-commit", default=None, metavar="SHA", help="the commit the work starts from")
    rule = p.add_mutually_exclusive_group()
    rule.add_argument("--rule", default=None, metavar="RULE", help="a named acceptance rule from config")
    rule.add_argument("--target", default=None, metavar="NAME>=X", help="score-target rule, quoted: e.g. "
                                                                         "'heldout_perf>=2400'")
    p.add_argument("--goal", default=None, choices=["default", "p50", "p70", "p80", "p90", "p95", "p99"],
                   help="the pick to aim for, as for recommend (default: config goal)")
    p.add_argument("--usual", default=None, metavar="CFG", help="a configuration id to treat as the usual one")
    p.add_argument("--workflow", action="append", default=[], metavar="FILE.toml",
                   help="also consider this workflow (repeatable)")
    p.add_argument("--models", default=None, metavar="M,M,...", help="restrict candidate models")
    p.add_argument("--start", default=None, metavar="CFG", help="open this configuration first: a cfg_ id of the "
                                                                "recommendation or of the recorded runs")
    p.add_argument("--port", type=int, default=0, metavar="N", help="port on 127.0.0.1 (default 0: a free port)")
    p.add_argument("--no-open", action="store_true", help="print the address without opening the browser")


def run(args: Any, app: Any) -> int:
    """Serve the page until it is stopped. With `--json` the address is printed as one object."""
    from ...builder.server import serve
    from ...ui import live

    return serve(args, live(app))
