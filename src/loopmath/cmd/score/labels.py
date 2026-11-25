"""`score labels`: what a person should score or compare next."""

from __future__ import annotations

from typing import Any

from .study import fit_of, fit_options, print_said, study_argument, study_folder


def add(group: Any) -> None:
    """Add the command."""
    parser = group.command("labels", run, "rank what a person should score or compare next")
    study_argument(parser)
    fit_options(parser)
    parser.add_argument("--value", metavar="FILE", help="the weights, gates and goal, for active mode")
    parser.add_argument("--mode", choices=["pilot", "active"], default="pilot",
                        help="pilot: a blind stratified random sample; active: ranked by what a label teaches")
    parser.add_argument("--n", type=int, metavar="N", help="the budget, in assignments")
    parser.add_argument("--minutes", type=float, metavar="M", help="the budget, in the person's minutes")
    parser.add_argument("--ask", choices=["scores", "pairs", "auto"], default="scores")
    parser.add_argument("--reviewer", metavar="ID", help="the person the assignments are for")
    parser.add_argument("--overlap", metavar="ID", help="a second person, for overlap assignments")
    parser.add_argument("--components", nargs="+", metavar="ID", help="only these components")
    parser.add_argument("--arms", nargs="+", metavar="ARM", help="only targets of these arms")
    parser.add_argument("--uniform-share", type=float, default=0.2, metavar="X",
                        help="the share of the budget drawn uniformly at random (default 0.2)")
    parser.add_argument("--repeat-share", type=float, default=0.1, metavar="X",
                        help="the share that repeats or overlaps earlier assignments (default 0.1)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", metavar="FILE", help="the plan to write, for score sheet")
    parser.add_argument("--explain", metavar="ID", help="say why one assignment was ranked where it was")


def run(args: Any, app: Any) -> int:
    """Make a plan. One that would tell the person the arm is refused."""
    from ...score import tools

    with study_folder(args, app) as (name, _, folder):
        said = tools.run("labels", "labels", args.json, fit=fit_of(args, app, name, folder), study=str(folder),
                         strict=args.strict, allow_unconverged=args.allow_unconverged, value=args.value, mode=args.mode,
                         n=args.n, minutes=args.minutes, ask=args.ask, reviewer=args.reviewer, overlap=args.overlap,
                         components=args.components, arms=args.arms, uniform_share=args.uniform_share,
                         repeat_share=args.repeat_share, seed=args.seed, out=args.out, form=None, explain=args.explain)
        return print_said(args, said, {"study": name})
