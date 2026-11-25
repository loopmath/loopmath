"""`score steps`: which step drives the final value."""

from __future__ import annotations

from typing import Any

from .study import fit_of, fit_options, print_said, study_argument, study_folder, value_of


def add(group: Any) -> None:
    """Add the command."""
    parser = group.command("steps", run, "which step drives the final value: measured swaps, hints, swaps not run")
    study_argument(parser)
    fit_options(parser)
    parser.add_argument("--value", metavar="FILE", help="the weights, gates and goal (default: the study's)")
    parser.add_argument("--reference", metavar="ARM", help="the arm that swaps are measured against")
    parser.add_argument("--pool", action="store_true", help="add a main effects fit across all arms")
    parser.add_argument("--seed", type=int, default=0)


def run(args: Any, app: Any) -> int:
    """Print what the fit says of the steps."""
    from ...score import tools

    with study_folder(args, app) as (name, _, folder):
        said = tools.run("steps", "steps", args.json, fit=fit_of(args, app, name, folder), study=str(folder),
                         value=value_of(args, folder), strict=args.strict, reference=args.reference, pool=args.pool,
                         runs=None, seed=args.seed, allow_unconverged=args.allow_unconverged)
        return print_said(args, said, {"study": name})
