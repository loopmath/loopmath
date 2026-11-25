"""`score judges`: each judge's bias, disagreement, noise and cost, which judge to use, and how many repeats."""

from __future__ import annotations

from typing import Any

from .study import fit_of, fit_options, print_said, study_argument, study_folder


def add(group: Any) -> None:
    """Add the command."""
    parser = group.command("judges", run, "each judge's bias, noise and cost: which judge, and how many repeats")
    study_argument(parser)
    fit_options(parser)
    parser.add_argument("--target-error", type=float, metavar="X",
                        help="the error to reach, on the scale of the fit: lists the cheapest judge and repeats for it")
    parser.add_argument("--budget-usd", type=float, metavar="USD",
                        help="the dollars per output: lists the judge and repeats with the least error within them")


def run(args: Any, app: Any) -> int:
    """Print what the fit says of the judges. With no run that two judges read, the noise of a judge is one sum with the
    spread between runs, and that is said in place of the number."""
    from ...score import NOISE_UNKNOWN, study, tools

    with study_folder(args, app) as (name, found, folder):
        said = tools.run("judges", "judges", args.json, fit=fit_of(args, app, name, folder), study=str(folder),
                         strict=args.strict, allow_unconverged=args.allow_unconverged, target_error=args.target_error,
                         budget_usd=args.budget_usd)
        why = None if study.read_twice(found) else NOISE_UNKNOWN
        return print_said(args, said, {"study": name, "noise_why": why},
                          "" if why is None else f"\ntau, the noise of a judge on a run: {why}\n")
