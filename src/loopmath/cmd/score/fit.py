"""`score fit`: fit the quality and judge model to a study of the log."""

from __future__ import annotations

from typing import Any

from .study import print_said, study_argument, study_folder


def add(group: Any) -> None:
    """Add the command."""
    parser = group.command("fit", run, "fit the quality and judge model to a study")
    study_argument(parser)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--structure", metavar="FORM",
                        help="covariance form: full, diag or factor:K (default: full to 8 dimensions, factor:2 above)")
    parser.add_argument("--halo", choices=["factor", "full"], default="factor", help="halo form")
    parser.add_argument("--cuts", choices=["fixed", "free"], default="fixed", help="cut points of levels scales")
    parser.add_argument("--terms", action="append", metavar="NAME=on|off|auto",
                        help="switch an optional term (family, judge_input) on, off or auto (repeatable)")
    parser.add_argument("--draws", type=int, metavar="N", help="posterior draws per chain")
    parser.add_argument("--chains", type=int, metavar="N")
    parser.add_argument("--keep-draws", type=int, default=1000, metavar="N",
                        help="draws in the draws file (default 1000)")
    parser.add_argument("--components", nargs="+", metavar="ID", help="fit only these components")
    parser.add_argument("--check-only", action="store_true", help="print what the design can identify, and stop")
    parser.add_argument("--allow-simulated", action="store_true", help="fit a study that holds simulated runs")
    parser.add_argument("--out", metavar="FILE", help="the fit to write (default: the study's own)")
    parser.add_argument("--engine", choices=["pymc", "laplace"], default="laplace",
                        help="laplace is fast and needs no extra; pymc samples and needs the [bayes] extra")


def run(args: Any, app: Any) -> int:
    """Fit. A study is read from the log, and the fit is the one that today's command makes of its tables."""
    from ...score import study, tools
    from ..common import Stop

    if app.home is None and args.out is None and not args.check_only:
        raise Stop("there is no root folder to write the fit to", hint="name the file with --out FILE")
    with study_folder(args, app) as (name, found, folder):
        said = tools.run("fit", "fit", args.json, study=str(folder), rubric=str(folder / study.RUBRIC),
                         judges=str(folder / study.JUDGES), seed=args.seed, structure=args.structure, halo=args.halo,
                         cuts=args.cuts, terms=args.terms, draws=args.draws, chains=args.chains,
                         keep_draws=args.keep_draws, components=args.components, check_only=args.check_only,
                         allow_simulated=args.allow_simulated, out=args.out or str(folder / study.FIT),
                         engine=args.engine)
        return print_said(args, said, {"study": name})
