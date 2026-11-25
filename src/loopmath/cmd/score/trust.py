"""`score trust`: how far the numbers of a study can be trusted. It gives numbers, and Decide alone says what to do."""

from __future__ import annotations

import sys
from typing import Any

from .study import fit_of, fit_options, study_argument, study_folder, value_of


def add(group: Any) -> None:
    """Add the command."""
    parser = group.command("trust", run, "each arm's value and chance to pass its gates, with their intervals")
    study_argument(parser)
    fit_options(parser)
    parser.add_argument("--value", metavar="FILE", help="the weights, gates and goal (default: the study's)")
    parser.add_argument("--reference", metavar="ARM",
                        help="the arm the others are compared with (default: the value file's, else the first)")
    parser.add_argument("--labels", nargs="+", metavar="PLAN",
                        help="the plans that people's labels answer: adds what the labels alone say of each arm")
    parser.add_argument("--seed", type=int, default=0)


def run(args: Any, app: Any) -> int:
    """Print the numbers."""
    from ...score import tools
    from ..common import emit

    with study_folder(args, app) as (name, _, folder):
        payload = tools.trust(fit_of(args, app, name, folder), value_of(args, folder), str(folder), args.reference,
                              args.strict, args.allow_unconverged, args.seed, args.labels)
    for line in payload["warnings"]:
        print(f"warning: {line}", file=sys.stderr)
    return emit(args, {**payload, "study": name}, tools.trust_text(payload))
