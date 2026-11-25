"""`score rubric`: check a rubric and the files that name its components, and report its health from a fit."""

from __future__ import annotations

from typing import Any

from .study import STUDY_HELP, fit_of, fit_options, print_said, refusals, study_folder


def add(group: Any) -> None:
    """Add the command."""
    from ..entry import common

    parser = group.command("rubric", run, "check a rubric, and report its health from a fit")
    parser.set_defaults(_verb=None)
    verbs = parser.add_subparsers(dest="verb", metavar="verb")

    def verb(name: str, call: Any, says: str) -> Any:
        made = verbs.add_parser(name, help=says, description=says)
        common(made)
        made.set_defaults(_verb=call, _name=f"score rubric {name}")
        return made

    one = verb("check", check, "check a rubric file, or the rubric of a study")
    one.add_argument("rubric", nargs="?", metavar="FILE", help="the rubric (default: that of the study)")
    one.add_argument("--study", metavar="STUDY", help=STUDY_HELP)
    one.add_argument("--judges", metavar="FILE")
    one.add_argument("--value", metavar="FILE")
    one.add_argument("--items", metavar="FILE")
    one = verb("health", health, "what a fit says of the rubric: spread, overlap, weights, what a judge cannot read")
    one.add_argument("study", nargs="?", metavar="STUDY", help=STUDY_HELP)
    fit_options(one, strict=False)


def run(args: Any, app: Any) -> int:
    """Run the verb."""
    from ..common import Stop

    if args._verb is None:
        raise Stop("score rubric needs a verb: check, health")
    return args._verb(args, app)


def check(args: Any, app: Any) -> int:
    """Check a rubric and what names its components."""
    from ...score import tools
    from ..common import Stop

    if args.rubric is not None:
        if args.study is not None:
            raise Stop("give a rubric file or --study, not both")
        with refusals():
            said = tools.run("rubric", "rubric check", args.json, rubric=args.rubric, judges=args.judges,
                             value=args.value, items=args.items, fit=None, allow_unconverged=False)
        return print_said(args, said)
    with study_folder(args, app) as (name, found, folder):
        said = _of_study(args, found, folder, "rubric check")
    return print_said(args, said, {"study": name})


def health(args: Any, app: Any) -> int:
    """What a fit says of the rubric of a study."""
    with study_folder(args, app) as (name, found, folder):
        args.judges = args.value = args.items = None
        said = _of_study(args, found, folder, "rubric health", fit_of(args, app, name, folder))
    return print_said(args, said, {"study": name})


def _of_study(args: Any, found: Any, folder: Any, name: str, fit: str | None = None) -> Any:
    from ...eval.contracts import ITEMS_FILE
    from ...score import study, tools

    return tools.run("rubric", name, args.json, rubric=str(folder / study.RUBRIC),
                     judges=args.judges or str(folder / study.JUDGES),
                     value=args.value or (None if found.value is None else str(folder / study.VALUE)),
                     items=args.items or (str(folder / ITEMS_FILE) if found.items else None), fit=fit,
                     allow_unconverged=getattr(args, "allow_unconverged", False))
