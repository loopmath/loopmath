"""`score simulate`: write a study folder with a known truth."""

from __future__ import annotations

from typing import Any

from .study import print_said, refusals


def add(group: Any) -> None:
    """Add the command."""
    parser = group.command("simulate", run, "write a study folder with a known truth")
    parser.add_argument("spec", nargs="?", metavar="SPEC", help="a spec file, or a name of the catalog")
    parser.add_argument("--list", action="store_true", help="list the catalog")
    parser.add_argument("--out", metavar="FOLDER", help="the folder to write")
    parser.add_argument("--seed", type=int, default=0)


def run(args: Any, app: Any) -> int:
    """Write the folder. Every run of it is marked simulated, so study import needs --allow-simulated."""
    from ...score import tools

    with refusals():
        said = tools.run("simulate", "simulate", args.json, spec=args.spec, list=args.list, out=args.out,
                         seed=args.seed)
    return print_said(args, said)
