"""`route workflows`: the catalog and the user's workflows: list, show, validate, diff (today's `workflows`)."""

from __future__ import annotations

from typing import Any

NAME_HELP = ("a catalog name, a user workflow (id or file stem), a file (workflow TOML, configuration or run JSON, run "
             "folder) or a cfg_ id, looked up in the picks and runs of the log")


def add(group: Any) -> None:
    """Add the command."""
    from ..entry import common

    parser = group.command("workflows", listed, "the catalog and your workflows: list, show, validate, diff")
    parts = parser.add_subparsers(dest="part", metavar="part")
    shown = parts.add_parser("list", help="list the catalog and your workflows")
    shown.set_defaults(_run=listed, _name="route workflows list")
    one = parts.add_parser("show", help="show one workflow")
    one.add_argument("id", metavar="ID", help=NAME_HELP)
    one.set_defaults(_run=show, _name="route workflows show")
    check = parts.add_parser("validate", help="validate a workflow TOML file")
    check.add_argument("file", metavar="FILE", help="a workflow TOML file")
    check.set_defaults(_run=validate, _name="route workflows validate")
    two = parts.add_parser("diff", help="the differences between two workflows or configurations")
    two.add_argument("a", metavar="A", help=NAME_HELP)
    two.add_argument("b", metavar="B", help="the same kinds as A")
    two.set_defaults(_run=diff, _name="route workflows diff")
    for part in (shown, one, check, two):
        common(part)


def _carried(args: Any, app: Any) -> Any:
    """The arguments as today's handlers read them: the root folder, and the log as the history of cfg_ ids."""
    from ...route.history import LogHistory

    args.home = None if app.home is None else str(app.home)
    args.history = LogHistory(app.store, app.home)
    if getattr(args, "part", None) in ("show", "diff"):  # a cfg_ id is looked up in the log
        from ...contracts import pipeline

        pipeline.refresh(app)
    return args


def listed(args: Any, app: Any) -> int:
    """List the workflows."""
    from ...workflows import commands

    return commands.list_workflows(_carried(args, app))


def show(args: Any, app: Any) -> int:
    """Show one workflow."""
    from ...workflows import commands

    return commands.show(_carried(args, app))


def validate(args: Any, app: Any) -> int:
    """Validate a workflow file."""
    from ...workflows import commands

    return commands.validate(_carried(args, app))


def diff(args: Any, app: Any) -> int:
    """The differences between two."""
    from ...workflows import commands

    return commands.diff(_carried(args, app))
