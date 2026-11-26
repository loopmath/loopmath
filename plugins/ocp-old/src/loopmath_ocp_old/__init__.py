"""loopmath's plugin for OCP 0.1 and 0.2: `loopmath ocp-old migrate`, which converts old documents and contract v3 run
files to OCP 0.3, or to 0.4.

The migration itself (`loopmath.ocp.migrate`) stays in loopmath, as `record` and `run import` migrate a 0.1 or 0.2
document they are given; this plugin holds the command."""


def join(host):
    """What the entry point names."""
    host.add_command("ocp-old", "migrate", migrate)


def migrate(parser):
    """convert OCP v0.1 and v0.2 documents and contract v3 run files to v0.3, or to v0.4 with --to 0.4

    The inputs are never changed."""
    parser.add_argument("files", nargs="+", metavar="FILE")
    parser.add_argument("--out", default=None, metavar="DIR", help="write each result to DIR as NAME.ocp.json; a "
                        "result with errors is never written (needed for several files unless --json)")
    parser.add_argument("--to", default="0.3", choices=("0.3", "0.4"), help="the OCP version to write (default 0.3; "
                        "0.4 also takes v0.3 and v0.4 inputs)")
    return run_migrate


def run_migrate(args, app):
    """Each file migrated: printed, written under --out, or with --json reported in one object."""
    from loopmath.ocp.commands import migrate as handler

    args.json = bool(getattr(args, "json", False))
    return handler(args)
