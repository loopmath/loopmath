"""The command line: `python -m loopmath.cmd`.

One folder per group. A group loads every module of its folder in name order and calls its `add(group)`, so a command is
added by adding a file. `group.command(name, run, help)` adds a command to the group and `group.default(run)` makes the
group a command itself; both give an `argparse` parser for its options. `run(args, app)` gets the parsed options and the
application and gives an exit code of `loopmath.output`. A module imports what it needs inside `run`, so that printing help
stays quick. Shared helpers are in `loopmath.cmd.common`.
"""

from .entry import GROUPS, main

__all__ = ["GROUPS", "main"]
