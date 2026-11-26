"""`loopmath analyze-e0` arguments, for the old command line only.

The E0 walkdown left loopmath with the research plugin, which runs it as `loopmath research analyze-e0`. The old command
line (`cli.py`) still registers the old top-level name from here, so this module keeps its arguments, and running it
says where the walkdown went. It goes with the old command line.
"""

from __future__ import annotations

import sys

E0_HINT = "analyze-e0 draws figures and needs the e0 extra: pip install 'loopmath[e0]'"
HELP = "walkdown of a session corpus: tokens per accepted run for each workflow configuration (needs the e0 extra)"


def register(sub, *, listed: bool = True) -> None:
    """Attach the corpus walkdown verb to `sub`; `listed=False` leaves it out of that help list."""
    p = sub.add_parser("analyze-e0", **({"help": HELP} if listed else {}), description=HELP)
    p.add_argument("--corpus", default=None,
                   help="corpus directory, read only (default: LOOPMATH_E0_CORPUS, then research.e0_corpus in config)")
    p.add_argument("--out", required=True, help="output directory for report.md and figures")
    p.add_argument("--min-n", type=int, default=20, help="minimum sessions per eligible workflow configuration")
    p.add_argument("--boot", type=int, default=2000, help="bootstrap draws (design: 2000)")
    p.add_argument("--seed", type=int, default=20260830, help="bootstrap seed (recorded)")
    p.set_defaults(func=_analyze)


MOVED = ("analyze-e0 left loopmath with the rest of the E0 walkdown: the research plugin (loopmath-research) "
         "runs it as `loopmath research analyze-e0`")


def _analyze(args) -> int:
    print(f"error: {MOVED}", file=sys.stderr)
    return 1
