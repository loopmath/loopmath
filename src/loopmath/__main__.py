"""`python -m loopmath` runs the command line, as the `loopmath` command does (`loopmath.cmd`)."""

import sys

from .cmd import main

sys.exit(main())
