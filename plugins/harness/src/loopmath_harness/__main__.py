"""`python -m loopmath_harness VERB`: the verbs of `loopmath harness` without loopmath's command line, and the two
internal ones that a tune starts in a process of its own."""

import sys

from .verbs import main

sys.exit(main())
