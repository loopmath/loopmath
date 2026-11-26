"""0.3.1 help and README labels.

- `gate`, the harness-part estimates (`recommend --harness-variants` and `--harness`, `posterior --level
  harness`), `adapt harness2` and the ADE adapters say "experimental" in their help and in the README.
- `check-change` is not marked experimental, in its help or in the README.
- `scan`, `prior build` and `research` are off `loopmath --help`, `loopmath prior --help` and the README; `scan` stays
  callable by name, and the other two left with the research plugin (plugins/research/tests/test_research_cli.py).
"""

from __future__ import annotations

from pathlib import Path


README = Path(__file__).resolve().parent.parent / "README.md"


def _section(text: str, heading: str) -> str:
    return text.split(heading, 1)[1].split("\n## ", 1)[0]
