"""The screen ships marked experimental, the way 0.3.1 marks `gate`.

- `loopmath --help` lists `screen` with "experimental:", and each of its verbs' own help starts its description
  with "Experimental:", so a user who lands on `screen status --help` sees it too.
- `run start --screen` and `run record --screen` say experimental.
- The CHANGELOG's 0.3.2 section names `screen` as experimental.
- A check arm with `--screen` and a screen arm with `--check` are refused, naming the arms that fit.
"""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))


def test_the_changelog_names_the_screen_experimental():
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert text.startswith("# Changelog\n") and "\n## 0.3.2 (" in text  # wherever later releases put it
    section = text.split("\n## 0.3.2 (", 1)[1].split("\n## ", 1)[0]
    assert "`screen`" in section and "experimental" in section
    for verb in ("screen start", "screen next", "screen status", "screen apply", "run record --screen"):
        assert verb in section, verb
