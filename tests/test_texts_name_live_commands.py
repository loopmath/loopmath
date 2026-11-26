"""No message names a top-level command that loopmath 0.5 removed.

Every string in the library and its plugins that is not a docstring is a text someone may read: an error, a hint, a
help line, an install note, a printed next step. Each names the 0.5 command (`self refit`, `score fit`, `record add`)
or the plugin command (`adapters onboard`, `ocp-old migrate`) that does the job now. Docstrings may keep the 0.4 names
as history.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# 0.4 command words with no top-level command of that name in 0.5 (the upgrade guide maps each)
REMOVED = re.compile(r"\bloopmath (fit|eval|onboard|analyze|adapt|prices|update|doctor|check-change|"
                     r"skill (?:install|show|remove)|config (?:set|get)|ocp (?:validate|migrate)|graph --)"
                     r"(?![\w-]|\.\w)")

# (file, the old text, why it stays)
KEPT = {
    ("src/loopmath/store/commands.py", "loopmath fit"):
        "the 0.4 import's next step; no 0.5 command calls this handler",
    ("src/loopmath/store/commands.py", "loopmath adapt"):
        "the 0.4 import's refusal; no 0.5 command calls this handler",
    ("src/loopmath/store/commands.py", "loopmath config set"):
        "the 0.4 `config get` listing; `self config` prints its own",
    ("src/loopmath/store/commands.py", "loopmath config get"):
        "the 0.4 `config set` refusal; `self config` prints its own",
    ("src/loopmath/store/commands.py", "loopmath ocp validate"):
        "the 0.4 import's summary; no 0.5 command calls this handler",
    ("plugins/research/src/loopmath_research/e0/figures.py", "loopmath analyze"):
        "the title of the E0 report, kept word for word",
}


def _docstrings(tree: ast.AST) -> set[int]:
    ids = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                ids.add(id(first.value))
    return ids


def _sources() -> list[Path]:
    files = [p for p in (ROOT / "src" / "loopmath").rglob("*.py") if "guides" not in p.parts]
    for src in sorted((ROOT / "plugins").glob("*/src")):
        files += src.rglob("*.py")
    return sorted(files)


def _found() -> dict[tuple[str, str], list[str]]:
    found: dict[tuple[str, str], list[str]] = {}
    for path in _sources():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        skip = _docstrings(tree)
        rel = path.relative_to(ROOT).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skip:
                for m in REMOVED.finditer(node.value):
                    found.setdefault((rel, m.group(0)), []).append(f"{rel}:{node.lineno}")
    return found


def test_no_message_names_a_removed_command():
    found = _found()
    assert found, "the scan read nothing"
    left = {key: where for key, where in found.items() if key not in KEPT}
    assert not left, "\n".join(f"{w[0]}: {key[1]}" for key, w in sorted(left.items()))


def test_every_kept_text_is_still_there():
    found = _found()
    assert not [key for key in KEPT if key not in found]


def test_the_pattern_spares_the_new_names():
    for ok in ("loopmath self refit", "loopmath score fit", "loopmath self skill install", "loopmath adapters onboard",
               "loopmath research analyze-e0", "loopmath ocp-old migrate", "the loopmath skill: run", "loopmath fits",
               "loopmath prices.toml"):
        assert not REMOVED.search(ok), ok
    for old in ("run `loopmath fit`", "loopmath skill install", "loopmath eval fit", "'loopmath ocp migrate'",
                "loopmath onboard."):
        assert REMOVED.search(old), old
