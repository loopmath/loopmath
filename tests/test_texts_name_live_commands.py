"""No message names a top-level command that loopmath 0.5 removed.

Every string in the library and its plugins that is not a docstring is a text someone may read: an error, a hint, a
help line, an install note, a printed next step. Each names the 0.5 command (`score fit`, `record add`), the plugin
command (`adapters onboard`, `ocp-old migrate`) or the library call that does the job now. Docstrings may keep the 0.4
names as history, and so may a displayed sentence that says it is about loopmath 0.4.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# 0.4 command words with no top-level command of that name in 0.5 (the upgrade guide maps each). `gate` and `graph`
# count only with something after them (`loopmath gate rows.jsonl`, `loopmath graph --workspace W`), so a label such
# as `loopmath gate: refused` or the page title `loopmath graph: ...` stays.
REMOVED = re.compile(r"\bloopmath (?:(?:fit|eval|onboard|analyze|adapt|prices|update|doctor|check-change|run import|"
                     r"skill (?:install|show|remove)|config (?:set|get)|ocp (?:validate|migrate))(?![\w-]|\.\w)"
                     r"|(?:gate|graph)(?= +[\w-]))")
HISTORY = re.compile(r"\bloopmath 0\.4\b(?!\.\d)")  # a sentence that says it is about 0.4

# (file, the old text, why it stays)
KEPT = {
    ("src/loopmath/store/commands.py", "loopmath fit"):
        "the 0.4 import's next step; no 0.5 command calls this handler",
    ("src/loopmath/store/commands.py", "loopmath run import"):
        "the 0.4 import's own retry line; no 0.5 command calls this handler",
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


def _sentence(text: str, start: int, end: int) -> str:
    """The sentence of `text` around a match: from the last full stop or line break before it to the next."""
    begin = max(text.rfind(". ", 0, start), text.rfind("\n", 0, start)) + 1
    stops = [i for i in (text.find(". ", end), text.find("\n", end)) if i >= 0]
    return text[begin:min(stops, default=len(text))]


def _scan(rel: str, source: str) -> dict[tuple[str, str], list[str]]:
    """By (file, old text), where a string of `source` that is not a docstring names a removed command."""
    tree = ast.parse(source)
    skip = _docstrings(tree)
    found: dict[tuple[str, str], list[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skip:
            for m in REMOVED.finditer(node.value):
                if not HISTORY.search(_sentence(node.value, m.start(), m.end())):
                    found.setdefault((rel, m.group(0)), []).append(f"{rel}:{node.lineno}")
    return found


def _found() -> dict[tuple[str, str], list[str]]:
    found: dict[tuple[str, str], list[str]] = {}
    for path in _sources():
        found.update(_scan(path.relative_to(ROOT).as_posix(), path.read_text(encoding="utf-8")))
    return found


def _left(found: dict) -> dict:
    return {key: where for key, where in found.items() if key not in KEPT}


def test_no_message_names_a_removed_command():
    found = _found()
    assert found, "the scan read nothing"
    left = _left(found)
    assert not left, "\n".join(f"{w[0]}: {key[1]}" for key, w in sorted(left.items()))


def test_every_kept_text_is_still_there():
    found = _found()
    assert not [key for key in KEPT if key not in found]


def test_a_removed_command_put_in_a_real_source_is_caught():
    """Each line goes into the text of a real module, in memory, and the guard reads it as it reads the tree."""
    rel = "src/loopmath/update.py"
    source = (ROOT / rel).read_text(encoding="utf-8")
    assert not _left(_scan(rel, source))
    for line, word in (('print("run `loopmath fit` for a new fit")', "loopmath fit"),
                       ('print("loopmath run import rows.jsonl --finish")', "loopmath run import"),
                       ('print("then: loopmath gate rows.jsonl")', "loopmath gate"),
                       ('print(f"rebuild it: loopmath graph --workspace {1}")', "loopmath graph"),
                       ("raise SystemExit('see loopmath ocp migrate')", "loopmath ocp migrate")):
        assert list(_left(_scan(rel, f"{source}\n{line}\n"))) == [(rel, word)], line


def test_a_sentence_about_0_4_and_a_label_pass():
    rel = "src/loopmath/update.py"
    source = (ROOT / rel).read_text(encoding="utf-8")
    for line in ('print("in loopmath 0.4, `loopmath fit` made the fit; the log makes it now")',
                 'print("`loopmath run import` of loopmath 0.4 is `loopmath record add`. The rows stay.")',
                 'print("loopmath gate: refused after 12 pairs")',
                 'print("<title>loopmath graph: demo</title>")'):
        assert not _left(_scan(rel, f"{source}\n{line}\n")), line
    later = 'print("in loopmath 0.4 this was so. Now run `loopmath fit` again")'  # 0.4 in another sentence
    assert list(_left(_scan(rel, f"{source}\n{later}\n"))) == [(rel, "loopmath fit")]


def test_the_pattern_spares_the_new_names():
    for ok in ("loopmath score fit", "loopmath self skill install", "loopmath adapters onboard",
               "loopmath research analyze-e0", "loopmath ocp-old migrate", "the loopmath skill: run", "loopmath fits",
               "loopmath prices.toml", "loopmath adapters graph --workspace W", "loopmath run sessions"):
        assert not REMOVED.search(ok), ok
    for old in ("run `loopmath fit`", "loopmath skill install", "loopmath eval fit", "'loopmath ocp migrate'",
                "loopmath onboard.", "loopmath run import x", "loopmath gate x", "loopmath graph --workspace W"):
        assert REMOVED.search(old), old
