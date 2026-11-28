"""Messages name the public command for a saved fit and the other commands available in 0.5.

Every string in the library and its plugins that is not a docstring is a text someone may read: an error, a hint, a
help line, an install note, a printed next step. Each names the 0.5 command (`score fit`, `record add`), the plugin
command (`adapters onboard`, `ocp-old migrate`) or the library call that does the job now. Docstrings may keep the 0.4
names as history, and so may a displayed text whose wording marks the command itself as 0.4 history: "In loopmath
0.4.6, `loopmath fit` wrote ...", "`loopmath run import` of loopmath 0.4 ...". A sentence that only mentions 0.4
("To import a loopmath 0.4 file, run `loopmath run import FILE`") is a current instruction and is caught.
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
                     r"|(?:gate|graph)(?= +[\w-]))"
                     r"|\bloopmath\.belief\.fit\.fit\(home\)|from loopmath\.belief\.fit import fit; fit\(")
# Wording that marks the matched command itself as 0.4 history, a patch version allowed: "In loopmath 0.4[.N], "
# opening the sentence right before it, or right after it and its arguments " of loopmath 0.4[.N]", " in loopmath
# 0.4[.N]" or " (loopmath 0.4[.N])". In backticks the arguments run to the closing backtick; bare, they are only
# flags, PLACEHOLDERS and paths, so any other words between the command and the 0.4 make it a current instruction.
V04 = r"loopmath 0\.4(?:\.\d+)?\b"
HISTORY_BEFORE = re.compile(rf"(?:^|[.!?;:(]\s*|\n\s*)[Ii]n {V04},\s*`?$")
MARK_AFTER = rf"(?:\s+(?:of|in) {V04}|\s*\({V04}\))"
HISTORY_AFTER_TICKED = re.compile(rf"[^`\n]*`{MARK_AFTER}")
HISTORY_AFTER_BARE = re.compile(rf"(?:\s+(?:--?[\w-]+|[A-Z][A-Z_]*|[\w~$-]*(?:[./][\w~$-]+)+))*{MARK_AFTER}")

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


def _history(text: str, m: re.Match) -> bool:
    """Whether the wording around the match marks that command as 0.4 history."""
    after = HISTORY_AFTER_TICKED if text[m.start() - 1:m.start()] == "`" else HISTORY_AFTER_BARE
    return bool(HISTORY_BEFORE.search(text, 0, m.start()) or after.match(text, m.end()))


def _scan(rel: str, source: str) -> dict[tuple[str, str], list[str]]:
    """By (file, old text), where a string of `source` that is not a docstring names a removed command."""
    tree = ast.parse(source)
    skip = _docstrings(tree)
    found: dict[tuple[str, str], list[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skip:
            for m in REMOVED.finditer(node.value):
                if not _history(node.value, m):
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


def test_history_of_the_command_and_a_label_pass():
    rel = "src/loopmath/update.py"
    source = (ROOT / rel).read_text(encoding="utf-8")
    for line in ('print("In loopmath 0.4.6, `loopmath fit` wrote the saved fit.")',
                 'print("in loopmath 0.4, `loopmath fit` made the fit; the log makes it now")',
                 'print("`loopmath run import` of loopmath 0.4 is `loopmath record add`. The rows stay.")',
                 'print("loopmath run import rows.jsonl --finish (loopmath 0.4.2) wrote them open")',
                 'print("loopmath gate: refused after 12 pairs")',
                 'print("<title>loopmath graph: demo</title>")'):
        assert not _left(_scan(rel, f"{source}\n{line}\n")), line


def test_a_current_instruction_that_only_mentions_0_4_is_caught():
    rel = "src/loopmath/update.py"
    source = (ROOT / rel).read_text(encoding="utf-8")
    for line, word in (('print("To import a loopmath 0.4 file, run `loopmath run import rows.jsonl`.")',
                        "loopmath run import"),
                       ('print("in loopmath 0.4 this was so. Now run `loopmath fit` again")', "loopmath fit"),
                       ('print("run loopmath fit now. The fit in loopmath 0.4 was slower")', "loopmath fit"),
                       ('print("Since loopmath 0.4, `loopmath fit` makes the fit")', "loopmath fit"),
                       ('print("files made in loopmath 0.4, `loopmath run import` reads them")', "loopmath run import"),
                       ('print("run loopmath fit now, and the docs in loopmath 0.4 say so")', "loopmath fit"),
                       ('print("`loopmath fit` again, as you did in loopmath 0.4")', "loopmath fit"),
                       ('print("run `loopmath fit` in loopmath 0.45")', "loopmath fit")):
        assert list(_left(_scan(rel, f"{source}\n{line}\n"))) == [(rel, word)], line


def test_the_pattern_spares_the_new_names():
    for ok in ("loopmath self fit", "loopmath score fit", "loopmath self skill install", "loopmath adapters onboard",
               "loopmath research analyze-e0", "loopmath ocp-old migrate", "the loopmath skill: run", "loopmath fits",
               "loopmath prices.toml", "loopmath adapters graph --workspace W", "loopmath run sessions"):
        assert not REMOVED.search(ok), ok
    for old in ("call `loopmath.belief.fit.fit(home)` in Python", "from loopmath.belief.fit import fit; fit(",
                "run `loopmath fit`", "loopmath skill install", "loopmath eval fit", "'loopmath ocp migrate'",
                "loopmath onboard.", "loopmath run import x", "loopmath gate x", "loopmath graph --workspace W"):
        assert REMOVED.search(old), old
