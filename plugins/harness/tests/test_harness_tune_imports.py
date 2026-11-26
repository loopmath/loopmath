"""The tune's imports of loopmath's screen and gate: named lines, each inside a function, so that importing the tune
loads neither. These were held by loopmath's own import guards (tests/gate/test_gate_one_number.py and
tests/screen/test_screen_one_number.py) until the tune left the core. Exact lines: a new or widened import fails."""

import ast
import re
from pathlib import Path

import loopmath_harness

PACKAGE = Path(loopmath_harness.__file__).resolve().parent

GATE = {("tune/engine.py", "from loopmath.gate import GatePolicy, decide")}
SCREEN = {
    ("tune/design.py", "from loopmath.screen.design import _plackett_burman"),
    ("tune/design.py", "from loopmath.screen.design import fold_over"),
    ("tune/effects.py", "from loopmath.screen import model"),
    ("tune/edits.py", "from loopmath.screen import edits as screen_edits"),
}


def pattern(name):
    return re.compile(rf"^\s*(from\s+loopmath\.{name}\b|import\s+loopmath\.{name}\b|from\s+loopmath\s+import\s+.*\b"
                      rf"{name}\b)|import_module\(\s*[\"']loopmath\.{name}\b")


def imports(node, name):
    if isinstance(node, ast.Import):
        return any(a.name == f"loopmath.{name}" or a.name.startswith(f"loopmath.{name}.") for a in node.names)
    if isinstance(node, ast.ImportFrom) and node.level == 0:
        mod = node.module or ""
        return (mod == f"loopmath.{name}" or mod.startswith(f"loopmath.{name}.")
                or (mod == "loopmath" and any(a.name == name for a in node.names)))
    return False


def test_only_the_named_lines_import_the_screen_or_the_gate():
    for name, named in (("gate", GATE), ("screen", SCREEN)):
        seen = set()
        for path in PACKAGE.rglob("*.py"):
            rel = path.relative_to(PACKAGE).as_posix()
            for line in path.read_text(encoding="utf-8").splitlines():
                if pattern(name).search(line):
                    seen.add((rel, line.strip()))
        assert seen == named, name


def test_each_of_them_is_inside_a_function():
    for name, named in (("gate", GATE), ("screen", SCREEN)):
        for rel in {rel for rel, _ in named}:
            tree = ast.parse((PACKAGE / rel).read_text(encoding="utf-8"))
            inside = {id(n) for fn in ast.walk(tree) if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
                      for n in ast.walk(fn)}
            found = [n for n in ast.walk(tree) if imports(n, name)]
            assert found, rel
            assert all(id(n) in inside for n in found), (rel, [n.lineno for n in found if id(n) not in inside])
