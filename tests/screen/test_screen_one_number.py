"""The one number rule for the screen: it adds commands and a flag, and changes no existing output.

The cross-version proof (this tree against the previous release on a fresh store and on a copy of a real store,
every `recommend --json` and `posterior --json` leaf) is a release driver run outside the suite; its commands and
results are in the report. The tests here hold the properties that make that proof true by construction: only the
registry and the `--screen` branch of `run start` and `run record` reach the screen, a run started or recorded
without `--screen` never imports it, and reading a screen writes nothing. One other importer is allowed:
`loopmath.harness.tune` (its `design`, `effects` and `edits` modules), by four named lines inside functions.
Nothing outside `harness/tune/` imports the tune package except the CLI registry's lazy handler strings
(tests/gate/test_gate_one_number.py), so only the `harness` command or a caller's own `import` reaches it.
The flow plan (`flows/plan.py`) is allowed too, by one named line inside the function that lays out its screen
with the fold-over design. So is the generator of a screen's candidates (`generate/fold.py`), by one named line inside
a function. So is the import of 0.4.6 data (`selfcmd/old_experiments.py`), by one named line inside the function that
rebuilds an old screen, so an import that holds no screen never loads it.
"""

from __future__ import annotations

import ast
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

from loopmath import cli

SRC = Path(__file__).resolve().parents[2] / "src" / "loopmath"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_screen_cli import SOLO, cost, home, lm, record, start  # noqa: E402,F401

IMPORTS_SCREEN = re.compile(
    r"^\s*(from\s+loopmath\.screen\b|import\s+loopmath\.screen\b|from\s+\.+screen\b"
    r"|from\s+\.+\s+import\s+.*\bscreen\b)"
    r"|import_module\(\s*[\"']loopmath\.screen\b"
    r"|_lazy\(\s*[\"']loopmath\.screen\b"
)
ALLOWED = {
    "cli_registry.py": re.compile(r'_lazy\("loopmath\.screen\.commands:screen_(start|next|status|apply)"\)'),
    "store/commands.py": re.compile(r"from \.\.screen import record as screens$"),
}

# The tune package builds its designs, its head view and its edit folders on the screen's own code, from inside
# functions. It is reached only through the registry's lazy `harness` handlers or a caller's own import
# (test_nothing_outside_the_tune_package_imports_it in tests/gate/test_gate_one_number.py), and each import is
# inside a function (test_the_tune_imports_of_the_screen_are_inside_functions), so they stay off the run path.
# Exact lines: a new or widened import still fails.
TUNE_IMPORTS = {
    ("harness/tune/design.py", "from ...screen.design import _plackett_burman"),
    ("harness/tune/design.py", "from ...screen.design import fold_over"),
    ("harness/tune/effects.py", "from ...screen import model"),
    ("harness/tune/edits.py", "from ...screen import edits as screen_edits"),
}
# The flow plan lays out its screen with the fold-over design, from inside that one function, so importing the
# plan does not load the screen. Exact line, as above.
FLOW_IMPORTS = {
    ("flows/plan.py", "from ..screen import design as screen_design"),
}
# `generate screen` makes its candidates from the fold-over design, from inside one function. Exact line, as above.
GENERATE_IMPORTS = {
    ("generate/fold.py", "from ..screen import design"),
}
# `self import` rebuilds an old screen with the screen's design, once, from inside `screen`, the one function that
# does it, so loading the import of 0.4.6 data, or importing a run or an experiment that is no screen, does not load
# the screen (test_the_import_of_old_data_imports_the_screen_once_in_screen,
# test_loading_the_import_of_old_data_does_not_load_the_screen). Exact line, as above.
SELFCMD_IMPORTS = {
    ("selfcmd/old_experiments.py", "from ..screen import design"),
}
SELFCMD_HOMES = {"selfcmd/old_experiments.py": "screen"}  # the one function each file may import the screen in
NAMED = TUNE_IMPORTS | FLOW_IMPORTS | GENERATE_IMPORTS | SELFCMD_IMPORTS


def test_only_the_registry_and_the_screen_flag_reach_the_screen():
    offenders = []
    for p in SRC.rglob("*.py"):
        rel = p.relative_to(SRC).as_posix()
        if rel.startswith("screen/"):
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not IMPORTS_SCREEN.search(line):
                continue
            if rel in ALLOWED and ALLOWED[rel].search(line.strip()):
                continue
            if (rel, line.strip()) in NAMED:
                continue
            offenders.append(f"{rel}: {line.strip()}")
    assert offenders == []


def test_the_named_tune_imports_of_the_screen_are_still_there():
    # Keeps the allowance honest: an entry goes when its line goes.
    for rel, line in NAMED:
        assert line in [x.strip() for x in (SRC / rel).read_text(encoding="utf-8").splitlines()], (rel, line)


def _imports_the_screen(node: ast.AST) -> bool:
    if isinstance(node, ast.Import):
        return any(a.name == "loopmath.screen" or a.name.startswith("loopmath.screen.") for a in node.names)
    if not isinstance(node, ast.ImportFrom):
        return False
    mod = node.module or ""
    if node.level == 0:
        return mod == "loopmath.screen" or mod.startswith("loopmath.screen.")
    return mod == "screen" or mod.startswith("screen.") or (not mod and any(a.name == "screen" for a in node.names))


def test_the_tune_imports_of_the_screen_are_inside_functions():
    for rel in {rel for rel, _ in NAMED}:
        tree = ast.parse((SRC / rel).read_text(encoding="utf-8"))
        inside = {id(n) for fn in ast.walk(tree) if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
                  for n in ast.walk(fn)}
        found = [n for n in ast.walk(tree) if _imports_the_screen(n)]
        assert found, rel
        assert all(id(n) in inside for n in found), (rel, [n.lineno for n in found if id(n) not in inside])


def _in_functions(tree: ast.AST, picks) -> list[tuple[str | None, ast.AST]]:
    """Each node of the tree that `picks` holds, with the name of the innermost function around it (None for none)."""
    found = []

    def visit(node: ast.AST, owner: str | None) -> None:
        for child in ast.iter_child_nodes(node):
            if picks(child):
                found.append((owner, child))
            visit(child, child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else owner)

    visit(tree, None)
    return found


def _selfcmd_import_problems(source: str, home: str) -> list[str]:
    """What is wrong with the imports of the screen in a file of `self import`: there must be one, in `home`, of the
    design only. Read from the syntax tree, so an import split over lines or put after a semicolon is seen as well."""
    found = _in_functions(ast.parse(source), _imports_the_screen)
    problems = [] if len(found) == 1 else [f"{len(found)} imports of the screen, where one is allowed"]
    for owner, node in found:
        if owner != home:
            problems.append(f"line {node.lineno}: in {owner or 'no function'}, not in {home}")
        if not (isinstance(node, ast.ImportFrom) and (node.level, node.module) == (2, "screen")
                and tuple((a.name, a.asname) for a in node.names) == (("design", None),)):
            problems.append(f"line {node.lineno}: not `from ..screen import design`")
    return problems


def _at_start(source: str, function: str, line: str) -> str:
    """The source with `line` put first in the body of its top level function `function`."""
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == function)
    lines = source.splitlines(keepends=True)
    first = node.body[0].lineno - 1
    pad = lines[first][:len(lines[first]) - len(lines[first].lstrip())]
    return "".join(lines[:first] + [f"{pad}{line}\n"] + lines[first:])


def test_the_import_of_old_data_imports_the_screen_once_in_screen():
    assert set(SELFCMD_HOMES) == {rel for rel, _ in SELFCMD_IMPORTS}
    for rel, home in SELFCMD_HOMES.items():
        assert _selfcmd_import_problems((SRC / rel).read_text(encoding="utf-8"), home) == [], rel


def test_the_selfcmd_check_holds_the_one_import_to_its_function():
    # Review 1: a copy at the start of `run_line` loads the screen for every run imported, also with no screen.
    line = "from ..screen import design"
    source = (SRC / "selfcmd" / "old_experiments.py").read_text(encoding="utf-8")
    alone = "".join(x for x in source.splitlines(keepends=True) if x.strip() != line)
    last = "from .old_home import OldRun\n"  # the module's last import
    assert source.count(last) == 1
    wrong = {
        "a copy at the start of run_line": _at_start(source, "run_line", line),
        "a copy at the start of check": _at_start(source, "check", line),
        "a second copy in screen": _at_start(source, "screen", line),
        "a copy at module level": source.replace(last, f"{last}{line}\n"),
        "moved to run_line": _at_start(alone, "run_line", line),
        "another screen module beside it in screen": _at_start(source, "screen", "from ..screen import model"),
    }
    assert _selfcmd_import_problems(source, "screen") == []
    for what, text in wrong.items():
        assert _selfcmd_import_problems(text, "screen"), what


def test_loading_the_import_of_old_data_does_not_load_the_screen():
    # In a process of its own, so that no module of this one is loaded twice.
    probe = ("import sys; import loopmath.selfcmd.importer, loopmath.selfcmd.old_experiments; "
             "print(sorted(m for m in sys.modules if m == 'loopmath.screen' or m.startswith('loopmath.screen.')))")
    env = {**os.environ, "PYTHONPATH": str(SRC.parent), "PYTHONDONTWRITEBYTECODE": "1", "LOOPMATH_NO_UPDATE_CHECK": "1"}
    done = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"


def _drop_screen_modules(monkeypatch):
    for name in [m for m in sys.modules if m == "loopmath.screen" or m.startswith("loopmath.screen.")]:
        monkeypatch.delitem(sys.modules, name)


def test_a_run_started_without_screen_never_imports_it(home, tmp_path, capsys, monkeypatch):
    _drop_screen_modules(monkeypatch)
    code, out, err = lm(capsys, "run", "start", "--type", "bug_fix", "--repo", "acme/app", "--title", "fix 1",
                        *SOLO, "--json")
    assert code == 0, err
    assert "loopmath.screen" not in sys.modules


def test_a_run_recorded_without_screen_never_imports_it(home, tmp_path, capsys, monkeypatch):
    _drop_screen_modules(monkeypatch)
    code, out, err = lm(capsys, "run", "record", "--type", "bug_fix", "--repo", "acme/app", "--title", "fix 1",
                        *SOLO, "--cwd", f"implement={home.parent / 'wt'}", "--since", "1h", "--verified",
                        "tests=pass", "--no-commits", "--no-fit", "--json")
    assert code == 0, err
    assert "loopmath.screen" not in sys.modules


def _tree_hash(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(root)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def test_reading_a_screen_writes_nothing(home, tmp_path, capsys):
    scr = start(capsys, tmp_path, 3, 8)["screen"]
    record(capsys, home, scr, "A")
    record(capsys, home, scr, "B")
    code, out, err = lm(capsys, "screen", "next", scr, "--json")  # builds the next pair's trees once
    assert code == 0, err
    before = _tree_hash(home)
    for argv in (("screen", "status", scr, "--json"), ("screen", "status", scr), ("screen", "next", scr, "--json"),
                 ("screen", "status", scr, "--on", "e01-line", "--json")):
        code, out, err = lm(capsys, *argv)
        assert code == 0, (argv, err)
    assert _tree_hash(home) == before
