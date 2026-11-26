"""The one number rule for the gate: it adds a command and changes no existing output.

The cross-version proof (this tree against the previous release on a fresh store and on a
copy of a real store, every `recommend --json` and `posterior --json` leaf) is a release
driver run outside the suite; its commands and results are in the report. The tests here
hold the two properties that make that proof true by construction: nothing on the model path
imports `loopmath.gate`, and `gate` never writes to a store. Three modules of the core outside the gate import it,
each by named lines inside functions. `loopmath.integrations.dspy` has two such lines and
`loopmath.integrations.runner` one, and nothing in the package imports an integration, except the CLI
registry's lazy handler string for `rows next`, so only that command or a caller's own `import` reaches one.
The tune of plugin `harness` has one, for its `gate` delivery rule, and the plugin's own tests hold it; nothing in
the core imports the tune. `loopmath.describe.second_look` has one, of the winner
model's math only (`Data` and `fit`), for its cross check of a leader (plan 03, section 3.5, item 5). It
imports no decision of the gate and gives no verdict (D4).
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

import pytest

from tests.store.store_helpers import cli, finished_doc

SRC = Path(__file__).resolve().parents[2] / "src" / "loopmath"
VOLATILE = {"age_s", "elapsed_s", "seconds_taken", "fit_time_s", "generated_at", "created_at", "code_version"}


IMPORTS_GATE = re.compile(
    r"^\s*(from\s+loopmath\.gate\b|import\s+loopmath\.gate\b|from\s+\.+gate\b|from\s+\.+\s+import\s+.*\bgate\b)"
    r"|import_module\(\s*[\"']loopmath\.gate\b"
    r"|_lazy\(\s*[\"']loopmath\.gate\b"
)


IMPORTS_AN_INTEGRATION = re.compile(
    r"^\s*(from\s+loopmath\.integrations\b|import\s+loopmath\.integrations\b|from\s+\.+integrations\b"
    r"|from\s+\.+\s+import\s+.*\bintegrations\b)"
    r"|import_module\(\s*[\"']loopmath\.integrations\b"
    r"|_lazy\(\s*[\"']loopmath\.integrations\b"
)

# An integration is imported by its caller only (test_nothing_in_the_package_imports_an_integration), so its
# function-level imports of the gate stay off the model path. Exact lines: a new or widened import still fails.
INTEGRATION_IMPORTS = {
    ("integrations/dspy.py", "from loopmath.gate import GatePolicy"),
    ("integrations/dspy.py", "from loopmath.gate import decide as gate_decide"),
    ("integrations/runner.py", "from ..gate import GatePolicy, decide"),
}

# The tune left the core for plugin `harness` (lane cut-plugins), so nothing here imports the tune
# (test_nothing_outside_the_tune_package_imports_it). Its engine's one import of the gate, inside `gate_decide`, is
# held there: plugins/harness/tests/test_harness_tune_imports.py.
TUNE_IMPORTS: set[tuple[str, str]] = set()

# Describe's second look shows a leader's gain as the winner model shrinks it, as a cross check and never a verdict
# (D4). It imports the model's math and nothing else of the gate: `Data` and `fit` from `gate/winner_model.py`, once,
# inside `_shrunk`, the one function that works out that gain, so no other path of describe loads the gate
# (test_describe_imports_only_the_math_of_the_gate). Exact line, from this file only: a decision of the gate, a
# widened import or the same line in another file still fails (test_the_describe_allowance_admits_that_one_line_only).
DESCRIBE_IMPORTS = {
    ("describe/second_look.py", "from ..gate.winner_model import Data, fit"),
}
DESCRIBE_HOMES = {"describe/second_look.py": "_shrunk"}  # the one function each file may import the gate's math in
GATE_MATH = (("Data", None), ("fit", None))

# The plugins' packages: the tune is in `loopmath_harness` now, and the core imports no plugin (review round 1).
PLUGINS = r"loopmath_(harness|adapters|research|ocp_old)\b"
IMPORTS_TUNE = re.compile(
    r"^\s*(from\s+loopmath\.harness\.tune\b|import\s+loopmath\.harness\.tune\b"
    r"|from\s+loopmath\.harness\s+import\s+.*\btune\b|from\s+\.+(harness\.)?tune\b"
    r"|from\s+\.+(harness)?\s+import\s+.*\btune\b"
    rf"|from\s+{PLUGINS}|import\s+{PLUGINS})"
    r"|import_module\(\s*[\"']loopmath\.harness\.tune\b"
    r"|_lazy\(\s*[\"']loopmath\.harness\.tune\b"
    rf"|import_module\(\s*[\"']{PLUGINS}|_lazy\(\s*[\"']{PLUGINS}"
)


def _gate_import_allowed(rel: str, line: str) -> bool:
    """Whether a line of `rel` that imports the gate is one the allowances name."""
    # The registry names the commands' handlers as lazy strings only.
    if rel == "cli_registry.py" and any(f'_lazy("loopmath.gate.{h}")' in line
                                        for h in ("commands:gate", "winner_cli:gate_winner")):
        return True
    return (rel, line.strip()) in INTEGRATION_IMPORTS | TUNE_IMPORTS | DESCRIBE_IMPORTS


def test_nothing_outside_the_gate_imports_it():
    offenders = []
    for p in SRC.rglob("*.py"):
        rel = p.relative_to(SRC).as_posix()
        if rel.startswith("gate/"):
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if IMPORTS_GATE.search(line) and not _gate_import_allowed(rel, line):
                offenders.append(f"{rel}: {line.strip()}")
    assert offenders == []


def test_the_named_imports_of_the_gate_are_still_there():
    # Keeps the allowance honest: an entry goes when its line goes.
    for rel, line in INTEGRATION_IMPORTS | TUNE_IMPORTS | DESCRIBE_IMPORTS:
        assert line in [x.strip() for x in (SRC / rel).read_text(encoding="utf-8").splitlines()], (rel, line)


def test_the_describe_allowance_admits_that_one_line_only():
    assert _gate_import_allowed("describe/second_look.py", "    from ..gate.winner_model import Data, fit")
    refused = [
        # A decision of the gate, in the allowed file.
        ("describe/second_look.py", "    from ..gate import decide"),
        ("describe/second_look.py", "    from ..gate import GatePolicy, decide"),
        ("describe/second_look.py", "    from ..gate.core import decide, p_adopt"),
        ("describe/second_look.py", "    from ..gate.winner import assess"),
        ("describe/second_look.py", "    from loopmath.gate import decide"),
        # More of the gate than its math, or the math in another form.
        ("describe/second_look.py", "    from ..gate.winner_model import Data, fit, combine"),
        ("describe/second_look.py", "    from ..gate.winner_model import *"),
        ("describe/second_look.py", "    from ..gate.winner_model import Data, fit as gate_fit"),
        ("describe/second_look.py", "    import loopmath.gate.winner_model"),
        ("describe/second_look.py", "    from .. import gate"),
        # The same line from another file.
        ("describe/shown.py", "    from ..gate.winner_model import Data, fit"),
        ("decide/policy.py", "    from ..gate.winner_model import Data, fit"),
        ("integrations/runner.py", "    from ..gate.winner_model import Data, fit"),
    ]
    for rel, line in refused:
        assert IMPORTS_GATE.search(line), line
        assert not _gate_import_allowed(rel, line), (rel, line)


def _imports_the_gate(node: ast.AST) -> bool:
    if not isinstance(node, (ast.Import, ast.ImportFrom)):
        return False
    if isinstance(node, ast.Import):
        return any(a.name == "loopmath.gate" or a.name.startswith("loopmath.gate.") for a in node.names)
    mod = node.module or ""
    if node.level == 0:
        return mod == "loopmath.gate" or mod.startswith("loopmath.gate.")
    return mod == "gate" or mod.startswith("gate.") or (not mod and any(a.name == "gate" for a in node.names))


def test_the_function_imports_of_the_gate_are_inside_a_function():
    for rel in {rel for rel, _ in TUNE_IMPORTS | DESCRIBE_IMPORTS}:
        tree = ast.parse((SRC / rel).read_text(encoding="utf-8"))
        inside = {id(n) for fn in ast.walk(tree) if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
                  for n in ast.walk(fn)}
        found = [n for n in ast.walk(tree) if _imports_the_gate(n)]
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


def _describe_import_problems(source: str, home: str) -> list[str]:
    """What is wrong with the imports of the gate in a describe file: there must be one, in `home`, of the math only.
    Read from the syntax tree, so an import split over lines or put after a semicolon is seen as well."""
    found = _in_functions(ast.parse(source), _imports_the_gate)
    problems = [] if len(found) == 1 else [f"{len(found)} imports of the gate, where one is allowed"]
    for owner, node in found:
        if owner != home:
            problems.append(f"line {node.lineno}: in {owner or 'no function'}, not in {home}")
        if not (isinstance(node, ast.ImportFrom) and (node.level, node.module) == (2, "gate.winner_model")
                and tuple((a.name, a.asname) for a in node.names) == GATE_MATH):
            problems.append(f"line {node.lineno}: not `from ..gate.winner_model import Data, fit`")
    return problems


def _at_start(source: str, function: str, line: str) -> str:
    """The source with `line` put first in the body of its top level function `function`."""
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == function)
    lines = source.splitlines(keepends=True)
    first = node.body[0].lineno - 1
    pad = lines[first][:len(lines[first]) - len(lines[first].lstrip())]
    return "".join(lines[:first] + [f"{pad}{line}\n"] + lines[first:])


def test_describe_imports_only_the_math_of_the_gate():
    assert set(DESCRIBE_HOMES) == {rel for rel, _ in DESCRIBE_IMPORTS}
    for rel, home in DESCRIBE_HOMES.items():
        assert _describe_import_problems((SRC / rel).read_text(encoding="utf-8"), home) == [], rel


def test_the_describe_check_holds_the_one_import_to_its_function():
    # Review 1: a copy at the start of `second_look` loads the gate on every second look, also with no base.
    line = "from ..gate.winner_model import Data, fit"
    source = (SRC / "describe" / "second_look.py").read_text(encoding="utf-8")
    alone = "".join(x for x in source.splitlines(keepends=True) if x.strip() != line)
    last = "from . import shown\n"  # the module's last import
    assert source.count(last) == 1
    wrong = {
        "a copy at the start of second_look": _at_start(source, "second_look", line),
        "a copy at the start of _noise": _at_start(source, "_noise", line),
        "a second copy in _shrunk": _at_start(source, "_shrunk", line),
        "a copy at module level": source.replace(last, f"{last}{line}\n"),
        "moved to second_look": _at_start(alone, "second_look", line),
        "a decision beside it in _shrunk": _at_start(source, "_shrunk", "from ..gate import decide"),
    }
    assert _describe_import_problems(source, "_shrunk") == []
    for what, text in wrong.items():
        assert _describe_import_problems(text, "_shrunk"), what


def _tune_import_offenders(rel: str, text: str) -> list[str]:
    """The lines of core module `rel` that import the tune or a plugin."""
    offenders = []
    for line in text.splitlines():
        if not IMPORTS_TUNE.search(line):
            continue
        # The registry names the harness commands' handlers as lazy strings only.
        if (rel == "cli_registry.py" and '_lazy("loopmath.harness.tune.' in line
                and not re.match(r"\s*(from|import)\s", line)):
            continue
        offenders.append(f"{rel}: {line.strip()}")
    return offenders


def test_nothing_outside_the_tune_package_imports_it():
    offenders = []
    for p in SRC.rglob("*.py"):
        rel = p.relative_to(SRC).as_posix()
        if rel.startswith("harness/tune/"):
            continue
        offenders += _tune_import_offenders(rel, p.read_text(encoding="utf-8"))
    assert offenders == []


@pytest.mark.parametrize("line", [
    "from loopmath_harness.tune import engine",  # the review's probe (round 1)
    "import loopmath_adapters.graph",
    "    from loopmath_research import fit",
    'mod = import_module("loopmath_ocp_old.verbs")',
])
def test_a_core_module_that_imports_a_plugin_fails_the_guard(line):
    """The tune and the other moved code live in plugins now; the core imports none of them."""
    text = (SRC / "app.py").read_text(encoding="utf-8") + "\n" + line + "\n"
    assert _tune_import_offenders("app.py", text) == [f"app.py: {line.strip()}"]


def test_the_tune_pattern_sees_each_import_form():
    for line in ("from loopmath.harness.tune import engine", "import loopmath.harness.tune.engine",
                 "from loopmath.harness import digest, tune", "from .tune import engine",
                 "from ..harness.tune.engine import start", "from . import tune", "from ..harness import tune",
                 'mod = import_module("loopmath.harness.tune.commands")',
                 '    "harness": _lazy("loopmath.harness.tune.commands:run"),',
                 "from loopmath_harness.tune import engine", "import loopmath_harness.tune.engine",
                 "from loopmath_harness import verbs", "import loopmath_adapters", "from loopmath_adapters.graph import x",
                 "    from loopmath_research.e0 import io", "import loopmath_ocp_old.verbs as v",
                 'import_module("loopmath_research.fit")', '_lazy("loopmath_adapters.handlers:graph_verb")'):
        assert IMPORTS_TUNE.search(line), line
    for line in ("from .tuner import x", "from loopmath.harness_runs import rows", "tune=args.tune,",
                 "Onboarding itself left with the adapters plugin (`loopmath_adapters.onboard`)",
                 "from loopmath_harnessed import x", "import loopmath_researcher"):
        assert not IMPORTS_TUNE.search(line), line


def test_nothing_in_the_package_imports_an_integration():
    offenders = []
    for p in SRC.rglob("*.py"):
        rel = p.relative_to(SRC).as_posix()
        if rel.startswith("integrations/"):
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            # The registry names the `rows next` handler as a lazy string only.
            if (rel == "cli_registry.py"
                    and line.strip() == 'q.set_defaults(func=_lazy("loopmath.integrations.runner:rows_next"))'):
                continue
            if IMPORTS_AN_INTEGRATION.search(line):
                offenders.append(f"{rel}: {line.strip()}")
    assert offenders == []


def test_the_gate_command_is_registered_lazily():
    text = (SRC / "cli_registry.py").read_text(encoding="utf-8")
    assert '_lazy("loopmath.gate.commands:gate")' in text


def _tree_hash(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(root)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def _masked(obj):
    if isinstance(obj, dict):
        return {k: _masked(v) for k, v in obj.items() if k not in VOLATILE}
    if isinstance(obj, list):
        return [_masked(v) for v in obj]
    return obj


def _views(capsys, home):
    out = {}
    for argv in (("recommend", "--type", "docs", "--repo", "r", "--json"), ("posterior", "--json")):
        code, payload, _err = cli(capsys, home, *argv)
        out[argv[0]] = (code, _masked(payload))
    return out


def _seed_store(home: Path):
    from loopmath.store import Store

    st = Store(home)
    for i in range(4):
        st.import_run(finished_doc(f"run_n{i}", usd=0.1 + i / 100))


def test_gate_leaves_views_and_store_unchanged(tmp_path, capsys):
    home = tmp_path / "lm"
    _seed_store(home)
    before_views = _views(capsys, home)
    before = _tree_hash(home)
    rows = tmp_path / "runs.jsonl"
    rows.write_text(
        "".join(
            json.dumps(
                {
                    "schema": "loopmath.harness-runs/0.1",
                    "task_id": "t1",
                    "harness": {"digest": d, "source": "hand"},
                    "outcome": {"name": "judge", "score": s},
                    "cost": {"usd": 0.5},
                }
            )
            + "\n"
            for d, s in (("sha256:" + "a" * 64, 50), ("sha256:" + "b" * 64, 55))
        )
    )
    cli(
        capsys, home, "gate", "--runs", str(rows), "--base", "digest:sha256:" + "a" * 64,
        "--cand", "digest:sha256:" + "b" * 64, "--json",
    )
    cli(capsys, home, "gate", "--base", "arm:x", "--cand", "arm:y", "--json")
    assert _tree_hash(home) == before
    assert _views(capsys, home) == before_views


@pytest.mark.skipif(not os.environ.get("LOOPMATH_RQ1_STORE"), reason="set LOOPMATH_RQ1_STORE to a store copy")
def test_gate_leaves_a_real_store_copy_unchanged(tmp_path, capsys):
    src = Path(os.environ["LOOPMATH_RQ1_STORE"])
    home = tmp_path / "rq1"
    shutil.copytree(src, home, symlinks=True)
    before = _tree_hash(home)
    cli(capsys, home, "gate", "--base", "arm:base", "--cand", "arm:candidate", "--json")
    assert _tree_hash(home) == before
