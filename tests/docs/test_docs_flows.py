"""The examples of `docs/adapters.md`, run in order as a user runs them, give what the page says they give.

They run on the adapters plugin's own test fixtures, with that plugin attached and a log in a folder:

- each run importer's example is whole: it writes a rows file of its own, defines the experiment before it records,
  and every run it imports is in the log, under the candidates the page names;
- for harness2, a definition made as the page says (each printed experiment, its rows' tasks, the judges its scored
  rows name) counts every run of a root with two benches, and every grade imported is read;
- the rows another tool wrote are recorded with no importer, once their experiment is defined;
- the OpenEvolve and ShinkaEvolve rows are an export only: the page says the log refuses them, and it does.
"""

from __future__ import annotations

import importlib.util
import json
import re
import shlex
import shutil
import sys

from doc_texts import DOCS, ROOT, SH_BLOCK, block_after, run_page

PAGE = (DOCS / "adapters.md").read_text(encoding="utf-8")
FIXTURES = ROOT / "plugins" / "adapters" / "tests"


def fixture(folder: str, name: str):
    """A fixture module of the adapters plugin's tests, loaded by path."""
    spec = importlib.util.spec_from_file_location(f"docs_{name}", FIXTURES / folder / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


def loopmath_lines(block: str) -> list[str]:
    return [line for line in block.splitlines() if line.startswith("loopmath ")]


def described(home) -> dict:
    (_, code, printed), = run_page(["loopmath describe --json"], home)
    assert code == 0, printed
    return json.loads(printed)


def ok(ran) -> None:
    for line, code, printed in ran:
        assert code == 0, f"{line}: exit {code}\n{printed[-600:]}"


def test_a_block_that_records_rows_writes_each_rows_file_once_and_defines_the_experiment_first():
    """The rule each example meets, read off the commands of every sh block of the run importer pages."""
    blocks = 0
    for page in ("adapters.md", "plugin-eval.md"):
        for block in SH_BLOCK.findall((DOCS / page).read_text(encoding="utf-8")):
            words = [shlex.split(line, comments=True) for line in loopmath_lines(block)]
            rows = [w[w.index("--rows") + 1] for w in words if "--rows" in w]
            assert len(rows) == len(set(rows)), (page, block)
            for i, w in enumerate(words):
                if w[1:3] == ["record", "add"]:
                    blocks += 1
                    assert any(v[1:3] == ["experiment", "define"] for v in words[:i]), (page, block)
    assert blocks >= 4


H2 = "**harness2.** The rows name"


def h2_definition(rows: list[dict], experiment: str, shown: dict) -> dict:
    """The definition the page says to write for one experiment the summary prints: its id, the tasks of its rows,
    the three arms, and the judges its scored rows name in `outcome.judge`; the goal and scoring as shown."""
    mine = [row for row in rows if row["experiment"] == experiment]
    judges = sorted({row["outcome"]["judge"] for row in mine if row.get("outcome")})
    return {**shown, "id": experiment, "tasks": {"ids": sorted({row["task_id"] for row in mine})},
            "judges": [{"id": judge, "score": "judge"} for judge in judges]}


def h2_rows(folder) -> list[dict]:
    return [json.loads(line) for line in (folder / "harness2.jsonl").read_text(encoding="utf-8").splitlines()]


def test_the_harness2_example_records_every_run_it_imports(tmp_path, monkeypatch):
    said = " ".join(PAGE[PAGE.index(H2):PAGE.index("**A plugin eval result.**")].split())
    assert "Define every one before the single `record add`" in said and "name in `outcome.judge`" in said
    fixture("harness_runs", "h2fixture").build(tmp_path / "h2runs")
    (tmp_path / "harness2-experiment.json").write_text(block_after(PAGE, H2, "json"), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    shown = [line.replace("~/harness2/runs", "h2runs") for line in loopmath_lines(block_after(PAGE, H2))]
    assert [line.split()[1:3] for line in shown] == [["adapters", "adapt"], ["experiment", "define"],
                                                     ["record", "add"], ["describe"]]
    ok(run_page(shown, tmp_path / "home", "adapters"))
    rows = h2_rows(tmp_path)
    definition = json.loads(block_after(PAGE, H2, "json"))
    assert definition == h2_definition(rows, definition["id"], definition)  # the page's own recipe gives the block
    got = described(tmp_path / "home")
    assert got["rests_on"]["own_runs"] == len(rows) == 28
    arms = {c["name"].split("/", 1)[1]: c["own_runs"] for c in got["candidates"]}
    assert set(arms) == {"base", "candidate", "adopted"} and arms["base"] > 0 and arms["adopted"] > 0


def test_a_harness2_root_with_two_benches_counts_every_run_and_reads_every_grade(tmp_path, monkeypatch):
    """One JobBench and one WorkBuddy bench in one root: two experiments, and a WorkBuddy judge that is not the
    `judge` of its `config.json`."""
    F = fixture("harness_runs", "h2fixture")
    F.build(tmp_path / "h2runs", tasks=("finance/task1",))
    F.build(tmp_path / "h2runs", bench="wb-code", substrate="cx", tasks=("travel-policy-memo",))
    monkeypatch.chdir(tmp_path)
    adapt, define, record, describe = [line.replace("~/harness2/runs", "h2runs")
                                       for line in loopmath_lines(block_after(PAGE, H2))]
    assert define.endswith("# once for each experiment the summary prints"), define   # the recipe, as the page says it
    assert "the judges its scored rows name in `outcome.judge`" in " ".join(PAGE.split())
    (_, code, printed), = run_page([adapt], tmp_path / "home", "adapters")
    assert code == 0, printed
    printed_ids = re.findall(r"^  experiment (\S+): ", printed, re.M)
    rows = h2_rows(tmp_path)
    assert len(printed_ids) == 2 and set(printed_ids) == {row["experiment"] for row in rows}
    shown = json.loads(block_after(PAGE, H2, "json"))
    defines = []
    for n, experiment in enumerate(printed_ids):
        (tmp_path / f"h2-{n}.json").write_text(json.dumps(h2_definition(rows, experiment, shown)), encoding="utf-8")
        defines.append(define.split(" #")[0].strip().replace("harness2-experiment.json", f"h2-{n}.json"))
    ok(run_page([*defines, record, describe], tmp_path / "home", "adapters"))
    got = described(tmp_path / "home")
    assert got["rests_on"]["own_runs"] == len(rows) == 28
    assert {c["name"].split("/", 1)[0] for c in got["candidates"]} == set(printed_ids)
    for experiment in printed_ids:
        (_, code, printed), = run_page([f"loopmath score show --experiment {experiment} --json"], tmp_path / "home")
        scored = sum(1 for row in rows if row["experiment"] == experiment and (row.get("outcome") or {}).get("score")
                     is not None)
        read = [run["quality"] for run in json.loads(printed)["runs"] if run["quality"] is not None]
        assert code == 0 and scored > 0 and len(read) == scored, (experiment, scored, read)


def test_rows_another_tool_wrote_are_recorded_once_their_experiment_is_defined(tmp_path, monkeypatch):
    marker = "**Rows another tool wrote.**"
    shutil.copy(ROOT / "spec" / "examples" / "harness-runs" / "plugin-evals.jsonl", tmp_path / "runs.jsonl")
    (tmp_path / "experiment.json").write_text(block_after(PAGE, marker, "json"), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    shown = loopmath_lines(block_after(PAGE, marker))
    assert "loopmath record add runs.jsonl" in shown
    ok(run_page(shown, tmp_path / "home", "adapters"))
    got = described(tmp_path / "home")
    assert got["rests_on"]["own_runs"] == 6
    assert {c["name"]: c["own_runs"] for c in got["candidates"]} == {"lint-plugin-eval-1/without": 3,
                                                                      "lint-plugin-eval-1/with-lint-plugin": 3}


def test_the_evolution_rows_are_an_export_the_log_refuses_as_the_page_says(tmp_path, monkeypatch):
    marker = "## OpenEvolve and ShinkaEvolve"
    oe = fixture("evolve", "oefixture").build(tmp_path / "oe")
    shinka = fixture("evolve", "shinkafixture").build(tmp_path / "shinka")
    monkeypatch.chdir(tmp_path)
    shown = [line.replace("path/to/openevolve_output", str(oe.output_dir)).replace("path/to/results_TIME",
                                                                                     str(shinka.results_dir))
             for line in loopmath_lines(block_after(PAGE, marker))]
    assert len(shown) == 2 and not any(" record add " in f" {line} " for line in shown)
    ok(run_page(shown, tmp_path / "home", "adapters"))
    section = PAGE[PAGE.index(marker):]
    said = " ".join(section[:section.index("**What one step is.**")].split())
    assert "export only" in said and "`loopmath record add` refuses every one of them (exit 1)" in said
    for line in shown:
        rows = shlex.split(line, comments=True)[-1]
        (_, code, printed), = run_page([f"loopmath record add {rows}"], tmp_path / "home")
        count = len((tmp_path / rows).read_text(encoding="utf-8").splitlines())
        assert code == 1 and f"written 0, unchanged 0, refused {count}" in printed, printed[:300]
