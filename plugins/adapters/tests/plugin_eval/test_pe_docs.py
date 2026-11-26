"""The plugin eval importer's docs: every member path it writes under its own ext namespace has a row in
docs/adapters.md; docs/plugin-eval.md shows the commands the importer prints after its own, and every command of its
sh blocks parses with the plugin attached (the 0.4 history is in a text block and is not run); run in order on a log
in a folder, its blocks give what it says (the score is acceptance unless `--outcome score`, and the cost example
records the runs with their dollars); the README leads to the page through the plugin's README; and the fixture README
cites a source for every field the reader uses."""

from __future__ import annotations

import json
import re
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pefixture as F  # noqa: E402

import adapters_cli as cli  # noqa: E402
from loopmath_adapters.adapters import plugin_eval as PE  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]  # the repository
OURS = "dev.loopmath.adapter.plugin-eval"
PAGE = ROOT / "docs" / "plugin-eval.md"
DOCS_URL = "https://code.claude.com/docs/en/plugin-evals"
SH = re.compile(r"```sh\n(.*?)```", re.S)


def _paths(value, prefix="") -> set[str]:
    out = set()
    if isinstance(value, dict):
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else key
            out.add(path)
            out |= _paths(child, path)
    elif isinstance(value, list):
        for child in value:
            out |= _paths(child, f"{prefix}[]")
    return out


def test_every_member_path_the_reader_writes_is_documented(tmp_path):
    seen: set[str] = set()
    for i, doc in enumerate((F.docs_suite(), F.document(F.docs_suite()["cases"][:1], partial="cost_ceiling"))):
        built = F.write(tmp_path / f"p{i}", doc, manifest={"name": "lint-helper", "version": "0.4.0"})
        for row in PE.read(built.path).rows + PE.read(built.path, outcome="score").rows:
            seen |= _paths(row["ext"][OURS])
            seen |= {f"outcome.{k}" for k in (row["outcome"] or {})}
    documented = (ROOT / "docs" / "adapters.md").read_text(encoding="utf-8")
    assert seen
    for path in sorted(seen):
        assert f"| `{OURS}` | `{path}` |" in documented, path


def _shown(text: str) -> list[str]:
    """The loopmath commands of the page's sh blocks: what the page gives to run. A block of another kind, such as
    the 0.4 history, is not run."""
    return [line.split(" #", 1)[0].strip() for block in SH.findall(text) for line in block.splitlines()
            if line.strip().startswith("loopmath ")]


def _links(page: Path) -> set[Path]:
    text = page.read_text(encoding="utf-8")
    return {(page.parent / link.split("#", 1)[0]).resolve() for link in re.findall(r"\]\(([^)\s]+)\)", text)
            if not link.startswith("#") and not re.match(r"[a-z]+:", link)}


def test_the_page_shows_the_commands_the_importer_prints_and_every_one_parses(tmp_path, monkeypatch, capsys):
    shown = _shown(PAGE.read_text(encoding="utf-8"))
    importer = next(c for c in shown if shlex.split(c)[1:4] == ["adapters", "adapt", "plugin-eval"])
    built = F.write(tmp_path, F.docs_suite(), manifest={"name": "lint-helper", "version": "0.4.0"})
    (tmp_path / "result.json").write_bytes(built.path.read_bytes())   # where `claude plugin eval . --json` puts it
    monkeypatch.chdir(tmp_path)
    capsys.readouterr()
    assert cli.main([*shlex.split(importer)[1:], "--json"]) == 0, importer   # the page's own line, as shown
    printed = [line for line in json.loads(capsys.readouterr().out)["plugin_eval"]["next"]
               if line.startswith("loopmath ")]
    assert [line.split()[1] for line in printed] == ["experiment", "record", "describe"], printed
    assert list(dict.fromkeys(c for c in shown if c in printed)) == printed, (printed, shown)   # in the order printed
    top = cli.parser()
    for command in shown:
        try:
            top.parse_args(shlex.split(command)[1:])
        except SystemExit as stop:
            raise AssertionError(f"{command}: {capsys.readouterr().err.strip()}") from stop


def _run(lines: list[str], home: Path, capsys) -> list[tuple[str, int, str]]:
    """Run `loopmath` lines in order, as a user runs them: each on an application of its own with the plugin attached
    and the log in `home`. (line, exit code, standard output) for each."""
    from loopmath.app import build
    from loopmath.cmd.entry import main
    from loopmath.plugin import load_plugins

    out = []
    for line in lines:
        capsys.readouterr()
        try:
            code = main(shlex.split(line, comments=True)[1:], build({"plugins": lambda: load_plugins(cli.POINTS)},
                                                                    home=home))
        except SystemExit as stop:
            code = stop.code
        printed = capsys.readouterr()
        assert code == 0, f"{line}: exit {code}: {printed.err[-400:]}"
        out.append((line, code, printed.out))
    return out


def _result(folder: Path) -> Path:
    built = F.write(folder / "plugin", F.docs_suite(), manifest={"name": "lint-helper", "version": "0.4.0"})
    (folder / "result.json").write_bytes(built.path.read_bytes())
    return folder / "result.json"


def _quality(printed: str, run: str) -> float:
    """The quality `score show --json` gives the reading of one run."""
    found = []

    def walk(value):
        if isinstance(value, dict):
            if value.get("id", "").endswith(run) and "quality" in value:
                found.append(value["quality"])
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)
    walk(json.loads(printed))
    assert len(found) == 1, found
    return found[0]


def test_the_score_is_acceptance_at_the_threshold_unless_outcome_score_as_the_page_says(tmp_path, monkeypatch,
                                                                                         capsys):
    text = " ".join(PAGE.read_text(encoding="utf-8").split())
    assert "a range on each arm's share of runs accepted at the threshold (on its grade with `--outcome score`)" in text
    assert ("the score `plugin-eval` is whether each run was accepted at the threshold, 1 or 0 (the grade itself with "
            "`--outcome score`") in text
    block = next(b for b in SH.findall(PAGE.read_text(encoding="utf-8")) if "experiment define" in b)
    lines = [line for line in block.splitlines() if line.startswith("loopmath ")]
    assert [line.split()[1] for line in lines] == ["adapters", "experiment", "record", "describe"]
    run = "fix-null-check:with:2"   # graded 0.75 at plugin eval's default threshold of 1.0
    assert any(case["name"] == "fix-null-check" for case in F.docs_suite()["cases"])
    for extra, want in (([], 0.0), (["--outcome", "score"], 0.75)):
        folder = tmp_path / ("score" if extra else "accept")
        folder.mkdir()
        _result(folder)
        monkeypatch.chdir(folder)
        _run([f"{lines[0]} {' '.join(extra)}".strip(), *lines[1:]], folder / "home", capsys)
        experiment = json.loads((folder / "rows.experiment.json").read_text(encoding="utf-8"))["id"]
        (_, _, printed), = _run([f"loopmath score show --experiment {experiment} --json"], folder / "home", capsys)
        assert abs(_quality(printed, run) - want) < 1e-9, extra


def test_the_cost_example_records_the_runs_with_their_dollars(tmp_path, monkeypatch, capsys):
    text = PAGE.read_text(encoding="utf-8")
    at = text.index("`--cost-from FILE` gives each run its cost")
    (tmp_path / "costs.jsonl").write_text(re.search(r"```\n(.*?)```", text[at:], re.S).group(1), encoding="utf-8")
    block = next(b for b in SH.findall(text) if "--cost-from" in b)
    lines = [line for line in block.splitlines() if line.startswith("loopmath ")]
    assert "--rows rows.jsonl" in lines[0] and [line.split()[1] for line in lines[1:]] == ["experiment", "record",
                                                                                          "describe"]
    _result(tmp_path)
    monkeypatch.chdir(tmp_path)
    _run(lines, tmp_path / "home", capsys)
    (_, _, printed), = _run(["loopmath describe --json"], tmp_path / "home", capsys)
    spent = json.loads(printed)["spent"]
    assert spent["runs_usd"] > 0 and spent["unknown"] == 22, spent   # the two runs the file prices, of 24


def test_the_page_states_cost_replicates_the_cap_and_what_is_withheld():
    text = PAGE.read_text(encoding="utf-8")
    for phrase in ("--cost-from", "never split", "add cases", "--max-pairs", "--r-max", "withheld", "not comparable",
                   "provisional", "unverified", DOCS_URL, "schemaVersion"):
        assert phrase in text, phrase
    assert "\u2014" not in text


def test_the_readme_leads_to_the_page_through_the_plugin():
    """The README stays short: it links the adapters plugin's README, or the plugin index, and that page links this
    one and names the importer."""
    pages = [p for p in _links(ROOT / "README.md") if p.is_relative_to(ROOT / "plugins") and p.suffix == ".md"]
    leading = [p for p in pages if PAGE.resolve() in _links(p)]
    assert leading, pages
    assert any("adapt plugin-eval" in p.read_text(encoding="utf-8") for p in leading), leading


def test_the_fixture_readme_cites_a_source_for_every_field_the_reader_uses():
    text = (Path(__file__).resolve().parent / "README.md").read_text(encoding="utf-8")
    for name in PE.FIELDS_USED:
        line = next((ln for ln in text.splitlines() if f"`{name}`" in ln), None)
        assert line is not None, name
        assert re.search(r"https://code\.claude\.com/docs/en/[\w/-]+(#[\w-]+)?", line), (name, line)
        assert ("documented" in line) != ("assumed" in line), (name, line)   # each says which it is
