"""`docs/eval-recording.md`, held to the code. (The agent guide `eval-record` went with the old command line in 0.5.)

The tutorial tells people how to record runs and judge outputs for `loopmath eval`. What it shows is checked
here against the real commands and the real validators:

- the example study under `docs/examples/eval-recording/` is what `record_study.py` writes, byte for byte, and
  every example passes `eval rubric check` and `eval scores check`, with the counts its design gives;
- a block marked `<!-- file: NAME -->` holds lines of that example file, word for word;
- a block marked `<!-- output: NAME -->` is the standard output of the command of that name, run here, and a
  block marked `<!-- stderr: NAME -->` is its standard error;
- a table marked `<!-- fields: SCHEMA -->` names members of that format: each one is known to the validator
  (a name it does not know is caught), and its "Required" cell is what the validator does when it is left out;
- a table marked `<!-- columns: TABLE -->` names the columns `eval scores import` reads from a CSV;
- a block marked `<!-- refusal: NAME -->` is the message `eval scores check` prints for that mistake, made here
  by breaking a copy of the example in one place;
- what the tutorial says the check lets through, it lets through;
- what the recording rules are for is checked on the model the fit builds, not only on the schema: the item
  lines of one call are one reading, the calls in the files are the requests the generator made, and a
  correction leaves the number of panel requests as it was;
- every example run is marked simulated, and the fit takes the examples only with `--allow-simulated`;
- a limit the tutorial states: the verdicts of one pair request share a call id in the record, and the fit
  builds the same model whether they share it or not. While that holds, the limit stays in the documents;
- every `loopmath eval` command shown parses, and every link to a heading lands.

A block marked `<!-- recorded: NAME -->` is output that depends on the engine's draws. The test marked `slow`
runs the fit of the walk with the default engine (about 10 seconds on 2 cores) and compares those blocks with
the numbers masked. It runs only with LOOPMATH_EVAL_SLOW=1.
"""

from __future__ import annotations

import copy
import json
import re
import shutil
import types
from pathlib import Path

import numpy as np
import pytest

from loopmath.eval import contracts as C
from loopmath.eval import engine_pymc as engine
from loopmath.eval import model as M
from loopmath.eval import scores as S

REPO = Path(__file__).parents[2]
DOC = REPO / "docs" / "eval-recording.md"
EX = REPO / "docs" / "examples" / "eval-recording"
needs_engine = pytest.mark.skipif(not engine.available(), reason="needs the [bayes] extra")
EM_DASH = chr(0x2014)


# ---------------------------------------------------------------------------------------------------
# Reading the tutorial

TAG = re.compile(r"<!-- (file|output|stderr|recorded|refusal|fields|columns): (.+?) -->")


def tagged(text: str, kind: str) -> list[tuple[str, list[str]]]:
    """`(argument, lines)` of each fenced block or table that follows a `<!-- kind: argument -->` line."""
    lines, found = text.splitlines(), []
    for n, line in enumerate(lines):
        match = TAG.fullmatch(line.strip())
        if match is None or match.group(1) != kind:
            continue
        rest, body = lines[n + 1:], []
        if rest and rest[0].startswith("```"):
            for row in rest[1:]:
                if row.startswith("```"):
                    break
                body.append(row)
        else:
            for row in rest:
                if not row.startswith("|"):
                    break
                body.append(row)
        assert body, f"nothing follows the mark on line {n + 1}"
        found.append((match.group(2), body))
    return found


def table(rows: list[str]) -> list[list[str]]:
    """The cells of a Markdown table, without its two heading rows."""
    return [[cell.strip() for cell in row.strip().strip("|").split("|")] for row in rows[2:]]


def named(cell: str) -> str:
    """The name a table cell gives in backticks."""
    match = re.fullmatch(r"`([^`]+)`", cell)
    assert match, f"the cell {cell!r} is not one name in backticks"
    return match.group(1)


def masked(lines: list[str]) -> list[str]:
    """Lines with every number replaced, for output that depends on the engine's draws."""
    return [re.sub(r"[-+]?\d+(?:\.\d+)?", "N", line) for line in lines]


@pytest.fixture(scope="module")
def doc() -> str:
    return DOC.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------------------------------
# Blocks of the tutorial against the files and the commands

def test_every_file_block_holds_lines_of_its_example_file(doc):
    blocks = tagged(doc, "file")
    assert len(blocks) >= 20
    for name, block in blocks:
        real = (EX / name).read_text(encoding="utf-8").splitlines()
        rest = iter(real)
        for line in block:
            assert any(line == other for other in rest), f"{name}: not a line of the file, or out of order: {line[:120]}"
    assert {name for name, _ in blocks} >= {
        "record_study.py", "study/runs.jsonl", "study/scores.jsonl", "study/pairs.jsonl", "study/value.json",
        "study-reviewer.csv", "study-reviewer-pairs.csv", "scales/rubric.json", "scales/judges.json",
        "scales/runs.jsonl", "scales/scores.jsonl", "scales/pairs.jsonl", "scales/items.jsonl", "ocp/r201.ocp.json"}


def test_every_json_line_shown_is_a_valid_record(doc):
    """Each line of a `.jsonl` block validates on its own, so a reader can copy any of them."""
    validators = {C.SCHEMA_RUNS: C.validate_run, C.SCHEMA_SCORES: C.validate_score, C.SCHEMA_PAIRS: C.validate_pair,
                  C.SCHEMA_ITEMS: C.validate_item}
    seen = 0
    for name, block in tagged(doc, "file"):
        if name.endswith(".jsonl"):
            for line in block:
                row = json.loads(line)
                validators[row["schema"]](row, name)
                seen += 1
    assert seen >= 30


# ---------------------------------------------------------------------------------------------------
# Field tables against the validators

FULL = {
    C.SCHEMA_RUBRIC: (C.validate_rubric, {
        "schema": C.SCHEMA_RUBRIC, "id": "answer", "version": "1", "steps": ["draft", "final"],
        "components": [{"id": "depth", "title": "Depth", "role": "criterion",
                        "scale": {"kind": "linear", "range": [0, 10]}, "better": "higher", "applies_to": ["final"],
                        "anchors": "anchors/depth.md", "review_minutes": 2, "compare_minutes": 1,
                        "human_only": False}]}),
    C.SCHEMA_JUDGES: (C.validate_judges, {
        "schema": C.SCHEMA_JUDGES, "anchor": ["reviewer-1"], "min_anchor_targets": 6,
        "judges": [{"id": "judge-main", "kind": "model",
                    "model": {"id": "model-large", "family": "alpha", "provider": "example-cloud"},
                    "effort": "high", "prompt": "rubric-prompt-v2", "mode": "panel",
                    "reference": {"shown": True, "version": "ref-1",
                                  "author": {"kind": "verified", "model": {"id": "model-small", "family": "beta"}}},
                    "blinded": True, "cost_usd_per_call": 0.03, "components": ["depth"]},
                   {"id": "reviewer-1", "kind": "person"}]}),
    C.SCHEMA_RUNS: (C.validate_run, {
        "schema": C.SCHEMA_RUNS, "run": "r001", "input": "q01", "arm": "baseline", "split": "dev",
        "steps": [{"step": "final", "model": {"id": "model-small", "family": "beta"}, "effort": "low",
                   "variant": "prompt-a"}],
        "cost_usd": 0.01, "simulated": False, "refs": {"output": "outputs/r001.md"}}),
    C.SCHEMA_SCORES: (C.validate_score, {
        "schema": C.SCHEMA_SCORES, "id": "c0001.depth", "run": "r001", "step": "final", "component": "depth",
        "judge": "judge-main", "call": "c0001", "value": 6.5, "rubric": "answer@1",
        "observed_at": "2026-03-02T09:00:00+00:00", "replaces": "c0000.depth", "assignment": "lb-001",
        "cost_usd": 0.03}),
    C.SCHEMA_PAIRS: (C.validate_pair, {
        "schema": C.SCHEMA_PAIRS, "id": "c0002", "a": "r001", "b": "r002", "step": "final", "component": "overall",
        "judge": "judge-main", "call": "c0002", "shown_first": "a", "verdict": "tie", "rubric": "answer@1",
        "observed_at": "2026-03-02T09:00:20+00:00", "replaces": "c0001", "assignment": "lb-002", "cost_usd": 0.05}),
    C.SCHEMA_ITEMS: (C.validate_item, {
        "schema": C.SCHEMA_ITEMS, "id": "q01.deadline", "input": "q01", "component": "covers",
        "label": "States the deadline", "source": {"kind": "model_verified", "model": "model-large"}}),
    C.SCHEMA_VALUE: (C.validate_value, {
        "schema": C.SCHEMA_VALUE, "weights": {"depth": 2}, "gated_value": 0,
        "gates": [{"component": "correct", "at_least": 1, "step": "final"}],
        "objective": {"kind": "best_value", "margin": 0.1, "reference": "baseline", "cost_cap_usd": 1.0}}),
}
FREE = ("ext", "refs", "weights")       # objects whose member names are the user's own


def holder(obj: dict, path: str) -> tuple[dict, str]:
    """The object that holds the last name of a dotted path, and that name. `name[]` is the first entry of a list."""
    parts = path.split(".")
    for part in parts[:-1]:
        obj = obj[part[:-2]][0] if part.endswith("[]") else obj[part]
        assert isinstance(obj, dict), path
    return obj, parts[-1]


def code_of(validate, obj: dict) -> str | None:
    """The code of the refusal a validator gives an object, or None when it takes it."""
    try:
        validate(obj)
    except C.ContractError as exc:
        return exc.code
    return None


def paths(obj: object, base: str = "") -> set[str]:
    """Every member path of a JSON value, in the tutorial's notation."""
    found: set[str] = set()
    if isinstance(obj, dict):
        for name, value in obj.items():
            here = f"{base}.{name}" if base else name
            found.add(here)
            if name not in FREE:
                found |= paths(value, here)
    elif isinstance(obj, list) and any(isinstance(one, dict) for one in obj):
        for one in obj:
            found |= {base + "[]" + path[len(base):] for path in paths(one, base)}
    return found


def field_tables(doc: str) -> dict[str, list[list[str]]]:
    tables = {schema: table(rows) for schema, rows in tagged(doc, "fields")}
    assert set(tables) == set(FULL), "one field table per format"
    return tables


def test_the_full_examples_behind_the_field_tables_are_valid():
    for schema, (validate, full) in FULL.items():
        assert code_of(validate, copy.deepcopy(full)) is None, schema


@pytest.mark.parametrize("schema", sorted(FULL))
def test_every_member_a_field_table_names_is_known_to_the_validator(doc, schema):
    """A name the format does not have is refused as an unknown member. So: each documented name, set to null in
    a full valid record, must not be refused that way, and a made-up name in the same place must be."""
    validate, full = FULL[schema]
    rows = field_tables(doc)[schema]
    assert rows[0][0] == "`schema`" and schema in rows[0][3]
    for row in rows:
        path = named(row[0])
        obj = copy.deepcopy(full)
        where, name = holder(obj, path)
        where[name.removesuffix("[]")] = None
        assert code_of(validate, obj) != "unknown_member", f"{schema}: {path} is not a member"
        obj = copy.deepcopy(full)
        where, name = holder(obj, path)
        where[name.removesuffix("[]") + "_x"] = None
        assert code_of(validate, obj) == "unknown_member", f"{schema}: the check does not reach {path}"


@pytest.mark.parametrize("schema", sorted(FULL))
def test_every_required_cell_is_what_the_validator_does(doc, schema):
    """Left out of a full valid record, a member marked `yes` is refused as missing and a member marked `no` is
    not missed. Cells that state a condition are not checked here."""
    validate, full = FULL[schema]
    checked = 0
    for row in field_tables(doc)[schema]:
        path, required = named(row[0]), row[2]
        obj = copy.deepcopy(full)
        where, name = holder(obj, path)
        where.pop(name.removesuffix("[]"), None)
        if required == "yes":
            code = code_of(validate, obj)
            assert code is not None if path == "schema" else code == "missing_member", f"{schema}: {path}: {code}"
        elif required.startswith("no"):
            assert code_of(validate, obj) is None, f"{schema}: {path} is marked optional and is missed"
        else:
            continue
        checked += 1
    assert checked >= 5


def test_the_field_tables_leave_no_member_of_the_examples_out(doc):
    """Every member used by the full records above and by the committed example files has a row."""
    tables = {schema: {named(row[0]).replace("[]", "") for row in rows} for schema, rows in field_tables(doc).items()}
    used = {schema: paths(full) for schema, (_, full) in FULL.items()}
    for folder in ("study", "scales"):
        for name, schema in (("rubric.json", C.SCHEMA_RUBRIC), ("judges.json", C.SCHEMA_JUDGES),
                             ("value.json", C.SCHEMA_VALUE)):
            if (EX / folder / name).is_file():
                used[schema] |= paths(json.loads((EX / folder / name).read_text(encoding="utf-8")))
        for name, schema in ((C.RUNS_FILE, C.SCHEMA_RUNS), (C.SCORES_FILE, C.SCHEMA_SCORES),
                             (C.PAIRS_FILE, C.SCHEMA_PAIRS), (C.ITEMS_FILE, C.SCHEMA_ITEMS)):
            if (EX / folder / name).is_file():
                for line in (EX / folder / name).read_text(encoding="utf-8").splitlines():
                    used[schema] |= paths(json.loads(line))
    for schema, names in used.items():
        missing = {path.replace("[]", "") for path in names} - tables[schema]
        assert not missing, f"{schema}: no row for {sorted(missing)}"


# ---------------------------------------------------------------------------------------------------
# The mistakes the tutorial names, made on a copy of `scales`

def broken(tmp_path: Path, change, source: str = "scales") -> Path:
    """A copy of an example study with one change made to its tables."""
    study = tmp_path / "study"
    shutil.copytree(EX / source, study)
    names = [name for name in ("runs", "scores", "pairs", "items") if (study / f"{name}.jsonl").is_file()]
    tables = {name: [json.loads(line) for line in (study / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
              for name in names}
    change(tables)
    for name in names:
        (study / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in tables[name]),
                                             encoding="utf-8")
    return study


def score(n: int):
    """A change to line `n` of `scales/scores.jsonl` (1 is the first line)."""
    def with_change(**members):
        def change(tables):
            row = tables["scores"][n - 1]
            for name, value in members.items():
                if value is None:
                    del row[name]
                else:
                    row[name] = value
        return change
    return with_change


def report(study: object) -> dict:
    """What `eval scores check` reports of a study folder (`scores.check_study`), with the rubric and the judges
    file of that folder. `ok` is the check's exit 0."""
    study = Path(str(study))
    return S.check_study(C.read_study(study), C.read_document(study / "rubric.json", C.SCHEMA_RUBRIC),
                         C.read_document(study / "judges.json", C.SCHEMA_JUDGES))


def _own_item_calls(tables):
    for row in tables["scores"]:
        if "item" in row:
            row["call"] = row["id"]


def _fix_under_a_new_call(tables):
    for row in tables["scores"]:
        if "replaces" in row:
            row["call"] = row["id"]


# ---------------------------------------------------------------------------------------------------
# What the recording rules are for: the model the fit builds

def design(study: Path, **options) -> M.Design:
    """The model `eval fit` builds from a study folder (the examples are simulated, so that is allowed)."""
    rubric = C.read_document(study / "rubric.json", C.SCHEMA_RUBRIC)
    judges = C.read_document(study / "judges.json", C.SCHEMA_JUDGES)
    return M.build(C.read_study(study), rubric, judges, allow_simulated=True, **options)


def item_readings(built: M.Design) -> list[tuple[str, int, int]]:
    """`(judge, passed, of)` of every `items` reading of a model."""
    data, judges = built.data, [row["id"] for row in built.judges["judges"]]
    return sorted((judges[j], int(k), int(n)) for kind, j, k, n in
                  zip(data["g_kind"], data["g_j"], data["g_k"], data["g_n"]) if kind == M.ITEMS)


def _drop(reading_id: str):
    def change(tables):
        tables["scores"] = [row for row in tables["scores"] if row["id"] != reading_id]
    return change


def test_the_item_lines_of_one_call_are_one_reading_of_the_model(tmp_path):
    """Call `c0008` of `scales` has three item lines, passed 1, 0, 1: the model reads one reading, 2 of 3. With
    the correction of its `owner` line, which keeps the call, it reads 3 of 3. Under a call id per line, which
    the check lets through, the same lines are three readings of one item each."""
    lines = [json.loads(line) for line in (EX / "scales" / "scores.jsonl").read_text(encoding="utf-8").splitlines()]
    first = [(row["item"], row["value"]) for row in lines if row["call"] == "c0008" and "replaces" not in row]
    assert first == [("doc-01.deadline", 1), ("doc-01.owner", 0), ("doc-01.cost", 1)]
    count = ("judge-cheap", 2, 3)                                   # the count line of the panel call
    for name in ("as-written", "split"):
        (tmp_path / name).mkdir()
    before = broken(tmp_path / "as-written", _drop("c0008.covers.owner.fix1"))
    assert item_readings(design(before)) == [count, ("judge-main", 2, 3)]
    assert item_readings(design(EX / "scales")) == [count, ("judge-main", 3, 3)]

    def split(tables):
        _drop("c0008.covers.owner.fix1")(tables)
        _own_item_calls(tables)
    study = broken(tmp_path / "split", split)
    assert report(study)["ok"] is True
    assert item_readings(design(study)) == [count, ("judge-main", 0, 1), ("judge-main", 1, 1), ("judge-main", 1, 1)]


def generator():
    """`record_study.py`, loaded as a module. Compiled here, so that no bytecode file is left beside it."""
    path = EX / "record_study.py"
    module = types.ModuleType("record_study")
    module.__file__ = str(path)
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), module.__dict__)
    return module


def test_a_correction_keeps_its_call_so_a_panel_request_stays_one_request(tmp_path):
    """The model has one call variable per panel request. The generated study has 32 + 8 panel requests and
    one corrected line; `scales` has one panel request of `judge-cheap` and one sitting of `reviewer-2` with a
    corrected line. The corrections keep their calls, so the counts are 40 and 2. Under a new call id, which
    the check lets through, each correction adds a request that was never made."""
    for name in ("study", "scales"):
        (tmp_path / name).mkdir()
    assert design(EX / "study").data["n_pc"] == 32 + 8
    assert design(broken(tmp_path / "study", _fix_under_a_new_call, "study")).data["n_pc"] == 32 + 8 + 1
    assert design(EX / "scales").data["n_pc"] == 2
    assert design(broken(tmp_path / "scales", _fix_under_a_new_call)).data["n_pc"] == 2 + 1
    got = report(EX / "scales")
    assert sorted((row["table"], row["id"], row["by"]) for row in got["not_read"]) == [
        ("pairs", "h0003.overall", "h0003.overall.fix1"), ("readings", "c0008.covers.owner", "c0008.covers.owner.fix1"),
        ("readings", "h0001", "h0001.fix1"), ("readings", "h0002.depth", "h0002.depth.fix1")]
    for table in ("scores", "pairs"):
        rows = {row["id"]: row for row in C.read_lines(EX / "scales" / f"{table}.jsonl",
                                                       C.SCHEMA_SCORES if table == "scores" else C.SCHEMA_PAIRS)}
        fixes = [row for row in rows.values() if "replaces" in row]
        assert fixes and all(row["call"] == rows[row["replaces"]]["call"] and row["id"] != row["replaces"]
                             for row in fixes), table


def same(one: object, other: object) -> bool:
    """Whether two values of a model's engine input are equal: arrays by shape, type and content."""
    if isinstance(one, np.ndarray) or isinstance(other, np.ndarray):
        return (isinstance(one, np.ndarray) and isinstance(other, np.ndarray) and one.shape == other.shape
                and one.dtype == other.dtype and bool(np.array_equal(one, other)))
    if isinstance(one, (list, tuple)):
        return (type(one) is type(other) and len(one) == len(other)
                and all(same(a, b) for a, b in zip(one, other)))
    return type(one) is type(other) and one == other


def _split_pair_calls(tables):
    """Give every verdict of a pair call with several verdicts a call of its own. A correction keeps the
    call of the line it corrects."""
    by_id = {row["id"]: row for row in tables["pairs"]}
    for row in tables["pairs"]:
        if "replaces" not in row and row["call"] == "h0003":
            row["call"] = row["id"]
    for row in tables["pairs"]:
        if "replaces" in row:
            row["call"] = by_id[row["replaces"]]["call"]


def _split_score_panel(tables):
    for row in tables["scores"]:
        if row["call"] == "c0011":
            row["call"] = row["id"]


def test_the_fit_builds_the_same_model_for_shared_and_split_pair_calls_and_the_documents_say_so(tmp_path):
    """A limit of the current fit, which the tutorial states. Call `h0003` of `scales` holds two verdicts of
    one sitting. The pair part of the model has no term for a pair call: every value of the engine input is
    the same when each verdict gets a call of its own. (The comparison can see a difference: a score panel
    split the same way changes the input.) So the page, the guide and the pair helper must say that a shared
    pair call id is kept for the record and not fitted, recommend one verdict per pair request, and say that
    true call ids stay. (Those documents are the docs lane's: this test keeps the model part.)

    When the engine learns to fit noise shared by the verdicts of one pair call, the first part of this test
    fails. Change the documents then, and this test with them."""
    for name in ("pairs", "scores"):
        (tmp_path / name).mkdir()
    pairs = C.read_lines(EX / "scales" / C.PAIRS_FILE, C.SCHEMA_PAIRS)
    shared = [row for row in pairs if row["call"] == "h0003"]
    assert sorted((row["id"], row["component"], row.get("replaces")) for row in shared) == [
        ("h0003.depth", "depth", None), ("h0003.overall", "overall", None),
        ("h0003.overall.fix1", "overall", "h0003.overall")]

    split = broken(tmp_path / "pairs", _split_pair_calls)
    rows = {row["id"]: row for row in C.read_lines(split / C.PAIRS_FILE, C.SCHEMA_PAIRS)}
    assert (rows["h0003.depth"]["call"], rows["h0003.overall"]["call"], rows["h0003.overall.fix1"]["call"]) == (
        "h0003.depth", "h0003.overall", "h0003.overall")
    assert report(split)["ok"] is True and report(split)["counts"] == report(EX / "scales")["counts"]
    as_recorded, as_split = design(EX / "scales"), design(split)
    assert as_recorded.counts["pairs_used"] == as_split.counts["pairs_used"] == 4
    assert set(as_recorded.data) == set(as_split.data) and len(as_recorded.data) > 40
    differing = sorted(name for name in as_recorded.data if not same(as_recorded.data[name], as_split.data[name]))
    assert differing == [], ("the model now tells a shared pair call from split ones: update the limit in "
                             "docs/eval-recording.md, the guide and record_pair", differing)
    assert not any("call" in name for name in as_recorded.data if name.startswith("p_"))

    control = design(broken(tmp_path / "scores", _split_score_panel))
    assert not same(as_recorded.data["n_pc"], control.data["n_pc"])           # the comparison is not blind
    assert not same(as_recorded.data["g_pc"], control.data["g_pc"])


def test_the_helpers_leave_out_what_has_no_value(tmp_path):
    """No member is written as null, and `simulated` is written only when asked for."""
    record = generator()
    record.record_run(tmp_path, run="r900", input="q90", arm="baseline", steps=[record.ARMS["baseline"]])
    record.record_run(tmp_path, run="r901", input="q90", arm="candidate", steps=[record.ARMS["candidate"]],
                      simulated=True)
    record.record_reading(tmp_path, run="r900", component="depth", judge="judge-main", call="c9000", value=5.0,
                          observed_at="2026-03-02T12:00:00+00:00")
    text = (tmp_path / C.RUNS_FILE).read_text(encoding="utf-8") + (tmp_path / C.SCORES_FILE).read_text(encoding="utf-8")
    assert "null" not in text
    real, made_up = C.read_lines(tmp_path / C.RUNS_FILE, C.SCHEMA_RUNS)
    raw = [json.loads(line) for line in (tmp_path / C.RUNS_FILE).read_text(encoding="utf-8").splitlines()]
    assert "simulated" not in raw[0] and "cost_usd" not in raw[0] and raw[1]["simulated"] is True
    assert real["simulated"] is False and made_up["simulated"] is True


# ---------------------------------------------------------------------------------------------------
# Simulated runs, and null

def test_every_example_run_is_marked_simulated():
    """All example data is made up, and every run of it says so: the study folders and the OCP documents."""
    seen = 0
    for folder in ("study", "scales"):
        for line in (EX / folder / C.RUNS_FILE).read_text(encoding="utf-8").splitlines():
            assert json.loads(line)["simulated"] is True, (folder, line[:60])
            seen += 1
    for name in ("r201.ocp.json", "r202.ocp.json"):
        document = json.loads((EX / "ocp" / name).read_text(encoding="utf-8"))
        assert isinstance(document["run"]["ext"]["dev.loopmath.simulate"], dict), name
        seen += 1
    assert seen == 32 + 2 + 2


@pytest.mark.parametrize("folder", ["study", "scales"])
def test_the_model_takes_an_example_only_when_simulated_runs_are_allowed(folder):
    study = EX / folder
    rubric = C.read_document(study / "rubric.json", C.SCHEMA_RUBRIC)
    judges = C.read_document(study / "judges.json", C.SCHEMA_JUDGES)
    with pytest.raises(C.ContractError) as refused:
        M.build(C.read_study(study), rubric, judges)
    assert refused.value.code == "simulated"
    assert M.build(C.read_study(study), rubric, judges, allow_simulated=True).counts["readings_used"] > 0


def test_null_is_refused_for_mode_and_blinded_and_leaving_them_out_is_fine(doc):
    """The tutorial says to leave out an optional member with no value, not to write null. `mode` and `blinded`
    of a judge show why: left out they get their defaults, set to null they are refused."""
    base = {"schema": C.SCHEMA_JUDGES, "judges": [{"id": "reviewer-1", "kind": "person"}]}
    (judge,) = C.validate_judges(copy.deepcopy(base))["judges"]
    assert (judge["mode"], judge["blinded"]) == ("per_component", False)
    for name, code in (("mode", "bad_choice"), ("blinded", "type")):
        document = copy.deepcopy(base)
        document["judges"][0][name] = None
        assert code_of(C.validate_judges, document) == code, name
    assert "counts as absent" not in doc
    assert "Do not write `null`" in doc and '`"mode": null`' in doc and '`"blinded": null`' in doc


# ---------------------------------------------------------------------------------------------------
# The order of the page

def test_the_page_walks_first_and_keeps_the_reference_for_the_end(doc):
    """A contents list, the short version, then the checked walk. The field tables, the CSV columns and the
    refusals are in reference sections, which are the last sections of the page."""
    lines = doc.splitlines()
    heads = [line[3:] for line in lines if line.startswith("## ")]
    assert heads[:3] == ["Contents", "The short version", "A first study, start to end"]
    assert heads[-3:] == ["Reference: the files, member by member", "Reference: CSV columns",
                          "Reference: what the check refuses, and the fix"]
    assert all(not head.startswith("Reference") for head in heads[:-3])
    at = {head: n for n, line in enumerate(lines) for head in heads if line == "## " + head}
    assert at["A first study, start to end"] < 70
    contents = "\n".join(lines[at["Contents"]:at["The short version"]])
    for head in heads[1:]:
        assert f"](#{slug(head)})" in contents, head
    walked = "\n".join(lines[at["A first study, start to end"]:at["The words"]])
    for command in TUTORIAL_COMMANDS:
        assert "$ loopmath " + command in walked, command
    for name in ("record", "rubric-check", "check"):
        assert f"<!-- output: {name} -->" in walked, name
    reference = at["Reference: the files, member by member"]
    marks = [n for n, line in enumerate(lines) if re.match(r"<!-- (fields|columns|refusal): ", line)]
    assert len(marks) >= 7 + 2 + 9 and min(marks) > reference
    assert reference > len(lines) * 0.55


# ---------------------------------------------------------------------------------------------------
# The text itself


def written_commands(text: str) -> list[str]:
    """Every `loopmath ...` line of the code blocks of a document."""
    found, inside = [], False
    for line in text.splitlines():
        if line.startswith("```"):
            inside = not inside
        elif inside and line.lstrip("$ ").startswith("loopmath "):
            found.append(line.lstrip("$ ").strip())
    return found


TUTORIAL_COMMANDS = ("eval rubric check", "eval scores import", "eval scores check", "eval fit", "eval judges",
                     "eval value", "eval labels next")


def slug(heading: str) -> str:
    """The anchor a Markdown heading gets: lower case, punctuation dropped, spaces to hyphens."""
    text = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    return text.replace(" ", "-")


def test_every_link_in_the_tutorial_lands(doc):
    """Links to a heading of this page or of `eval.md` name a real heading, and linked files are there."""
    anchors = {"": {slug(line.lstrip("#")) for line in doc.splitlines() if line.startswith("#")}}
    links = re.findall(r"\]\(([^)\s]+)\)", doc)
    assert len(links) >= 10
    for link in links:
        file, _, anchor = link.partition("#")
        if file:
            assert (DOC.parent / file).exists(), link
        if anchor:
            if file not in anchors:
                other = (DOC.parent / file).read_text(encoding="utf-8")
                anchors[file] = {slug(line.lstrip("#")) for line in other.splitlines() if line.startswith("#")}
            assert anchor in anchors[file], link


def test_the_tutorial_says_eval_is_experimental_and_links_the_limits(doc):
    assert "experimental in 0.4.5" in doc and "(eval.md#limits)" in doc
    assert "## Limits" in (DOC.parent / "eval.md").read_text(encoding="utf-8")


def test_no_em_dash_in_the_tutorial_or_the_examples():
    files = [DOC, Path(__file__)] + [path for path in EX.rglob("*")
                                      if path.is_file() and "__pycache__" not in path.parts]
    assert len(files) == 2 + 17
    for path in files:
        assert EM_DASH not in path.read_text(encoding="utf-8"), path
