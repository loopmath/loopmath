"""The written contracts: every example parses, and the pages say what the code says."""

import json
import re
from pathlib import Path

import pytest

from loopmath.contracts import ext, lines, testing
from loopmath.contracts import experiment as experiments
from loopmath.contracts.canon import canonical
from loopmath.harness_runs import rows

SPEC = Path(__file__).resolve().parents[2] / "spec"
if not (SPEC / "log.md").is_file():
    pytest.skip("the spec folder is not in this tree", allow_module_level=True)


def examples(name, heading=None):
    text = (SPEC / name).read_text("utf-8")
    if heading is not None:
        text = text[text.index(heading):]
    for block in re.findall(r"```json\n(.*?)```", text, re.S):
        for line in block.splitlines():
            yield json.loads(line)


def test_every_line_in_the_log_page_is_good():
    seen = set()
    for value in examples("log.md"):
        if "schema" in value:
            assert lines.check_line(value) == [], value
            assert lines.unknown_members(value) == [] or lines.kind_of(value) == "run"
            seen.add((lines.kind_of(value), value.get("event") or value.get("did")))
        else:
            doc = experiments.from_input(value)
            assert experiments.read(doc).names == ("old", "new")
    assert {e for k, e in seen if k == "experiment"} == set(lines.EVENTS)
    assert {k for k, _ in seen} == set(lines.KINDS)


def test_the_log_page_names_every_member():
    text = (SPEC / "log.md").read_text("utf-8")
    for member in {*lines.SCORE_MEMBERS, *lines.DECISION_MEMBERS, *lines.EXPERIMENT_MEMBERS} - {"ext"}:
        assert f"`{member}" in text or f'"{member}"' in text, member
    for member in experiments.INPUT:
        assert f"`{member}`" in text, member
    for code in ("torn_line", "line_refused", "duplicate_id", "waiting_document"):
        assert f"`{code}`" in text


def test_the_table_of_keys_is_the_list_in_code():
    text = (SPEC / "loopmath-ext.md").read_text("utf-8")
    found = {}
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if line.startswith("| `dev.loopmath") and len(cells) == 5:
            found[cells[0].strip("`")] = cells[1:]
    assert found == {k: [", ".join(v.on), v.holds, v.writer, v.reader] for k, v in ext.KEYS.items()}


def test_every_example_of_a_key_fits_its_schema():
    seen = set()
    for value in examples("loopmath-ext.md"):
        (key, held), = value.items()
        seen.add(key)
        on = ext.KEYS[key].on[0]
        document = {"ocp": "0.4", "run": {"id": "run_1"}}
        if on == "signal":
            document["run"]["signals"] = [{"id": "s", "ext": value}]
        elif on == "flow":
            document = {"ocp": "0.4", "flow": {"id": "f", "ext": value}}
        else:
            document["run"]["ext"] = value
        assert ext.check_ext(document) == [], key
    assert seen == {k for k, v in ext.KEYS.items() if v.new}


def test_a_row_of_an_experiment_in_the_schema_file():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((SPEC / "harness-runs-0.1.schema.json").read_text("utf-8"))
    check = jsonschema.Draft202012Validator(schema)
    base = testing.a_row(experiment="exp-1", arm="new")
    for more in ({"chosen": {"by": "luck"}}, {"chosen": {}}, {"chosen": "plan"}, {"chosen": {"by": "draw", "p": 0}},
                 {"chosen": {"by": "draw", "p": 1.5}}, {"chosen": {"by": "plan", "predicted": "x"}},
                 {"document": {"sha256": "x"}}, {"document": {}}, {"replaces": ""}, {"replaces": 3}):
        row = {**base, **more}
        assert list(check.iter_errors(row)) and lines.check_line(row), more
        old = {k: v for k, v in row.items() if k != "experiment"}
        assert not list(check.iter_errors(old)) and not lines.check_line(old) and not rows.check_row(old), more
        assert not rows.check_row(row), "a reader of 0.4.6 takes it"
    for more in ({"chosen": {"by": "plan", "p": None, "predicted": 0.5}}, {"chosen": None}, {"document": None},
                 {"document": {"sha256": "a" * 64}}, {"replaces": "r-0"}, {"replaces": None}, {"other": 1}):
        row = {**base, **more}
        assert not list(check.iter_errors(row)) and not lines.check_line(row), more


def test_the_schema_file_and_the_check_agree_on_an_outcome():
    """A row of an experiment may hold its scores by judge, with no stages."""
    jsonschema = pytest.importorskip("jsonschema")
    check = jsonschema.Draft202012Validator(json.loads((SPEC / "harness-runs-0.1.schema.json").read_text("utf-8")))
    item = {"id": "j1", "score": 0.8, "observed_at": testing.AT}
    good = [None, {"judges": [item]}, {"judges": [item, {**item, "score": None}]}, {"accepted": True, "judges": [item]},
            {"score": 0.7, "judge": "j2", "judges": [item]}, {"score": None}, {"accepted": False, "by": "ana"},
            {"judges": [{"id": "j1", "score": 1}], "observed_at": testing.AT}]
    bad = [{}, {"judges": []}, {"judges": [{"id": "j1"}]}, {"judges": [{"id": "", "score": 1}]}, {"judges": [3]},
           {"judges": {}}, {"judges": [{**item, "observed_at": "now"}]}, {"judges": [{**item, "score": "x"}]},
           {"accepted": True, "score": 1, "judges": [item]}]
    for held, wanted in [(x, True) for x in good] + [(x, False) for x in bad]:
        row = testing.a_row("r-1", experiment="exp-1", arm="new", outcome=held)
        assert (lines.check_line(row) == []) is check.is_valid(row) is wanted, held
        old = testing.a_row("r-1", outcome=held)
        assert (lines.check_line(old) == []) is check.is_valid(old), held
    assert not check.is_valid(testing.a_row("r-1", outcome={"judges": [item]})), "a row of no experiment is as it was"


def test_the_examples_of_rows_in_a_log():
    for value in examples("harness-runs.md", "## 11. Rows in a log"):
        assert lines.check_line(value) == []


def test_a_row_of_the_run_log_is_read_as_it_was():
    for value in examples("log.md"):
        if value.get("schema") == rows.SCHEMA:
            assert rows.check_row(value) == []
            assert canonical(value)


def test_log_selection_explains_direct_outcomes_judge_repeats_and_corrections():
    page = (SPEC / "log.md").read_text("utf-8")
    section = page.split("### Which readings are used\n", 1)[1].split("\n## ", 1)[0]
    assert "direct Boolean outcome" in section and "one observed run" in section
    assert "zero scoring error" in section and "same judge and time" in section
    assert "judge fit" in section and "newest judged reading" in section
    assert all(f"`{key}`" in section for key in ("run", "judge", "name", "rubric", "call", "criterion"))
    assert "`replaces` withdraws only the reading it names" in section
