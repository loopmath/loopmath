"""A given run document, row, task file, configuration file or flow document is read as JSON
(`loopmath.ocp.finite`): `NaN`, `Infinity`, `-Infinity` and a number past what a float holds are refused by file
and place, and nothing is written. Each command refuses such a file as it refuses one that is not JSON: the same
exit, and with `--json` the same envelope. Runs already stored are read as before.

`loopmath.ocp.finite` is imported inside each test that uses it, so this file collects on a build without it."""

from __future__ import annotations

import io
import json
import shutil
from pathlib import Path

import pytest

from loopmath import harness_runs as HR
from loopmath.store import fitjob

from ._common import EXAMPLES, ROOT

FLOW_FILE = EXAMPLES / "v0.4" / "lit-brief.flow.ocp.json"
PLAN = ROOT / "tests" / "fixtures" / "flows" / "plan.sample.json"
EXAMPLE = ROOT / "examples" / "flows" / "lit-brief"
ANSWERS = json.loads((EXAMPLE / "answers.json").read_text(encoding="utf-8"))
INFERRED_ANSWERS = {**ANSWERS, "steps": [{k: s[k] for k in ("id", "reads", "writes")} for s in ANSWERS["steps"]]}
AT = "2026-11-03T11:06:00-08:00"
BIG = '"1e400 here"'  # written as 1e400 in the file's text
class _Pipe(io.StringIO):
    def isatty(self) -> bool:
        return False


@pytest.fixture(autouse=True)
def _quiet(monkeypatch):
    """No refit starts, and stdin is not a terminal."""
    monkeypatch.setattr(fitjob, "spawn_fit", lambda home, **kw: {"started": True, "pid": 0})
    monkeypatch.setattr("sys.stdin", _Pipe(""))


def _stage(piece: str, role: str, model: str, effort: str, usd: float) -> dict:
    return {"role": role, "piece": piece, "agent": "api", "model": model, "effort": effort, "round": 1,
            "cost": {"usd": usd}}


def _row(rid: str = "q07-r1", **more) -> dict:
    """A logged run of the example's four steps, naming no flow."""
    return {"schema": HR.SCHEMA, "id": rid, "task_id": "q07", "arm": "base", "status": "done", "workflow": "lit-brief",
            "stages": [_stage("scout", "worker", "claude-sonnet-5-5", "default", 0.3),
                       _stage("extract", "worker", "claude-opus-5-5", "high", 1.0),
                       _stage("synthesize", "worker", "gpt-6-astra", "high", 0.6),
                       _stage("critic", "reviewer", "claude-haiku-5-5", "default", 0.05)],
            "outcome": {"name": "quality", "score": 0.78, "scale": "fraction"},
            "started_at": "2026-11-03T11:00:00-08:00", "ended_at": AT, **more}


def _flow_row(rid: str = "q07-f1") -> dict:
    """A run of the example flow's base arm, scored by its two judges."""
    row = _row(rid, flow={"id": "lit-brief", "version": 1})
    row["outcome"] = {"judges": [{"id": "j-claude", "score": 0.8, "observed_at": "2026-11-03T11:07:00-08:00"},
                                 {"id": "j-astra", "score": 0.7, "observed_at": "2026-11-03T11:08:00-08:00"}]}
    return row


def _text(value) -> str:
    """JSON text as Python's writer gives it (NaN and Infinity as tokens), with 1e400 written in."""
    return json.dumps(value).replace(BIG, "1e400")


def _strict(text: str):
    def refuse(token):
        raise AssertionError(f"{token} in written JSON")

    return json.loads(text, parse_constant=refuse)


def _tree(root: Path) -> dict[str, bytes]:
    """Every file under `root` but a store's lock, by path."""
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*"))
            if p.is_file() and p.name != "lock"}


def _strings(value) -> list[str]:
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return [value] if isinstance(value, str) else []


@pytest.fixture
def lb(tmp_path) -> Path:
    """The example flow with a plan of two arms."""
    folder = tmp_path / "lit-brief"
    folder.mkdir()
    shutil.copyfile(FLOW_FILE, folder / "flow.ocp.json")
    shutil.copyfile(PLAN, folder / "plan.json")
    return folder


# ------------------------------------------------------------------ the reader

@pytest.mark.parametrize("text, words", [
    ("NaN", "the document: NaN is not a JSON number"),
    ("Infinity", "the document: Infinity is not a JSON number"),
    ("-Infinity", "the document: -Infinity is not a JSON number"),
    ("1e400", "the document: 1e400 is past what a float holds"),
    ("-1e400", "the document: -1e400 is past what a float holds"),
    ('{"a": {"b": NaN}}', "a.b: NaN is not a JSON number"),
    ("[1, [2, Infinity]]", "1.1: Infinity is not a JSON number"),
    ('{"stages": [{"cost": {"usd": 1E+400}}]}', "stages.0.cost.usd: 1E+400 is past what a float holds"),
    ('{"run": {"ext": {"dev.example": {"x": -Infinity}}}}',
     'run.ext["dev.example"].x: -Infinity is not a JSON number'),
    ('{"": NaN}', '[""]: NaN is not a JSON number'),
    ('{"12": [NaN]}', '["12"].0: NaN is not a JSON number'),
    ('{"a b": {"c": NaN}}', '["a b"].c: NaN is not a JSON number'),
    ('{"a[0]": NaN}', '["a[0]"]: NaN is not a JSON number'),
    ('{"say \\"x\\"": NaN}', '["say \\"x\\""]: NaN is not a JSON number'),
    ('{"line\\nbreak": NaN}', '["line\\nbreak"]: NaN is not a JSON number'),
], ids=["nan", "infinity", "minus infinity", "past a float", "past a float, negative", "in an object",
        "in a list", "a cost", "a member name with a dot", "empty name", "digits name", "white space name",
        "brackets name", "quotes name", "line break name"])
def test_the_reader_names_each_place_and_its_words(text, words):
    from loopmath.ocp import finite

    with pytest.raises(finite.NotFinite) as caught:
        finite.loads(text)
    assert isinstance(caught.value, ValueError)
    assert str(caught.value) == words and caught.value.places == [words]


def test_five_places_name_three_and_count_the_rest():
    from loopmath.ocp import finite

    with pytest.raises(finite.NotFinite) as caught:
        finite.loads('{"a": NaN, "b": [Infinity, 1e400], "c": {"d": -Infinity}, "e": -1e400}')
    assert str(caught.value) == ("a: NaN is not a JSON number; b.0: Infinity is not a JSON number; b.1: 1e400 is "
                                 "past what a float holds and 2 more")
    assert caught.value.places[3:] == ["c.d: -Infinity is not a JSON number", "e: -1e400 is past what a float holds"]


@pytest.mark.parametrize("text", ["1.7976931348623157e308", "5e-324", "1e-400", "-0.0", "1" + "0" * 400, '"NaN"',
                                  '{"Infinity": ["-Infinity", 0.5]}', '{"x":1,"x":2}'],
                         ids=["largest float", "smallest float", "under range", "negative zero",
                              "an integer of 401 digits", "a string", "names and strings", "a member given twice"])
def test_what_json_loads_takes_is_read_as_it_reads_it(text):
    from loopmath.ocp import finite

    got, want = finite.loads(text), json.loads(text)
    assert json.dumps(got) == json.dumps(want) and type(got) is type(want)


@pytest.mark.parametrize("text, words", [
    ('{"x":NaN,"x":1}', "x: NaN is not a JSON number"),
    ('{"x":Infinity,"x":null}', "x: Infinity is not a JSON number"),
    ('{"x":1e400,"x":2}', "x: 1e400 is past what a float holds"),
    ('{"x":{"a":-Infinity},"x":{}}', "x.a: -Infinity is not a JSON number"),
], ids=["nan", "infinity", "past a float", "in an object given again"])
def test_a_value_a_later_member_replaces_is_refused_too(text, words):
    """The token is in the text though the value read is the later member's."""
    from loopmath.ocp import finite

    with pytest.raises(finite.NotFinite) as caught:
        finite.loads(text)
    assert str(caught.value) == words and caught.value.places == [words]
