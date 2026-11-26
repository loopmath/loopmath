"""0.3.1: errors under `--json`, an unknown cost, and a store path that is a file.

- Under `--json`, a command that fails prints one JSON object on stdout (`"ok": false`, `error`, `exit`) with the
  same exit code and the same message on stderr: `fit`, `posterior`, `recommend` and `runs`, and every usage error.
  A command that printed its own JSON error is left alone, and without `--json` nothing changes.
- `runs`, `status` and `budget` never show an unknown cost as $0: `cost unknown`, or `$X known`.
- `self status` with a root folder that is a file, or a file on its path, says so in one line and exits 1, with no
  traceback.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from loopmath.cmd import main


ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "spec" / "examples" / "harness-runs"


@pytest.fixture
def store(tmp_path, monkeypatch):
    home = tmp_path / "lm"
    monkeypatch.setenv("LOOPMATH_HOME", str(home))
    return home


def _run(capsys, *argv: str) -> tuple[int, str, str]:
    try:
        code = main(list(argv))
    except SystemExit as exc:
        code = exc.code
    out, err = capsys.readouterr()
    return code, out, err


def _one_error(out: str, code: int) -> dict:
    obj = json.loads(out)  # exactly one object: json.loads refuses trailing text
    assert obj["schema"].startswith("loopmath.") and obj["ok"] is False and obj["exit"] == code
    assert obj["error"]
    return obj


def test_a_hint_line_goes_to_its_own_field(capsys):
    from loopmath import cli_errors

    def fails(args):
        print("error: no fit yet", file=sys.stderr)
        print("hint: `loopmath plan --members grid` needs no fit", file=sys.stderr)
        return 5

    assert cli_errors.run_guarded(fails, None, "plan") == 5
    obj = _one_error(capsys.readouterr().out, 5)
    assert obj["error"] == "no fit yet" and obj["hint"] == "`loopmath plan --members grid` needs no fit"


def test_json_after_a_double_dash_is_not_the_flag():
    from loopmath import cli_errors

    assert cli_errors.wants_json(["runs", "--json"]) and not cli_errors.wants_json(["runs", "--", "--json"])


def test_an_uncaught_exception_prints_the_object_and_still_raises(capsys):
    from loopmath import cli_errors

    def boom(args):
        raise RuntimeError("broken store")

    with pytest.raises(RuntimeError):
        cli_errors.run_guarded(boom, None, "status")
    obj = _one_error(capsys.readouterr().out, 1)
    assert obj["error"] == "RuntimeError: broken store" and obj["command"] == "status"


@pytest.mark.parametrize("how", ["env", "flag"])
@pytest.mark.parametrize("json_flag", [False, True])
def test_status_on_a_file_store_path_is_one_error_line(tmp_path, monkeypatch, capsys, how, json_flag):
    afile = tmp_path / "afile"
    afile.write_text("not a store\n")
    argv = ["self", "status"] + (["--home", str(afile)] if how == "flag" else []) + (["--json"] if json_flag else [])
    if how == "env":
        monkeypatch.setenv("LOOPMATH_HOME", str(afile))
    got, out, err = _run(capsys, *argv)
    assert got == 1
    said = f"the root folder {afile} is a file; point --home or LOOPMATH_HOME at a folder"
    assert err == f"error: {said}\n"
    if json_flag:
        assert _one_error(out, 1)["error"] == said
    else:
        assert out == ""


def test_a_file_on_the_root_folder_s_path_is_named(tmp_path, capsys):
    afile = tmp_path / "afile"
    afile.write_text("x")
    got, out, err = _run(capsys, "self", "status", "--home", str(afile / "sub"))
    assert got == 1 and out == ""
    assert err == (f"error: the root folder {afile / 'sub'} cannot be made: {afile} on its path is a file; "
                   "point --home or LOOPMATH_HOME at a folder\n")
