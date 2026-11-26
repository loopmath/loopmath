"""Small 0.2.7 fixes: `config unset`, the fit's note on an unreadable config, and the omp adapter's namespace.

- `loopmath config unset KEY` removes one key from config.toml and keeps every other line, beside a table header
  with a comment too; the README names it.
- `fit` with a config.toml it cannot read says that outcomes use the built-in q, as `runs` and `share` do.
- The omp adapter's namespace left with the adapters plugin, and its test with it
  (plugins/adapters/tests/test_adapter_omp.py).
- `skill uninstall --scope project` leaves no empty folder behind; a folder with anything else in it stays, and
  so do the user scope's folders.
- `run record --help`, the README, the record-run skill and the agent reference say, beside the window rule, how a
  child thread, a compaction reset and a session that cannot be cut are counted.
- `doctor` counts a model a Codex thread switched to among the models it saw, as onboard and `run record` price it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from loopmath.skill import install as inst

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("line,path", [("[outcome.q]", ("outcome", "q")), ("  [outcome.q]  # tiers", ("outcome", "q")),
                                       ('[a."b]c"] # x', ("a", "b]c")), ("[[runs]]", None), ("[a] b = 1", None),
                                       ("a = [1]", None), ("[a", None)])
def test_a_header_line_is_read_with_or_without_a_comment(line, path):
    from loopmath.store.config import _header_path

    assert _header_path(line) == path


@pytest.fixture
def skill_env(tmp_path, monkeypatch):
    home, project = tmp_path / "home", tmp_path / "repo"
    home.mkdir()
    project.mkdir()
    for name in ("CLAUDE_CONFIG_DIR", "CODEX_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(project)
    return home, project


@pytest.mark.parametrize("codex_skills", [False, True])
def test_a_project_uninstall_leaves_no_empty_folder(skill_env, codex_skills):
    home, project = skill_env
    if codex_skills:
        (home / ".codex" / "skills").mkdir(parents=True)
    inst.install("both", "project")
    assert (project / ".claude" / "skills").is_dir() and (project / ".codex").is_dir()
    inst.uninstall("both", "project")
    assert list(project.rglob("*")) == []


def test_folders_with_other_files_and_the_user_scope_folders_stay(skill_env):
    home, project = skill_env
    (project / ".claude").mkdir()
    (project / ".claude" / "settings.json").write_text("{}\n")
    (home / ".codex" / "skills").mkdir(parents=True)
    for scope in ("project", "user"):
        inst.install("both", scope)
        inst.uninstall("both", scope)
    assert sorted(p.relative_to(project).as_posix() for p in project.rglob("*")) == [".claude", ".claude/settings.json"]
    assert (home / ".codex" / "skills").is_dir() and (home / ".claude" / "skills").is_dir()


def test_doctor_sees_the_model_a_thread_switched_to(tmp_path):
    from loopmath.skill.doctor import seen_models
    from tests.logmatch.test_logmatch_codex_threads import SID, _rollout

    path = _rollout(tmp_path / "sessions", 20, SID, [("model", "gpt-6-sol"), ("usage", 1_000, 0),
                                                     ("model", "gpt-6-astra"), ("usage", 2_000, 0)])
    models, parse = seen_models({"codex": [path]})
    assert models == {"gpt-6-sol": 1, "gpt-6-astra": 1} and parse["records"] == 1
    one = _rollout(tmp_path / "one", 21, SID.replace("b2", "b3"), [("model", "gpt-6-sol"), ("usage", 1_000, 0)])
    assert seen_models({"codex": [one]})[0] == {"gpt-6-sol": 1}
