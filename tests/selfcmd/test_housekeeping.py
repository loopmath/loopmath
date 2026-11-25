"""`self doctor`, `status`, `config`, `update`, `skill`, `refit` and `prices`, as text and with --json."""

import sys
from pathlib import Path

import pytest

from loopmath import update
from loopmath.contracts import builders
from loopmath.engines.frontier import FrontierEngine
from loopmath.ingest import base
from loopmath.log import FolderLog

sys.path.insert(0, str(Path(__file__).parent))
from shell import Shell  # noqa: E402

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
TRUTH = builders.Truth(arms={"a": builders.Arm(0.4, base=True), "b": builders.Arm(0.8)}, tasks={"t1": 0.0, "t2": 0.1})


@pytest.fixture(autouse=True)
def machine(tmp_path, monkeypatch):
    """A machine with no agent on it, and no network."""
    (tmp_path / "bin").mkdir()
    (tmp_path / "machine" / ".claude").mkdir(parents=True)
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.setenv("HOME", str(tmp_path / "machine"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "machine" / ".claude"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "machine" / ".codex"))
    for name in ("LOOPMATH_HOME", "LOOPMATH_CACHE_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(update, "fetch", lambda timeout=0: pytest.fail("a test may not ask pypi.org"))
    yield tmp_path / "machine"
    base.use_home(None)


@pytest.fixture
def shell(tmp_path, capsys):
    return Shell(tmp_path / "home", capsys)


@pytest.fixture
def filled(shell):
    return fill(shell)


def fill(shell):
    """A root folder with one experiment and its runs."""
    built = builders.build_log(TRUTH, builders.Plan(id="exp-1", blocks=2))
    for data in built.files.values():
        shell.app.log.attach(data)
    assert shell.app.log.append(built.lines).ok
    return shell


# Doctor.


def test_doctor_checks_the_machine_the_log_and_the_store(shell):
    found = shell.json("self", "doctor")
    assert found["schema"] == "loopmath.doctor/1" and found["ok"] is True
    assert [c["name"] for c in found["checks"]] == ["logs", "agents", "store", "log", "cache", "prices", "skill"]
    said = {c["name"]: (c["status"], c["summary"]) for c in found["checks"]}
    assert said["agents"] == ("warn", "claude-code not found; codex not found")
    assert said["log"] == ("ok", "no lines yet") and said["cache"][0] == "ok"
    assert said["skill"] == ("warn", "not installed: run `loopmath self skill install`")
    text = shell("self", "doctor")
    assert text.startswith("loopmath ") and f"root folder {shell.home}" in text
    assert "ok    log     no lines yet" in text


def test_doctor_says_what_is_in_the_log_and_what_is_wrong_in_it(filled):
    said = {c["name"]: c for c in filled.json("self", "doctor")["checks"]}
    assert "1 experiment" in said["log"]["summary"] and said["log"]["status"] == "ok"
    assert "1 experiments from the log" in said["cache"]["summary"]
    file = next((filled.home / "log").glob("*.jsonl"))
    with file.open("a", encoding="utf-8") as out:
        out.write("{}\n")
    said = {c["name"]: c for c in filled.json("self", "doctor")["checks"]}
    assert said["log"]["status"] == "warn" and "1 problems, see `loopmath record check`" in said["log"]["summary"]
    assert len(said["log"]["detail"]["problems"]) == 1


def test_a_log_that_cannot_be_read_fails_the_check(tmp_path, capsys):
    class Unreadable(FolderLog):
        def snapshot(self):
            raise PermissionError(13, "Permission denied", "log/a.jsonl")

    shell = Shell(tmp_path / "home", capsys, log=Unreadable)
    found = shell.json("self", "doctor", code=1)
    said = {c["name"]: c for c in found["checks"]}
    assert found["ok"] is False and said["log"]["status"] == said["cache"]["status"] == "fail"
    assert said["log"]["summary"] == "it cannot be read: log/a.jsonl: Permission denied"


def test_doctor_on_an_empty_root_folder_makes_no_file(shell):
    shell.home.mkdir()
    said = {c["name"]: c for c in shell.json("self", "doctor")["checks"]}
    assert list(shell.home.iterdir()) == []
    assert said["cache"]["status"] == "ok" and "it is not made yet" in said["cache"]["summary"]


def all_of(folder):
    """Every file and folder under a folder, and when it was last changed."""
    return {p: p.lstat().st_mtime_ns for p in (folder, *folder.rglob("*"))}


def a_session(machine):
    """A log of an agent's session on that machine."""
    session = machine / ".claude" / "projects" / "-repo" / "s1.jsonl"
    session.parent.mkdir(parents=True)
    session.write_bytes((FIXTURES / "claude_code_sidechain.jsonl").read_bytes())


def test_doctor_does_not_write_the_store(filled, machine):
    a_session(machine)
    before = all_of(filled.home)
    filled("self", "doctor")
    assert all_of(filled.home) == before
    filled("describe")
    said = {c["name"]: c for c in filled.json("self", "doctor")["checks"]}
    assert said["cache"]["status"] == "ok" and "it is not made yet" not in said["cache"]["summary"]


@pytest.mark.parametrize("there", ["nothing", "a folder", "a cache"])
def test_doctor_reads_the_agents_logs_and_writes_nothing(shell, machine, tmp_path, there):
    a_session(machine)
    if there != "nothing":
        shell.home.mkdir()
    if there == "a cache":
        (shell.home / "cache").mkdir()
        (shell.home / "cache" / "parsed-v2.json").write_text("{}")
    before = all_of(tmp_path)
    found = shell.json("self", "doctor")
    assert all_of(tmp_path) == before and shell.home.exists() is (there != "nothing")
    said = {c["name"]: c for c in found["checks"]}
    assert said["logs"]["detail"]["roots"]["claude-code"]["recent_files"] == 1
    assert said["prices"]["detail"]["records"] >= 1 and said["prices"]["detail"]["cache_hits"] == 0
    assert found["ok"] is True and "cache" not in found
    assert "kept the cache" not in shell("self", "doctor")


def test_doctor_says_whether_a_root_folder_can_be_made(shell, tmp_path):
    from loopmath.skill.doctor import check_root

    home = shell.home

    def store(code=1):
        said = {c["name"]: (c["status"], c["summary"]) for c in shell.json("self", "doctor", code=code)["checks"]}
        return said["store"]

    assert store(0) == ("ok", f"{home} is not there yet and can be made")
    home.mkdir()
    assert store(0) == ("ok", f"{home} writable")
    home.chmod(0o500)
    assert store() == ("fail", f"{home} is not writable: Permission denied")
    home.chmod(0o700)
    home.rmdir()
    tmp_path.chmod(0o500)
    try:
        assert store() == ("fail", f"{home} is not writable: Permission denied")
    finally:
        tmp_path.chmod(0o700)
    (tmp_path / "file").write_text("x")
    (tmp_path / "link").symlink_to(tmp_path / "gone")
    assert check_root(tmp_path / "file" / "home")["summary"].endswith("home is not writable: Not a directory")
    assert check_root(tmp_path / "link")["summary"].endswith("link is not writable: No such file or directory")


@pytest.mark.parametrize("spoil, said", [
    (lambda store: store.write_text("x"), "a link or a file is where a folder of the store goes"),
    (lambda store: store.symlink_to(store.parent), "a link or a file is where a folder of the store goes"),
    (lambda store: (store.mkdir(), (store / "current").mkdir()), "a link or a folder is where a file of the store goes"),
    (lambda store: (store.mkdir(), (store / "lock").mkdir()), "a link or a folder is where a file of the store goes"),
    (lambda store: (store.mkdir(), (store / "answers").write_text("x")),
     "a link or a file is where a folder of the store goes"),
    (lambda store: store.mkdir(mode=0o500), "Permission denied")])
def test_a_store_that_cannot_be_used_fails_the_check(filled, spoil, said):
    store = filled.home / "store"
    spoil(store)
    found = filled.json("self", "doctor", code=1)
    check = {c["name"]: c for c in found["checks"]}["cache"]
    assert found["ok"] is False and check["status"] == "fail" and said in check["summary"]
    assert str(store) in check["summary"]


# Status.


def test_status_of_an_empty_root_folder(shell):
    found = shell.json("self", "status")
    assert found["schema"] == "loopmath.status/1" and found["home"] == str(shell.home)
    assert found["experiments"] == [] and found["store"]["runs"] == found["runs_of_no_experiment"] == 0
    assert found["update"] is None  # the check is off in tests
    assert found["prices"]["file"] is None and len(found["prices"]["sha256"]) == 64
    assert "log          no lines yet" in shell("self", "status")


def test_status_says_what_there_is(filled):
    found = filled.json("self", "status")
    [one] = found["experiments"]
    assert one["runs"] == one["scored"] == found["store"]["runs"] == found["log"]["lines"]["run"] == 8
    assert found["log"]["folders"] == [str(filled.home / "log")]
    assert found["size"]["files"] > 0 and found["size"]["bytes"] > 0
    text = filled("self", "status")
    assert "experiment   exp-1: 8 runs, 8 scored" in text


def test_status_shows_a_newer_loopmath(filled, monkeypatch):
    monkeypatch.delenv("LOOPMATH_NO_UPDATE_CHECK", raising=False)
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.setattr(update, "fetch", lambda timeout=0: "99.0.0")
    found = filled.json("self", "status")["update"]
    assert found["latest"] == "99.0.0" and found["available"] is True
    assert found["command"].endswith("&& loopmath self skill install")
    assert "update       loopmath 99.0.0 is out" in filled("self", "status")


# The root folder reaches the caches.


@pytest.mark.parametrize("command", [("self", "status"), ("self", "update")])
def test_home_reaches_the_caches(tmp_path, capsys, monkeypatch, command):
    monkeypatch.setattr(update, "fetch", lambda timeout=0: "0.0.1")
    shell = Shell(tmp_path / "home", capsys)
    other, seen, real = tmp_path / "other", [], base.use_home
    monkeypatch.setattr(base, "use_home", lambda path: (real(path), seen.append(base.cache_dir()))[1])
    shell(*command, "--home", other, "--json")
    assert other / "cache" in seen  # while the command ran. The entry point takes the folder back when it has ended
    assert base.cache_dir() != other / "cache"


# Settings.


def test_config_sets_gets_and_unsets(shell):
    assert "log.writer" in shell.json("self", "config")["unset"]
    assert shell("self", "config", "set", "log.writer", "5") == "log.writer = 5\n"
    assert shell.json("self", "config", "get", "log.writer")["value"] == "5"
    assert shell("self", "config", "get", "log.writer") == "5\n"
    assert shell.json("self", "config")["config"]["log"] == {"writer": "5"}
    assert shell("self", "config", "unset", "log.writer") == "log.writer removed; it now reads (not set)\n"
    done = shell.json("self", "config", "unset", "log.writer")
    assert done["removed"] is False and "nothing to remove" in shell("self", "config", "unset", "log.writer")
    assert "# not set (loopmath self config set KEY VALUE sets one" in shell("self", "config")


def test_the_log_is_where_the_settings_say(tmp_path, shell):
    shell("self", "config", "set", "log.folders", f"{tmp_path / 'one'},{tmp_path / 'two'}")
    assert shell.json("self", "config", "get", "log.folders")["value"] == [str(tmp_path / "one"), str(tmp_path / "two")]
    shell("self", "config", "set", "log.writer", "office")
    other = Shell(shell.home, shell.capsys)
    found = other.json("self", "status")["log"]
    assert found["folders"] == [str(tmp_path / "one"), str(tmp_path / "two")] and found["writer"] == "office"
    assert "also read: " + str(tmp_path / "two") in other("self", "status")


@pytest.mark.parametrize("key, value, code, said", [
    ("nope", "1", 2, "'nope' is not a key loopmath reads"),
    ("log.nope", "1", 2, "known under log: log.folders, log.writer"),
    ("log.folders", "[1]", 1, "log.folders takes a list of folders"),
    ("log.folders", "3", 1, "log.folders takes a list of folders"),
    ("log.writer", " ", 1, "log.writer takes a name"),
    ("budget.usd", "lots", 1, "budget.usd takes a number")])
def test_a_bad_setting_is_refused(shell, key, value, code, said):
    shell("self", "config", "set", key, value, code=code)
    assert said in shell.said.err and not (shell.home / "config.toml").exists()


@pytest.mark.parametrize("key, value, said", [
    ("log", '{"writer":7}', "log.writer takes a name"), ("log", '{"writer":" "}', "log.writer takes a name"),
    ("log", '{"writer":null}', "log.writer takes a name"), ("log", "7", "log takes a table"),
    ("log", "office", "log takes a table"), ("log", "[]", "log takes a table"),
    ("log", '{"folders":"x"}', "log.folders takes a list of folders"),
    ("log", '{"folders":[""]}', "log.folders takes a list of folders"),
    ("log", '{"folders":[3]}', "log.folders takes a list of folders"),
    ("log", '{"folders":["~no-user-of-that-name/x"]}', "log.folders takes a list of folders"),
    ("log.folders", '["~no-user-of-that-name/x"]', "log.folders takes a list of folders")])
def test_a_setting_of_the_log_with_which_no_command_would_start_is_refused(shell, key, value, said):
    shell("self", "config", "set", "log.writer", "office")
    shell("self", "config", "set", key, value, code=1)
    assert said in shell.said.err
    assert shell.json("self", "config", "get", "log.writer")["value"] == "office"
    shell("self", "config", "unset", "log")
    assert shell.json("self", "config", "get", "log.writer")["set"] is False


def test_the_whole_table_of_the_log_can_be_set_and_taken_out(shell):
    shell("self", "config", "set", "log", '{"writer":"office","folders":["one"]}')
    assert shell.json("self", "config", "get", "log")["value"] == {"writer": "office", "folders": ["one"]}
    shell("self", "config", "set", "log", "null")
    assert shell.json("self", "config", "get", "log")["set"] is False


def test_a_setting_that_is_not_read_can_be_taken_out(shell):
    shell.home.mkdir()
    (shell.home / "config.toml").write_text("nope = 1\n")
    assert "is not a key loopmath reads" in (shell("self", "config", "get", "nope"), shell.said.err)[1]
    assert shell("self", "config", "set", "nope", "null") == "nope removed\n"
    assert "nope" not in (shell.home / "config.toml").read_text()


# Update.


def test_update_says_how_to_upgrade_and_never_does(shell, monkeypatch):
    monkeypatch.setattr(update, "fetch", lambda timeout=0: "99.0.0")
    found = shell.json("self", "update", "--refresh")
    assert found["ok"] is True and found["available"] is True and found["then"] == "loopmath self skill install"
    assert "then: loopmath self skill install" in shell("self", "update")
    assert shell.app.home == shell.home


def test_update_that_cannot_ask_fails(shell, monkeypatch):
    def down(timeout=0):
        raise OSError("no route")

    monkeypatch.setattr(update, "fetch", down)
    assert shell.json("self", "update", code=1)["error"] == "OSError: no route"
    shell("self", "update", code=1)
    assert "`loopmath self update --refresh` asks again" in shell.said.err


def test_the_notice_after_a_command_is_not_said_after_update(monkeypatch, capsys):
    monkeypatch.delenv("LOOPMATH_NO_UPDATE_CHECK", raising=False)
    monkeypatch.delenv("CI", raising=False)
    asked = []
    monkeypatch.setattr(update, "check", lambda **kw: asked.append(1) or {"latest": "99.0.0"})

    class Terminal:
        said = ""

        def isatty(self):
            return True

        def write(self, text):
            self.said += text

    update.after_command(["self", "update"], Terminal())
    assert asked == []
    out = Terminal()
    update.after_command(["self", "status"], out, then="loopmath self skill install")
    assert asked == [1] and out.said.strip().endswith("then loopmath self skill install")


# The skill.


def test_the_skill_is_installed_shown_and_taken_away(shell, machine):
    assert shell("self", "skill") == "not installed: run `loopmath self skill install`\n"
    done = shell.json("self", "skill", "install", "--target", "claude-code")
    place = Path(done["results"][0]["skills"][0]["path"])
    assert done["schema"] == "loopmath.skill/3" and place.is_file() and machine in place.parents
    assert shell("self", "skill", "show") == place.read_text() == shell.json("self", "skill", "show")["text"]
    assert shell("self", "skill", "--json") and shell.json("self", "skill")["results"]
    assert "unchanged" in shell("self", "skill", "install", "--target", "claude-code")
    assert "removed" in shell("self", "skill", "uninstall", "--target", "claude-code")
    assert "nothing to remove" in shell("self", "skill", "uninstall", "--target", "claude-code")
    assert not place.exists()


def test_a_dry_run_writes_nothing(shell, machine):
    said = shell("self", "skill", "install", "--target", "claude-code", "--dry-run")
    assert said.startswith("dry run: nothing written. loopmath self skill install")
    assert not (machine / ".claude" / "skills").exists()


def test_a_project_folder_is_for_the_project_scope(shell, tmp_path):
    shell("self", "skill", "install", "--dir", tmp_path, code=1)
    assert "--scope project" in shell.said.err
    shell("self", "skill", "install", "--target", "claude-code", "--scope", "project", "--dir", tmp_path)
    assert (tmp_path / ".claude" / "skills" / "loopmath" / "SKILL.md").is_file()


# Refit.


def test_refit_shows_the_belief_of_each_experiment(filled):
    found = filled.json("self", "refit")
    [one] = found["experiments"]
    assert found["full"] is False and one["fit"] == "quick" and one["runs"] > 0 and "why" not in one
    said = {c["name"]: c["quality"]["mean"] for c in filled.json("describe", "--experiment", one["experiment"])[
        "candidates"]}
    assert one["quality"] == pytest.approx(said)
    assert f"{one['experiment']}: quick fit of {one['runs']} runs by" in filled("self", "refit")


def test_an_engine_with_no_full_fit_says_so(tmp_path, capsys):
    class Quick(FrontierEngine):
        refit = None  # the engine has a full fit since lane engine-parts; this one has none

    quick = fill(Shell(tmp_path / "home", capsys, engine=Quick))
    [one] = quick.json("self", "refit", "--full")["experiments"]
    assert one["fit"] == "quick" and "has no full fit" in one["why"]
    assert "has no full fit" in quick("self", "refit", "--full")


def test_the_full_fit_of_the_engine_is_shown_beside_its_quick_one(filled):
    """The engine of the application, with the full fit that lane engine-parts built."""
    [one] = filled.json("self", "refit", "--full")["experiments"]
    assert one["fit"] == "full" and "why" not in one and set(one["quick_quality"]) == set(one["quality"])
    assert all(0 <= mean <= 1 for mean in one["quality"].values())
    assert "full fit of" in filled("self", "refit", "--full")
    assert filled.json("self", "refit")["experiments"][0]["fit"] == "quick"  # asked again with no --full


def test_the_full_fit_is_shown_beside_the_quick_one(tmp_path, capsys):
    class Full(FrontierEngine):
        def refit(self):
            self.fit_kind, self.moved = "full", True

        def q(self, keys, tasks=None):
            return super().q(keys, tasks) + (0.01 if getattr(self, "moved", False) else 0)

    shell = Shell(tmp_path / "home", capsys, engine=Full)
    fill(shell)
    [one] = shell.json("self", "refit", "--full", "--experiment", "exp-1")["experiments"]
    assert one["fit"] == "full"
    for name, mean in one["quality"].items():
        assert mean == pytest.approx(one["quick_quality"][name] + 0.01)
    assert "full fit of" in shell("self", "refit", "--full")


def test_refit_with_nothing_to_fit(shell):
    assert shell("self", "refit") == "the log has no experiment, so there is nothing to fit\n"
    shell("self", "refit", "--experiment", "none", code=2)


# Prices.


def test_prices_checks_the_table(shell, tmp_path):
    found = shell.json("self", "prices")
    assert found["schema"] == "loopmath.prices/1" and found["ok"] is True
    assert "price table is valid" in shell("self", "prices")
    bad = tmp_path / "prices.toml"
    bad.write_text("as_of = 2026-01-01\n[models.x]\ninput = -1.0\n")
    assert shell.json("self", "prices", "--file", bad, code=1)["errors"]
    assert "price table is INVALID" in shell("self", "prices", "--file", bad, code=1)
