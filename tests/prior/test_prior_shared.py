"""`prior import`, `remove` and `export`: shared priors come in and go out by lines of the log."""

import copy
import gzip
import json
import shutil

import pytest
from prior_shell import Shell, a_share

from loopmath.contracts import builders, pipeline, prices, testing
from loopmath.prior import Priors, source
from loopmath.share import export, import_


def written(shell, held, name="share.json"):
    return export.write_share(held, shell.folder / name)


def imported(shell, held, name="share.json"):
    return shell.json("prior", "import", written(shell, held, name))


def active(shell):
    pipeline.refresh(shell.app)
    return shell.app.prior_source.shared()


# Import.


@pytest.mark.parametrize("name", ["share.json", "share.loopmath"])
def test_import_writes_one_line_with_the_file_attached(shell, docs, name):
    held = a_share(docs)
    path = written(shell, held, name)
    done = shell.json("prior", "import", path)
    (line,), (one,) = shell.lines, active(shell)
    assert done == {"schema": "loopmath.prior_import/1", "line": line["id"], "written": True, "runs": len(docs),
                    "source": "shared:" + held["org_hash"], "sha256": line["document"]["sha256"],
                    "created_at": held["created_at"]}
    assert (line["event"], line["experiment"]) == ("prior_import", None)
    assert shell.app.log.attached(line["document"]["sha256"]) == path.read_bytes()  # the file as it came
    assert (one.line, one.source, one.runs) == (done["line"], done["source"], done["runs"])


def test_the_file_is_not_needed_after_it(shell, docs):
    path = written(shell, a_share(docs))
    shell.json("prior", "import", path)
    path.rename(shell.folder / "away")
    assert len(active(shell)) == 1 and len(shell.app.prior_source.documents()) == len(docs)


def test_importing_twice_writes_once(shell, docs):
    first, again = imported(shell, a_share(docs)), imported(shell, a_share(docs))
    assert first["written"] and not again["written"] and again["line"] == first["line"] and len(shell.lines) == 1
    assert "imported already" in shell("prior", "import", shell.folder / "share.json")


def test_a_later_share_of_the_same_organization_holds_beside_it(shell, docs):
    later = copy.deepcopy(docs)
    later[0]["attempts"][0]["cost"]["usd"] = 9.0
    imported(shell, a_share(docs))
    imported(shell, a_share(later, hours=1))
    assert len(active(shell)) == 2 and len(shell.app.prior_source.documents()) == len(docs)
    assert sum(a["cost"]["usd"] == 9.0 for _, d in shell.app.prior_source.documents() for a in d["attempts"]) == 1


def spoiled(held, how):
    held = copy.deepcopy(held)
    how(held)
    return held


@pytest.mark.parametrize("how", [
    lambda s: s.update(schema="loopmath.share/9"), lambda s: s.pop("org_hash"), lambda s: s.update(runs="none"),
    lambda s: s["runs"][0]["run"].update(title="SECRET title"), lambda s: s["runs"][0].update(notes=["SECRET"]),
    lambda s: s["runs"][0]["attempts"][0].update(command="rm SECRET"), lambda s: s["runs"].append(3)])
def test_a_file_that_is_no_share_is_refused_and_not_quoted(make_shell, docs, how):
    shell = make_shell(log="real", store="real")
    path = written(shell, spoiled(a_share(docs), how))
    said = shell.json("prior", "import", path, code=1)["error"]
    assert "is no shared prior" in said and "SECRET" not in said and shell.lines == []
    docs_dir = shell.app.home / "log" / "docs"
    assert not docs_dir.exists() or not any(docs_dir.iterdir())


@pytest.mark.parametrize("data", [b"", b"{}", b"[1]", b"not json", b"\xff\xfe", b"[" * 200_000,
                                  gzip.compress(b"nothing")[:-4], gzip.compress(b"{}")])
def test_any_bytes_are_refused_in_words(shell, data):
    path = shell.folder / "odd"
    path.write_bytes(data)
    assert "is no shared prior" in shell.json("prior", "import", path, code=1)["error"] and shell.lines == []


def test_a_file_that_is_not_there(shell):
    assert "there is no file" in shell.json("prior", "import", "nothing.json", code=2)["error"]


def test_our_own_runs_are_not_imported(shell):
    testing.play(shell.app, testing.a_truth(), builders.Plan())
    out = shell.folder / "mine.json"
    shell.json("prior", "export", "--out", out)
    assert "in the log already" in shell.json("prior", "import", out, code=1)["error"]
    assert active(shell) == []


def test_our_own_runs_are_not_imported_when_the_organization_is_set_later(shell):
    """The ids of runs are hashed with a salt that stays, so a file is known as ours whatever its organization is."""
    testing.play(shell.app, testing.a_truth(), builders.Plan())
    first = shell.folder / "first.json"
    shell.json("prior", "export", "--out", first)
    (shell.app.home / "config.toml").write_text('org = "one"\n')
    assert "in the log already" in shell.json("prior", "import", first, code=1)["error"] and active(shell) == []
    second = shell.folder / "second.json"
    shell.json("prior", "export", "--out", second)
    (shell.app.home / "config.toml").write_text('org = "two"\n')
    assert "in the log already" in shell.json("prior", "import", second, code=1)["error"]
    assert shell.lines == [] and shell.app.prior_source.documents() == []


def test_part_of_our_own_runs_is_ours(shell):
    """A file that mixes our runs with others' would count ours twice."""
    testing.play(shell.app, testing.a_truth(), builders.Plan())
    path = shell.folder / "mine.json"
    shell.json("prior", "export", "--out", path)
    held = json.loads(path.read_text())
    held["org_hash"], held["runs"] = "0" * 16, held["runs"][:1]
    assert "in the log already" in shell.json("prior", "import", written(shell, held), code=1)["error"]


def test_the_runs_of_another_are_not_ours(shell, docs):
    testing.play(shell.app, testing.a_truth(), builders.Plan())
    shell.json("prior", "export", "--out", shell.folder / "mine.json")
    assert imported(shell, a_share(docs, b"b" * 32))["written"]  # the same run ids, another salt
    assert len(active(shell)) == 1


def test_before_the_first_export_there_is_no_own_organization(shell, docs):
    imported(shell, a_share(docs))
    assert not export.salt_path(shell.app.home).exists()


def inconsistent(held):
    """A share whose first run has a configuration id that is not the hash of its contents."""
    held = copy.deepcopy(held)
    held["runs"][0]["run"]["configuration"]["id"] = "cfg_" + "0" * 12
    assert import_.check_share(held) == [] and import_.ocp_problems(held)
    return held


def test_a_share_with_an_inconsistent_run_is_refused(shell, docs):
    said = shell.json("prior", "import", written(shell, inconsistent(a_share(docs))), code=1)["error"]
    assert "OCP rule E190" in said and shell.lines == []


def test_a_share_with_an_inconsistent_run_that_is_attached_is_not_read(make_shell, docs):
    """What the command refuses, a line from elsewhere must not bring in."""
    shell = make_shell(log="real", store="real")
    sha = shell.app.log.attach(json.dumps(inconsistent(a_share(docs))).encode())
    line = {"schema": "loopmath.log/0.1", "kind": "experiment", "event": "prior_import", "experiment": None,
            "id": "p-1", "document": {"sha256": sha}, "at": "2026-11-02T00:00:00+00:00"}
    assert shell.app.log.append([line]).ok
    (one,) = active(shell)
    assert "OCP rule E190" in one.problem and one.runs == 0 and shell.app.prior_source.documents() == []
    held = shell.json("prior", "show")["shared"]
    assert "OCP rule E190" in held[0]["problem"]


@pytest.mark.parametrize("member", ["created_at", "shared_at"])
@pytest.mark.parametrize("when", ["2026-02-30T12:00:00+00:00", "2026-13-01T12:00:00+00:00", "2026-11-05T25:00:00Z",
                                  "2026-11-05T12:60:00+00:00", "2026-11-05T12:00:00+99:00", "0000-11-05T12:00:00Z",
                                  "2026-11-05T14:30:00+01:60", "2026-11-05T14:30:00-01:99", "2026-11-05T14:30:00+00:75"])
def test_a_date_that_is_none_is_refused(shell, docs, member, when):
    """The form of a time is not a time. What orders the runs must be able to read it."""
    held = a_share(docs)
    if member == "created_at":
        held["created_at"] = when
    else:
        held["runs"][0]["run"]["ext"][import_.EXT_KEY]["shared_at"] = when
    assert import_.check_share(held) and "is no shared prior" in shell.json(
        "prior", "import", written(shell, held), code=1)["error"]
    assert shell.lines == []


@pytest.mark.parametrize("member", ["created_at", "shared_at"])
def test_a_date_that_is_none_in_an_attached_share_is_not_read(make_shell, docs, member):
    shell = make_shell(log="real", store="real")
    held = a_share(docs[:1])
    if member == "created_at":
        held["created_at"] = "2026-02-30T12:00:00+00:00"
    else:
        held["runs"][0]["run"]["ext"][import_.EXT_KEY]["shared_at"] = "2026-02-30T12:00:00+00:00"
    sha = shell.app.log.attach(json.dumps(held).encode())
    line = {"schema": "loopmath.log/0.1", "kind": "experiment", "event": "prior_import", "experiment": None,
            "id": "p-1", "document": {"sha256": sha}, "at": "2026-11-02T00:00:00+00:00"}
    assert shell.app.log.append([line]).ok
    (one,) = active(shell)
    assert one.problem and one.runs == 0 and shell.app.prior_source.documents() == []


@pytest.mark.parametrize("when", ["2026-11-05T12:00:00Z", "2026-11-05T12:00:00.5+05:30", "0001-01-01T00:00:00+23:59",
                                  "9999-12-31T23:59:59-23:59"])
def test_a_date_that_is_one_is_taken(shell, docs, when):
    first = a_share(docs)
    held = copy.deepcopy(first)
    held["created_at"] = when
    assert imported(shell, held, "a.json")["written"] and imported(shell, first, "b.json")["written"]
    assert len(shell.app.prior_source.documents()) == len(docs)


def test_an_offset_that_is_none_cannot_replace_an_outcome(shell, docs):
    """The same run, once passed and once failed, the second under a time zone that does not exist."""
    first = a_share(docs[:1])
    first["created_at"] = "2026-11-05T12:00:00Z"
    outcome = first["runs"][0]["run"]["ext"][import_.EXT_KEY]["outcome"]
    outcome.update(z=1.0, q=0.9, tier="verified")
    second = copy.deepcopy(first)
    second["created_at"] = "2026-11-05T14:30:00+01:60"
    second["runs"][0]["run"]["ext"][import_.EXT_KEY]["outcome"].update(z=0.0)
    imported(shell, first, "a.json")
    assert "is no shared prior" in shell.json("prior", "import", written(shell, second, "b.json"), code=1)["error"]
    (doc,) = [d for _, d in shell.app.prior_source.documents()]
    assert doc["run"]["ext"][import_.EXT_KEY]["outcome"]["z"] == 1.0


def joined(one, two, own_first=True):
    """The shell of the first home that reads the log of the second too."""
    both = copy.copy(one)
    logs = [one.app.home / "log", two.app.home / "log"]
    both.app = one.app.at(logs=logs if own_first else logs[::-1])
    return both


def exporting(capsys, folder, name):
    """A home that has run something and has exported it, and the file."""
    shell = Shell(capsys, folder, name, log="real", store="real")
    testing.play(shell.app, testing.a_truth(), builders.Plan())
    path = folder / f"{name}.json"
    shell.json("prior", "export", "--out", path)
    return shell, path


@pytest.mark.parametrize("own_first", [True, False])
def test_joining_logs_does_not_make_our_own_runs_active(tmp_path, capsys, own_first):
    """Another home imported what this one exported. Read together, its line must not give our runs a second time."""
    one, path = exporting(capsys, tmp_path, "one")
    (one.app.home / "config.toml").write_text('org = "renamed"\n')
    two = Shell(capsys, tmp_path, "two", log="real", store="real")
    assert two.json("prior", "import", path)["written"]  # in a home that does not have our salt nothing can tell
    assert len(two.app.prior_source.documents()) == len(one.app.store.runs(None)) > 0
    both = joined(one, two, own_first)
    for shell in (both, joined(Shell(capsys, tmp_path, "one", log="real", store="real"), two, own_first)):
        (held,) = active(shell)
        assert held.problem and held.runs == 0 and shell.app.prior_source.documents() == []
        assert "in the log already" in held.problem
        (shown,) = shell.json("prior", "show")["shared"]
        assert shown["problem"] == held.problem and "not used" in shell("prior", "show")
    both.app.store.rebuild(both.app.log, prices.load(both.app.prices))
    assert both.app.prior_source.documents() == []


@pytest.mark.parametrize("own_first", [True, False])
def test_the_runs_of_the_other_log_are_not_shared_with_us_too(tmp_path, capsys, own_first):
    """We imported what the other home exported. Read with its log, its runs are in the log and are not shared too."""
    one = Shell(capsys, tmp_path, "one", log="real", store="real")
    two, path = exporting(capsys, tmp_path, "two")
    assert one.json("prior", "import", path)["written"] and one.app.prior_source.documents()
    both = joined(one, two, own_first)
    assert active(both)[0].problem and both.app.prior_source.documents() == []
    assert both.json("prior", "show")["shared"][0]["problem"]
    assert one.app.prior_source.documents()  # alone, they are


def test_two_homes_that_each_imported_the_other_have_nothing_shared_when_joined(tmp_path, capsys):
    one, of_one = exporting(capsys, tmp_path, "one")
    two, of_two = exporting(capsys, tmp_path, "two")
    assert one.json("prior", "import", of_two)["written"] and two.json("prior", "import", of_one)["written"]
    for home in (one.app.home, two.app.home):
        (home / "config.toml").write_text('org = "renamed"\n')  # so each is known by its runs alone
    for own_first in (True, False):
        both = joined(one, two, own_first)
        assert [bool(x.problem) for x in both.app.prior_source.shared()] == [True, True]
        assert both.app.prior_source.documents() == []


def test_the_listing_is_what_the_application_uses_for_a_log_kept_elsewhere(tmp_path, capsys):
    """The application makes the source with the log and the root folder, so our runs are known also where the log is
    not in the root folder. What is listed says what the engine gets. A source that is made with the log alone finds no
    salt above such a log."""
    one, path = exporting(capsys, tmp_path, "one")
    (one.app.home / "config.toml").write_text('org = "renamed"\n')
    two = Shell(capsys, tmp_path, "two", log="real", store="real")
    two.json("prior", "import", path)
    shutil.copytree(one.app.home / "log", tmp_path / "team" / "log")
    both = copy.copy(one)
    both.app = one.app.at(logs=[tmp_path / "team" / "log", two.app.home / "log"])
    (shown,) = both.json("prior", "show")["shared"]
    assert shown["runs"] == len(both.app.prior_source.documents()) == 0 and shown["problem"]
    assert Priors(both.app.log, one.app.home).documents() == [] and Priors(both.app.log).documents()


def test_a_salt_that_comes_later_is_seen(tmp_path, capsys):
    """One application reads the log for long. What it exports in the middle is known from then on."""
    one = Shell(capsys, tmp_path, "one", log="real", store="real")
    testing.play(one.app, testing.a_truth(), builders.Plan())
    two = Shell(capsys, tmp_path, "two", log="real", store="real")
    two.define()
    both = joined(one, two)
    early = Priors(both.app.log)  # before there is a salt, and it is used after there is one
    assert source.homes_of(both.app.log) == [] and early.documents() == []
    path = tmp_path / "one.json"
    one.json("prior", "export", "--out", path)
    (one.app.home / "config.toml").write_text('org = "renamed"\n')
    assert two.json("prior", "import", path)["written"]
    assert source.homes_of(both.app.log) == [one.app.home] and early.documents() == [] and early.shared()[0].problem


def test_the_ids_of_our_runs_are_those_of_their_documents(tmp_path, capsys):
    """What a salt makes of an id is compared, so an id that is not known by the log would not be found."""
    shell, _ = exporting(capsys, tmp_path, "one")
    ids = {x for line in shell.app.log.read(("run",)) for x in source.run_ids(line)}
    assert {doc["run"]["id"] for doc in shell.app.store.runs(None)} <= ids
    attached = {"kind": "run", "id": "run_a", "document": {"sha256": "a" * 64}, "experiment": None}
    assert "run_a" in source.run_ids(attached)


def test_the_document_reader_and_the_listing_use_the_same_choice(tmp_path, capsys, docs):
    """A share of others stays, whatever this home exported."""
    one, path = exporting(capsys, tmp_path, "one")
    two = Shell(capsys, tmp_path, "two", log="real", store="real")
    two.json("prior", "import", path)
    two.json("prior", "import", written(two, a_share(docs, b"b" * 32), "other.json"))
    both = joined(one, two)
    used = [s for s in active(both) if not s.problem]
    assert len(used) == 1 and used[0].runs == len(docs)
    assert len(both.app.prior_source.documents()) == len(docs)


def test_a_home_that_never_exported_reads_as_before(tmp_path, capsys, docs):
    """Without a salt nothing can be known as ours, so every file is used, and reading makes no salt."""
    one = Shell(capsys, tmp_path, "one", log="real", store="real")
    one.define()
    testing.play(one.app, testing.a_truth(), builders.Plan())
    held = a_share(docs)
    sha = one.app.log.attach(export.dumps(held).encode())
    line = {"schema": "loopmath.log/0.1", "kind": "experiment", "event": "prior_import", "experiment": None,
            "id": "p-1", "document": {"sha256": sha}, "at": "2026-11-02T00:00:00+00:00"}
    assert one.app.log.append([line]).ok
    (got,) = active(one)
    assert (got.line, got.at, got.experiment, got.sha256, got.source, got.created_at, got.runs, got.problem) == (
        "p-1", "2026-11-02T00:00:00+00:00", None, sha, "shared:" + held["org_hash"], held["created_at"], len(docs), None)
    assert one.json("prior", "show")["shared"] == [{"line": "p-1", "at": "2026-11-02T00:00:00+00:00", "experiment": None,
                                                    "sha256": sha, "source": "shared:" + held["org_hash"],
                                                    "created_at": held["created_at"], "runs": len(docs),
                                                    "problem": None}]
    assert [s for s, _ in one.app.prior_source.documents()] == ["shared:" + held["org_hash"]] * len(docs)
    assert not export.salt_path(one.app.home).exists()


# Remove.


def test_remove_takes_a_shared_prior_out(shell, docs):
    ident = imported(shell, a_share(docs))["line"]
    done = shell.json("prior", "remove", ident)
    line = shell.lines[-1]
    assert done == {"schema": "loopmath.prior_remove/1", "removed": [ident], "lines": [line["id"]], "already": []}
    assert (line["event"], line["target"], line["experiment"]) == ("prior_remove", ident, None)
    assert active(shell) == [] and shell.app.prior_source.documents() == []


def test_remove_takes_a_statement_out(defined):
    ident = defined.state()["statement"]["line"]
    assert defined("prior", "remove", ident) == f"{ident} removed\n"
    assert defined.statements == [] and defined.lines[-1]["experiment"] == "exp-1"


@pytest.mark.parametrize("name", ["shared:{}", "{}"])
def test_remove_takes_out_all_of_an_organization(shell, docs, name):
    held = a_share(docs)
    first, second = imported(shell, a_share(docs[:3])), imported(shell, a_share(docs, hours=1))
    other = imported(shell, a_share(docs, b"b" * 32))
    done = shell.json("prior", "remove", name.format(held["org_hash"]))
    assert set(done["removed"]) == {first["line"], second["line"]} and len(done["lines"]) == 2
    assert [s.line for s in active(shell)] == [other["line"]]


def test_removing_twice_writes_once(shell, docs):
    held = a_share(docs)
    ident = imported(shell, held)["line"]
    shell.json("prior", "remove", ident)
    for name in (ident, "shared:" + held["org_hash"]):
        assert shell.json("prior", "remove", name) == {"schema": "loopmath.prior_remove/1", "removed": [], "lines": [],
                                                      "already": [ident]}
    assert len(shell.lines) == 2 and "removed already" in shell("prior", "remove", ident)


def test_what_was_removed_can_come_in_again(shell, docs):
    first = imported(shell, a_share(docs))
    shell.json("prior", "remove", first["line"])
    again = imported(shell, a_share(docs))
    assert again["written"] and again["line"] != first["line"] and len(active(shell)) == 1


def test_removing_what_is_not_there_names_what_is(defined):
    ident = defined.state()["statement"]["line"]
    said = defined.json("prior", "remove", ident[:-1], code=2)
    assert "there is no prior" in said["error"] and ident in json.dumps(said) and len(defined.lines) == 1


def test_a_run_is_no_prior(defined):
    (define,) = [x for x in defined.app.log.read(("experiment",)) if x["event"] == "define"]
    assert "there is no prior" in defined.json("prior", "remove", define["id"], code=2)["error"]


def test_a_line_dated_after_now_cannot_be_removed_yet(defined):
    line = {"schema": "loopmath.log/0.1", "kind": "experiment", "event": "prior", "experiment": "exp-1", "id": "p-1",
            "at": "2090-01-01T00:00:00+00:00", "statement": {"about": "quality", "candidate": "new", "value": 0.5,
                                                             "sd": 0.1}}
    assert defined.app.log.append([line]).ok
    said = defined.json("prior", "remove", "p-1", code=1)
    assert "has a time after now" in said["error"] and len(defined.lines) == 1


# Export.


def test_export_writes_what_another_can_import(shell, tmp_path, capsys):
    testing.play(shell.app, testing.a_truth(), builders.Plan())
    runs = list(shell.app.store.runs(None))
    out = tmp_path / "ours.loopmath"
    done = shell.json("prior", "export", "--out", out)
    assert (done["schema"], done["out"], done["runs"], done["left_out"]) == ("loopmath.prior_export/1", str(out),
                                                                           len(runs), {})
    other = Shell(capsys, tmp_path, "other")
    got = other.json("prior", "import", out)
    assert (got["source"], got["runs"]) == (done["source"], len(runs))
    assert len(other.app.prior_source.documents()) == len(runs)
    assert other.json("prior", "show")["shared"][0]["source"] == done["source"]


def test_preview_is_what_the_file_would_hold_and_writes_nothing(shell, tmp_path):
    testing.play(shell.app, testing.a_truth(), builders.Plan())
    held = json.loads(shell("prior", "export", "--preview"))
    out = tmp_path / "ours.json"
    shell("prior", "export", "--out", out)
    filed = json.loads(out.read_text())
    assert {**held, "created_at": 0} == {**filed, "created_at": 0} and import_.check_share(held) == []
    assert len(held["runs"]) == len(list(shell.app.store.runs(None)))


def test_nothing_of_the_text_leaves(shell):
    plan = builders.Plan()
    testing.play(shell.app, testing.a_truth(), plan)
    text = shell("prior", "export", "--preview")
    runs = list(shell.app.store.runs(None))
    assert runs and str(shell.folder) not in text
    for doc in runs:
        assert doc["run"]["id"] not in text and f'"{doc["run"]["task"]["id"]}"' not in text


def test_an_import_is_not_exported_again(shell, docs):
    testing.play(shell.app, testing.a_truth(), builders.Plan())
    before = json.loads(shell("prior", "export", "--preview"))["runs"]
    imported(shell, a_share(docs))
    assert json.loads(shell("prior", "export", "--preview"))["runs"] == before


def test_since_leaves_out_what_is_before(shell, tmp_path):
    testing.play(shell.app, testing.a_truth(), builders.Plan())
    done = shell.json("prior", "export", "--out", tmp_path / "out.json", "--since", "2090-01-01")
    assert done["runs"] == 0 and sum(done["left_out"].values()) == len(list(shell.app.store.runs(None)))
    assert "left out" in shell("prior", "export", "--out", tmp_path / "out.json", "--since", "2090-01-01")
    for text, code in (("12m", 2), ("soon", 1)):
        assert "--since" in shell.json("prior", "export", "--preview", "--since", text, code=code)["error"]


def test_a_mistyped_folder_gets_no_salt(shell, tmp_path):
    home = tmp_path / "typo"
    shell.app.home = home
    assert "there is no root folder" in shell.json("prior", "export", "--preview", code=2)["error"]
    assert not home.exists()


def verified_pass(docs):
    """A run whose outcome is a verified pass."""
    doc = copy.deepcopy(docs[0])
    run = doc["run"]
    run["acceptance_rule"] = {"definition": "the tests pass", "name": "tests", "requires": ["tests"]}
    run["signals"] = [{"id": "s_1", "kind": "verdict", "name": "tests", "value": "pass", "tier": "verified",
                       "observed_at": "2026-11-01T00:03:00+00:00", "source": {"kind": "ci", "ref": "j1"}}]
    return doc


@pytest.mark.parametrize("config, q", [(None, 0.98), ("[outcome.q]\nverified = 0.9\n", 0.9)])
def test_export_carries_the_configured_confidence(shell, docs, monkeypatch, config, q):
    """The confidence of a verified outcome is what the config says, as for every reader of a run."""
    testing.play(shell.app, testing.a_truth(), builders.Plan())
    if config is not None:
        (shell.app.home / "config.toml").write_text(config)
    monkeypatch.setattr(shell.app.store, "runs", lambda experiment=None: [verified_pass(docs)])
    out = json.loads(shell("prior", "export", "--preview"))
    (one,) = out["runs"]
    assert one["run"]["ext"][import_.EXT_KEY]["outcome"] == {"z": 1.0, "q": q, "tier": "verified"}


def test_export_says_when_the_config_cannot_be_read(shell):
    testing.play(shell.app, testing.a_truth(), builders.Plan())
    (shell.app.home / "config.toml").write_text("outcome = [\n")
    shell("prior", "export", "--preview", code=1)


def test_the_two_ways_out_exclude_each_other(shell, tmp_path):
    shell("prior", "export", code=2)
    shell("prior", "export", "--preview", "--out", tmp_path / "x", code=2)


# Both, as a set.


def test_any_order_of_changes_is_the_same_after_a_rebuild(tmp_path, capsys, docs):
    """Imports, removals and imports again, on the real log and store: a rebuild reads the same active set from the
    log alone."""
    shell = Shell(capsys, tmp_path, log="real", store="real")
    shell.define()
    shares = [a_share(docs[n:n + 3], bytes([n + 1]) * 32, n) for n in range(4)]
    idents = [imported(shell, held, f"s{n}.json")["line"] for n, held in enumerate(shares)]
    shell.json("prior", "remove", idents[1])
    shell.json("prior", "remove", "shared:" + shares[2]["org_hash"])
    idents.append(imported(shell, shares[1], "s1.json")["line"])
    shell.json("prior", "remove", shell.state()["statement"]["line"])
    shell.state("quality", "old", 0.4, 0.2)

    def seen(one):
        found = one.found
        source = one.app.prior_source
        return source.shared(found), source.documents(found), source.statements(found), source.shared()

    before = seen(shell)
    assert {s.line for s in before[0]} == {idents[0], idents[3], idents[4]} and len(before[2]) == 1
    shell.app.store.rebuild(shell.app.log, prices.load(shell.app.prices))
    again = Shell(capsys, tmp_path, log="real", store="real")
    assert again.json("prior", "show")["shared"] == shell.json("prior", "show")["shared"]
    assert seen(shell) == seen(again) == before
    assert Priors(again.app.log).shared() == before[3]


def test_text(shell, docs):
    held = a_share(docs)
    path = written(shell, held)
    ident = shell.json("prior", "import", path)["line"]
    shell.json("prior", "remove", ident)
    out = shell("prior", "import", path)
    assert out.startswith(f"{len(docs)} runs of shared:{held['org_hash']} imported by ") and "take them out with" in out
    for name in ("import", "remove", "export"):
        said = shell("prior", name, "--help")
        assert all(o in said for o in ("--json", "--home", "--log"))


def test_both_exports_use_the_selected_subtype_mode(shell, docs, monkeypatch):
    labels = ("configs/release.toml", "tests/unit", "/private/example", "unit")
    source = copy.deepcopy(docs[:len(labels)])
    for doc, label in zip(source, labels):
        doc["run"]["task"]["subtype"] = label
    monkeypatch.setattr(shell.app.store, "runs", lambda experiment: iter(source))
    salt = export.load_salt(shell.app.home)
    hashed = [export.hashed(salt, "h", label) for label in labels[:-1]] + ["unit"]
    for args, expected in [((), hashed), (("hash",), hashed),
                           (("guess",), [*labels[:2], hashed[2], "unit"]), (("full",), labels)]:
        option = ("--subtypes", *args) if args else ()
        preview = shell.json("prior", "export", "--preview", *option)
        out = shell.folder / "out.json"
        shell.json("prior", "export", "--out", out, *option)
        for share in (preview, json.loads(out.read_bytes())):
            assert sorted(r["run"]["task"]["subtype"] for r in share["runs"]) == sorted(expected)
    assert [d["run"]["task"]["subtype"] for d in source] == list(labels)
