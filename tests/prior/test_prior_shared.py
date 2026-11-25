"""`prior import`, `remove` and `export`: shared priors come in and go out by lines of the log."""

import copy
import gzip
import json

import pytest
from prior_shell import Shell, a_share

from loopmath.contracts import builders, pipeline, prices, testing
from loopmath.prior import Priors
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


def test_before_the_first_export_there_is_no_own_organization(shell, docs):
    imported(shell, a_share(docs))
    assert not export.salt_path(shell.app.home).exists()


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
