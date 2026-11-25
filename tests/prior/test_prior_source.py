"""The prior source: what it gives is what the lines of the log say."""

import copy
import json
import shutil

import pytest
from prior_shell import Shell, a_share

from loopmath.app import INTERFACES, build
from loopmath.contracts import LOG_SCHEMA, pipeline, testing
from loopmath.contracts.interfaces import PriorSource
from loopmath.prior import Priors
from loopmath.share import export, import_

SAID = {"about": "quality", "candidate": "new", "versus": "old", "value": 0.0, "sd": 0.05}


def a_line(event, ident, minute=0, **more):
    return {"schema": LOG_SCHEMA, "kind": "experiment", "event": event, "experiment": "exp-1", "id": ident,
            "at": f"2026-11-02T00:{minute:02}:00+00:00", **more}


def an_import(app, held, ident="i-1", minute=0, experiment=None):
    sha = app.log.attach(held if isinstance(held, bytes) else export.dumps(held).encode())
    line = a_line("prior_import", ident, minute, experiment=experiment, document={"sha256": sha})
    assert app.log.append([line]).ok
    return line


def real(home):
    """An application with the real log and the real store."""
    return build({**dict.fromkeys(INTERFACES, "fake"), "log": "real", "store": "real", "prior_source": Priors}, home=home)


class TestPriors(testing.PriorSourceContract):
    def make(self, log):
        return Priors(log)


def test_it_is_a_prior_source(defined):
    assert isinstance(defined.app.prior_source, PriorSource)


def test_a_statement_is_read_as_it_was_written(defined):
    written = {**SAID, "source": {"kind": "stated", "by": "ana"}}
    assert defined.app.log.append([a_line("prior", "p-1", statement=written)]).ok
    (got,) = defined.statements
    assert got.pop("line") == "p-1" and got == written


def test_a_command_writes_what_is_read(defined):
    done = defined.state("quality", "new", 0.1, 0.05, "--versus", "old", "--by", "ana", "--why", "the pilot")
    (line,), (got,) = defined.lines, defined.statements
    assert got == {**line["statement"], "line": done["statement"]["line"]}
    assert got == {"about": "quality", "candidate": "new", "versus": "old", "value": 0.1, "sd": 0.05, "line": line["id"],
                   "source": {"kind": "stated", "by": "ana", "why": "the pilot"}}


@pytest.mark.parametrize(("source", "read"), [
    (None, {"kind": "stated"}), ("a talk", {"kind": "stated", "why": "a talk"}), (3, {"kind": "stated", "why": "3"}),
    ({"kind": "other"}, {"kind": "other"})])
def test_every_statement_has_a_source(defined, source, read):
    more = {} if source is None else {"source": source}
    assert defined.app.log.append([a_line("prior", "p-1", statement={**SAID, **more})]).ok
    assert defined.statements[0]["source"] == read
    assert "quality of new" in defined("prior", "show")


def test_a_caller_may_change_what_it_gets(defined):
    defined.app.log.append([a_line("prior", "p-1", statement={**SAID, "source": {"kind": "stated"}})])
    defined.statements[0]["source"]["kind"] = "changed"
    assert defined.statements[0]["source"] == {"kind": "stated"}


def test_the_statements_of_an_experiment_are_its_own(defined):
    defined.define(id="exp-2")
    defined.state("quality", "new", 0.6, 0.1, "--experiment", "exp-2")
    assert defined.statements == []
    assert len(defined.app.prior_source.statements(defined.app.store.experiment("exp-2"))) == 1


# Shared priors.


def test_a_shared_prior_is_active_until_it_is_removed(tmp_path, docs):
    app = real(tmp_path / "home")
    testing.define(app, testing.a_truth(), testing.builders.Plan())
    source, held = app.prior_source, a_share(docs)
    an_import(app, held)
    pipeline.refresh(app)
    found = app.store.experiment("exp-1")
    for experiment in (None, found):
        (one,) = source.shared(experiment)
        assert (one.line, one.experiment, one.runs, one.problem) == ("i-1", None, len(docs), None)
        assert one.source == "shared:" + held["org_hash"] and one.created_at == held["created_at"]
        assert {s for s, _ in source.documents(experiment)} == {one.source}
        assert len(source.documents(experiment)) == len(docs)
    app.log.append([a_line("prior_remove", "i-2", 1, experiment=None, target="i-1")])
    pipeline.refresh(app)
    for experiment in (None, app.store.experiment("exp-1")):
        assert source.shared(experiment) == [] and source.documents(experiment) == []


def test_the_active_set_is_the_same_after_a_rebuild(tmp_path, docs):
    home = tmp_path / "home"
    app = real(home)
    testing.define(app, testing.a_truth(), testing.builders.Plan())
    for n, salt in enumerate((b"a", b"b", b"c")):
        an_import(app, a_share(docs[:4 + n], salt * 32), f"i-{n}", n)
    app.log.append([a_line("prior", "p-1", 3, statement=SAID),
                    a_line("prior_remove", "r-1", 4, experiment=None, target="i-1")])

    def seen(of):
        pipeline.refresh(of)
        found = of.store.experiment("exp-1")
        return [(of.prior_source.shared(e), of.prior_source.documents(e)) for e in (None, found)], \
            of.prior_source.statements(found)

    before = seen(app)
    assert [s.line for s in before[0][0][0]] == ["i-0", "i-2"] and len(before[1]) == 1
    for held in sorted(home.iterdir()):  # all but the log
        if held.name != "log":
            shutil.rmtree(held) if held.is_dir() else held.unlink()
    assert [p.name for p in home.iterdir()] == ["log"]
    assert seen(real(home)) == before


def test_no_file_under_the_home_makes_a_prior_active(tmp_path, docs):
    home = tmp_path / "home"
    app = real(home)
    testing.define(app, testing.a_truth(), testing.builders.Plan())
    import_.import_share(a_share(docs), home)  # as the program did before
    pipeline.refresh(app)
    assert app.prior_source.shared() == [] and app.prior_source.shared(app.store.experiment("exp-1")) == []


def test_an_import_may_be_for_one_experiment(defined, docs):
    defined.define(id="exp-2")
    an_import(defined.app, a_share(docs), experiment="exp-1")
    pipeline.refresh(defined.app)
    source, store = defined.app.prior_source, defined.app.store
    assert [len(source.shared(e)) for e in (None, store.experiment("exp-1"), store.experiment("exp-2"))] == [0, 1, 0]
    assert "for exp-1 alone" in defined("prior", "show", "--experiment", "exp-1")


def test_the_runs_are_those_of_the_old_reader(tmp_path, defined, docs):
    """Two shares of one organization and one of another, where a run was shared again later."""
    later = copy.deepcopy(docs[:6])
    later[0]["attempts"][0]["cost"]["usd"] = 9.0
    shares = [a_share(docs[:5]), a_share(later, hours=2), a_share(docs[3:], b"b" * 32, hours=1)]
    for n, held in enumerate(shares):
        an_import(defined.app, held, f"i-{n}", n)
        import_.import_share(held, tmp_path / "old")
    mine = defined.app.prior_source.documents()

    def keyed(several):
        out = {}
        for doc in several:
            doc = copy.deepcopy(doc)
            doc["run"]["ext"][export.EXT_KEY].pop("shared_at", None)  # the old store adds it, and an import line has a time
            out[doc["run"]["ext"][export.EXT_KEY]["source"], doc["run"]["id"]] = doc
        return out

    assert len(mine) == 6 + len(docs) - 3
    assert keyed(d for _, d in mine) == keyed(import_.shared_runs(tmp_path / "old"))
    assert sum(a["cost"]["usd"] == 9.0 for _, d in mine for a in d["attempts"]) == 1
    assert all(s == d["run"]["task"]["org"] for s, d in mine)


def test_a_share_that_is_older_changes_nothing(defined, docs):
    later = copy.deepcopy(docs[:3])
    later[0]["attempts"][0]["cost"]["usd"] = 9.0
    an_import(defined.app, a_share(later, hours=5), "i-1", 1)
    before = defined.app.prior_source.documents()
    an_import(defined.app, a_share(docs[:3]), "i-2", 2)
    assert sorted(json.dumps(d) for d in defined.app.prior_source.documents()) == sorted(json.dumps(d) for d in before)


@pytest.mark.parametrize("data", [b"", b"not json", b"[]", b'{"schema": "other/1"}', b"\x1f\x8b broken",
                                  b'{"schema": "loopmath.share/1"}', b"[" * 100_000])
def test_a_file_that_is_no_share_adds_no_run_and_is_named(defined, docs, data):
    an_import(defined.app, data, "i-1", 1)
    an_import(defined.app, a_share(docs), "i-2", 2)
    bad, good = defined.app.prior_source.shared()
    assert bad.problem and (bad.runs, bad.source) == (0, None) and good.problem is None
    assert len(defined.app.prior_source.documents()) == len(docs)
    assert f"not used: {bad.problem}" in defined("prior", "show")


def test_an_import_whose_file_is_not_here_is_not_active(tmp_path, docs):
    home = tmp_path / "home"
    app = real(home)
    testing.define(app, testing.a_truth(), testing.builders.Plan())
    line = an_import(app, a_share(docs))
    (home / "log" / "docs" / f"{line['document']['sha256']}.json").rename(tmp_path / "away")
    app = real(home)
    pipeline.refresh(app)
    assert app.prior_source.shared() == []
    assert "waiting_document" in {w["code"] for w in app.log.diagnostics()}


def test_a_file_is_read_once(defined, docs, monkeypatch):
    an_import(defined.app, a_share(docs))
    source, asked, given = defined.app.prior_source, [], import_.parse_share
    monkeypatch.setattr(import_, "parse_share", lambda data: asked.append(data) or given(data))
    source.shared(), source.documents(), source.shared()
    assert len(asked) == 1


def test_two_machines_join_their_logs(tmp_path, docs, capsys):
    """One imports and the other removes the same file: the later line holds, wherever it was written."""
    one, two = Shell(capsys, tmp_path, "one"), Shell(capsys, tmp_path, "two")
    for at in (one, two):
        an_import(at.app, a_share(docs))
    two.app.log.append([a_line("prior_remove", "r-1", 5, experiment=None, target="i-1")])
    for line in two.lines:
        one.app.log.append([line])
    assert one.app.prior_source.shared() == two.app.prior_source.shared() == []
