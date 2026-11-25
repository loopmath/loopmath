"""The prior source: what it gives is what the lines of the log say."""

import copy
import hashlib
import json
import shutil

import pytest
from prior_shell import Pooling, Shell, a_share

from loopmath.app import INTERFACES, build
from loopmath.contracts import LOG_SCHEMA, pipeline, prices, testing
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


# Earlier scores in several logs.


def weight(statement):
    return 0.25 / statement["sd"] ** 2


def join(one, *others):
    """Append what the other logs hold to the first one, as a second folder of the log would."""
    for other in others:
        for line in other.lines:
            one.app.log.append([line])


def scored(shell, held, **more):
    shell.define(min_runs=2, **more)
    return shell.json("prior", "from-scores", "--file", shell.file(*held))


@pytest.mark.parametrize("two_first", [False, True])
def test_the_same_scores_in_two_logs_weigh_as_one(tmp_path, capsys, two_first):
    """Two people bring in the same file, each on a log of their own. Read together, the logs hold it once."""
    one, two = Shell(capsys, tmp_path, "one"), Shell(capsys, tmp_path, "two")
    held = [{"candidate": "new", "value": 0.9}, {"candidate": "new", "value": 0.7}]
    for at in (one, two) if not two_first else (two, one):
        at.define(min_runs=2)
        at.json("prior", "from-scores", "--file", at.file(*held))
    join(one, two) if not two_first else join(two, one)
    both = one if not two_first else two
    pipeline.refresh(both.app)
    (kept,) = both.statements
    assert weight(kept) <= 2 + 1e-9
    assert sum(weight(s) for s in both.statements) <= 2 + 1e-9
    held = both.json("prior", "show")
    assert len(held["statements"]) == 1 and len(held["not_used"]) == 1
    (dropped,) = held["not_used"]
    assert dropped["line"] != held["statements"][0]["line"] and dropped["instead"] == held["statements"][0]["line"]
    assert dropped["why"] and "not used" in both("prior", "show") and dropped["line"] in both("prior", "show")
    ((left, used, why),) = both.app.prior_source.not_used(both.found)
    assert (left["id"], used["id"], why) == (dropped["line"], kept["line"], dropped["why"])


def test_the_selection_is_the_same_after_a_rebuild(tmp_path, capsys):
    """On the real log and store, the store made again reads the same one import."""
    one, two = (Shell(capsys, tmp_path, n, log="real", store="real") for n in ("one", "two"))
    for at in (one, two):
        scored(at, [{"candidate": "new", "value": v} for v in (0.9, 0.7, 0.8)])
    join(one, two)
    before = one.statements, one.json("prior", "show")["not_used"]
    assert len(before[0]) == 1 and len(before[1]) == 1
    one.app.store.rebuild(one.app.log, prices.load(one.app.prices))
    again = Shell(capsys, tmp_path, "one", log="real", store="real")
    assert (again.statements, again.json("prior", "show")["not_used"]) == before


def test_a_different_file_of_the_same_candidate_in_another_log_is_not_added(tmp_path, capsys):
    one, two = Shell(capsys, tmp_path, "one"), Shell(capsys, tmp_path, "two")
    scored(one, [{"candidate": "new", "value": 0.9}, {"candidate": "new", "value": 0.9}])
    scored(two, [{"candidate": "new", "value": 0.1}, {"candidate": "new", "value": 0.1}])
    join(one, two)
    assert sum(weight(s) for s in one.statements) <= 2 + 1e-9
    assert len(one.statements) == 1 and one.statements[0]["value"] in (pytest.approx(0.9), pytest.approx(0.1))


@pytest.mark.parametrize("two_first", [False, True])
def test_aliases_of_one_candidate_in_two_logs_share_one_weight(tmp_path, capsys, two_first):
    """Two names that stand for one candidate, each scored in another log."""
    candidates = [{"name": "old", "base": True}, {"name": "new", "parts": {"prompt": "v2"}},
                  {"name": "new-2", "parts": {"prompt": "v2"}}]
    one, two = (Shell(capsys, tmp_path, n, designer=Pooling) for n in ("one", "two"))
    scored(one, [{"candidate": "new", "value": 0.9}] * 3, candidates=candidates)
    scored(two, [{"candidate": "new-2", "value": 0.2}] * 3, candidates=candidates)
    first, second = (two, one) if two_first else (one, two)
    join(first, second)
    (kept,) = first.statements
    assert weight(kept) <= 2 + 1e-9
    (dropped,) = first.json("prior", "show")["not_used"]
    assert dropped["candidate"] in ("new", "new-2") and dropped["candidate"] != kept["candidate"]


def test_several_aliases_of_one_import_keep_their_share(tmp_path, capsys):
    """The weight is divided among the names when they come in one file, and what it says stays as it was."""
    candidates = [{"name": "old", "base": True}, {"name": "new", "parts": {"prompt": "v2"}},
                  {"name": "new-2", "parts": {"prompt": "v2"}}]
    one, two = (Shell(capsys, tmp_path, n, designer=Pooling) for n in ("one", "two"))
    held = [{"candidate": "new", "value": 0.9}, {"candidate": "new-2", "value": 0.2}, {"candidate": "new", "value": 0.8}]
    for at in (one, two):
        scored(at, held, candidates=candidates)
    alone = {s["candidate"]: (s["value"], weight(s)) for s in one.statements}
    join(one, two)
    assert {s["candidate"]: (s["value"], weight(s)) for s in one.statements} == alone
    assert sum(w for _, w in alone.values()) <= 2 + 1e-9


ALIKE = [{"name": "old", "base": True}, {"name": "new", "parts": {"prompt": "v2"}},
         {"name": "new-2", "parts": {"prompt": "v2"}}]
BOTH = [*[{"candidate": "new", "value": 0.8}] * 2, *[{"candidate": "new-2", "value": 0.2}] * 2]


def test_names_with_identical_parts_share_one_weight_whatever_the_designer_says(shell):
    """The designer of this application gives every name a key of its own. Two names for one candidate are one (D3)."""
    shell.define(min_runs=2, candidates=ALIKE)
    done = shell.json("prior", "from-scores", "--file", shell.file(*BOTH))
    assert [one["runs"] for one in done["statements"]] == [1, 1]
    assert sum(weight(s) for s in shell.statements) <= 2 + 1e-9 and len(shell.statements) == 2


def test_the_weight_is_the_same_after_a_rebuild_and_with_the_real_log(tmp_path, capsys):
    shell = Shell(capsys, tmp_path, log="real", store="real")
    shell.define(min_runs=2, candidates=ALIKE)
    shell.json("prior", "from-scores", "--file", shell.file(*BOTH))
    before = shell.statements
    assert sum(map(weight, before)) <= 2 + 1e-9
    shell.app.store.rebuild(shell.app.log, prices.load(shell.app.prices))
    assert Shell(capsys, tmp_path, log="real", store="real").statements == before


def heavy(shell, names, runs, at="2026-11-02T00:00:00+00:00", sha="a" * 64, values=(0.2, 0.4)):
    """Lines as `from-scores` wrote them before, for names that each weigh so many runs."""
    made = []
    for n, name in enumerate(names):
        line = a_line("prior", f"p-{n + 1}", statement={
            "about": "quality", "candidate": name, "versus": None, "value": values[n], "sd": (0.25 / runs) ** 0.5,
            "source": {"kind": "scores", "file": "f", "sha256": sha, "scores": 2, "mean": 0.5, "runs": runs}})
        made.append({**line, "at": at})
    assert shell.app.log.append(made).ok
    return made


def test_an_import_that_was_written_with_too_much_weight_is_capped_where_it_is_read(shell):
    shell.define(min_runs=2, candidates=ALIKE)
    written = heavy(shell, ["new", "new-2"], 2)
    one, two = shell.statements
    assert weight(one) + weight(two) <= 2 + 1e-9
    assert weight(one) == pytest.approx(weight(two)) and weight(one) == pytest.approx(1)
    assert one["value"] == written[0]["statement"]["value"] and one["candidate"] == "new"
    held = shell.json("prior", "show")["statements"]
    assert [x["sd"] for x in held] == [one["sd"], two["sd"]] and [x["runs"] for x in held] == [1, 1]
    assert [x["statement"]["sd"] for x in shell.lines] == [x["statement"]["sd"] for x in written]  # the log stays
    assert shell("prior", "show").count("weighs 1 run at most") == 2


def test_one_name_that_was_written_with_too_much_weight_is_capped_too(shell):
    shell.define(min_runs=2, candidates=ALIKE)
    heavy(shell, ["new"], 5)
    (one,) = shell.statements
    assert weight(one) <= 2 + 1e-9 and weight(one) == pytest.approx(2)


def test_names_that_weigh_less_than_the_limit_are_left_as_they_are(shell):
    shell.define(min_runs=2, candidates=ALIKE)
    for n, line in enumerate(heavy(shell, ["new", "new-2"], 1)):
        assert shell.statements[n]["sd"] == line["statement"]["sd"]
    shell.state("quality", "new", 0.6, 0.01)  # a statement that was made by hand weighs what it says
    assert shell.statements[-1]["sd"] == 0.01


def test_the_weight_of_another_candidate_does_not_count(shell):
    shell.define(min_runs=2, candidates=[*ALIKE, {"name": "other", "parts": {"prompt": "v3"}}])
    heavy(shell, ["new", "other"], 2)
    assert all(weight(s) == pytest.approx(2) for s in shell.statements)


def test_a_part_the_base_has_too_is_the_same_candidate(shell):
    """A part that is not named has the value of the base (D3)."""
    shell.define(min_runs=2, candidates=[{"name": "old", "base": True, "parts": {"model": "m1", "prompt": "a"}},
                                         {"name": "new", "parts": {"prompt": "v2"}},
                                         {"name": "new-2", "parts": {"model": "m1", "prompt": "v2"}}])
    shell.json("prior", "from-scores", "--file", shell.file(*BOTH))
    assert sum(map(weight, shell.statements)) <= 2 + 1e-9
    said = shell.json("prior", "from-scores", "--file", shell.file({"candidate": "new-2", "value": 0.9}), code=1)
    assert "are in already" in said["error"]


def test_the_selected_file_can_be_given_again_when_the_logs_are_joined(tmp_path, capsys):
    """Two different files for one candidate, each on a log of its own: the first is used, the second is listed and not
    used. Giving the used one again, byte for byte, adds nothing and names its line."""
    one, two = Shell(capsys, tmp_path, "one"), Shell(capsys, tmp_path, "two")
    first = one.file({"candidate": "new", "value": 0}, {"candidate": "new", "value": 1}, name="first.jsonl")
    one.define(min_runs=2)
    line = one.json("prior", "from-scores", "--file", first)["statements"][0]["line"]
    scored(two, [{"candidate": "new", "value": 0.5}] * 4)
    join(one, two)
    held = one.json("prior", "show")
    assert [x["line"] for x in held["statements"]] == [line] and len(held["not_used"]) == 1
    lines = len(one.lines)
    again = one.json("prior", "from-scores", "--file", first)
    assert (again["written"], [x["line"] for x in again["statements"]]) == (False, [line]) and len(one.lines) == lines
    assert "there already" in one("prior", "from-scores", "--file", first)
    other = one.file(*[{"candidate": "new", "value": 0.5}] * 4, name="second.jsonl")
    assert "are in already" in one.json("prior", "from-scores", "--file", other, code=1)["error"]


def test_a_file_that_was_given_with_too_much_weight_can_be_given_again(shell):
    """What is compared is what is in use, so the limit it is read with."""
    shell.define(min_runs=2, candidates=ALIKE)
    path = shell.file(*BOTH)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    old = heavy(shell, ["new", "new-2"], 2, sha=sha, values=(0.8, 0.2))
    again = shell.json("prior", "from-scores", "--file", path)
    assert (again["written"], [x["line"] for x in again["statements"]]) == (False, [x["id"] for x in old])
    assert again["statements"] == shell.json("prior", "show")["statements"] and len(shell.lines) == 2


def test_a_removed_import_lets_the_next_one_be_used(tmp_path, capsys):
    one, two = Shell(capsys, tmp_path, "one"), Shell(capsys, tmp_path, "two")
    first = scored(one, [{"candidate": "new", "value": 0.9}] * 2)["statements"][0]["line"]
    second = scored(two, [{"candidate": "new", "value": 0.1}] * 2)["statements"][0]["line"]
    join(one, two)
    (used,), (other,) = one.statements, one.json("prior", "show")["not_used"]
    assert used["line"] == first and other["line"] == second
    one.json("prior", "remove", first)
    assert [s["line"] for s in one.statements] == [second] and one.json("prior", "show")["not_used"] == []


def test_scores_stated_by_hand_hold_beside_scores_of_a_file(defined):
    defined.state("quality", "new", 0.6, 0.2)
    defined.json("prior", "from-scores", "--file", defined.file({"candidate": "new", "value": 0.9}))
    assert len(defined.statements) == 2 and defined.json("prior", "show")["not_used"] == []
