"""`prior show`: the statements, the shared priors and the data that ships."""

import json

import pytest
from prior_shell import Shell, a_share

from loopmath.contracts import builders, testing
from loopmath.output import counted
from loopmath.priors.show import fit_prior, starting_prior
from loopmath.share import export

META = {"runs_by_source": {"own": 3, "shipped": 40}, "options": {"without": ["sweep"]}, "bundle_version": "0.4.6"}


def test_an_empty_log(shell):
    held = shell.json("prior", "show")
    assert held == {"schema": "loopmath.prior_show/1", "experiment": None, "experiments": [], "statements": [],
                    "not_used": [], "shared": [], "shipped": starting_prior()}
    assert "The log has no experiment" in shell("prior", "show")


def test_the_only_experiment_is_meant(defined):
    defined.state("quality", "new", 0.6, 0.1, "--by", "ana")
    held = defined.json("prior", "show")
    (one,) = held["statements"]
    assert (held["experiment"], held["experiments"]) == ("exp-1", ["exp-1"])
    assert one["source"] == {"kind": "stated", "by": "ana"} and one["runs"] == 25
    assert defined.json("prior", "show", "--experiment", "exp-1") == held


def test_of_several_experiments_one_is_named(defined):
    defined.define(id="exp-2")
    defined.state("quality", "new", 0.6, 0.1, "--experiment", "exp-2")
    held = defined.json("prior", "show")
    assert (held["experiment"], held["experiments"], held["statements"]) == (None, ["exp-1", "exp-2"], [])
    assert "name it with --experiment: exp-1, exp-2" in defined("prior", "show")
    assert len(defined.json("prior", "show", "--experiment", "exp-2")["statements"]) == 1
    assert "no experiment" in defined.json("prior", "show", "--experiment", "exp-3", code=2)["error"]


def test_it_shows_what_the_shared_files_say(shell, docs):
    path = export.write_share(a_share(docs), shell.folder / "s.json")
    line = shell.json("prior", "import", path)["line"]
    (one,) = shell.json("prior", "show")["shared"]
    assert (one["line"], one["runs"], one["experiment"], one["problem"]) == (line, len(docs), None, None)
    out = shell("prior", "show")
    assert "shared: 1 active file" in out and f"{line}  {one['source']}, {counted(len(docs), 'run')}" in out


def test_what_ships_is_what_todays_reader_says(shell):
    assert starting_prior()["line"] in shell("prior", "show")


def test_a_kept_fit_says_what_it_started_from(shell):
    path = shell.folder / "meta.json"
    path.write_text(json.dumps(META))
    held = shell.json("prior", "show", "--fit", path)["shipped"]
    assert held == fit_prior(META) and held["line"] in shell("prior", "show", "--fit", path)


@pytest.mark.parametrize("held", [[], 3, {}, {"runs_by_source": []}, {"runs_by_source": {"own": "3"}},
                                  {"runs_by_source": {}, "options": 3}, {"runs_by_source": {}, "options": {"without": 3}},
                                  {"runs_by_source": {}, "options": {"without": [3]}}])
def test_what_is_no_fit_is_refused(shell, held):
    path = shell.folder / "meta.json"
    path.write_text(json.dumps(held))
    assert "is not the meta.json of a fit" in shell.json("prior", "show", "--fit", path, code=1)["error"]


def test_a_fit_that_is_not_there(shell):
    assert "there is no file" in shell.json("prior", "show", "--fit", "nothing.json", code=2)["error"]


@pytest.mark.parametrize("more", [{}, {"candidate": "new"}, {"part": "prompt"}, {"versus": "old", "candidate": "new"}])
@pytest.mark.parametrize("about", ["quality", "cost"])
@pytest.mark.parametrize("source", [None, "x", {"kind": "scores"}, {"given": 3}, {"given": {"range": "x", "value": []}},
                                    {"by": 3, "why": None}, {"kind": ["x"]}])
def test_a_line_from_elsewhere_is_shown(defined, about, more, source):
    said = {"about": about, "value": 0.5, "sd": 0.1, **more, **({} if source is None else {"source": source})}
    line = {"schema": "loopmath.log/0.1", "kind": "experiment", "event": "prior", "experiment": "exp-1", "id": "p-1",
            "at": "2026-11-02T00:00:00+00:00", "statement": said}
    report = defined.app.log.append([line])
    if not report.ok:
        assert "statement" in " ".join(i.reason or "" for i in report.items)
        return
    out = defined("prior", "show")
    assert "p-1  " in out and defined.json("prior", "show")["statements"][0]["about"] == about


def test_it_writes_nothing(defined):
    before = list(defined.app.log.read(None))
    testing.play(defined.app, testing.a_truth(), builders.Plan(id="exp-9"))
    count = len(list(defined.app.log.read(None)))
    defined("prior", "show", "--experiment", "exp-9")
    defined.json("prior", "show")
    assert len(list(defined.app.log.read(None))) == count > len(before)


def test_text_and_json_have_the_same_numbers(defined):
    defined.state("quality", "new", 0.6, 0.1, "--by", "ana", "--why", "the pilot")
    defined.state("cost", "new", 2.5, 0.5)
    held, out = defined.json("prior", "show"), defined("prior", "show")
    quality, cost = held["statements"]
    assert f"{quality['line']}  quality of new: 0.6, give or take 0.1, on 0 to 1; weighs 25 runs at most" in out
    assert "stated by ana: the pilot" in out
    assert f"{cost['line']}  cost of new: $2.5, give or take $0.5" in out and cost["runs"] is None
    assert "experiment exp-1: 2 statements" in out


def test_help(shell):
    said = shell("prior", "show", "--help")
    assert all(o in said for o in ("--experiment", "--fit", "--json", "--home", "--log"))


def test_show_works_with_a_source_that_is_not_ours(tmp_path, capsys):
    """A source of another kind says the statements and no more, so what is in the log is read for the rest."""
    shell = Shell(capsys, tmp_path, prior_source="fake")
    shell.define()
    shell.json("prior", "state", "--candidate", "new", "--about", "quality", "--value", "0.8", "--sd", "0.1")
    assert len(shell.json("prior", "show")["statements"]) == 1 and shell.json("prior", "show")["shared"] == []
