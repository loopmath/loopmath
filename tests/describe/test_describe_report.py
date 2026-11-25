"""What the report of `describe` holds. Everything here runs on the fakes, with the describer alone real."""

import numpy as np
import pytest

from loopmath import kit
from loopmath.app import INTERFACES, build
from loopmath.contracts import LOG_SCHEMA, answers, builders, fakes, goals, pipeline, render, testing
from loopmath.contracts.builders import Arm, Plan, Truth
from loopmath.contracts.interfaces import Describer
from loopmath.describe import FullDescriber, ThinDescriber
from loopmath.describe.text import more


class TestFullDescriber(testing.DescriberContract):
    def make(self):
        return FullDescriber()


def an_app(**use):
    return build({**dict.fromkeys(INTERFACES, "fake"), "describer": FullDescriber, **use})


def filled(*extra, truth=None, plan=Plan(blocks=2), **use):
    """An application whose log holds every planned run of an experiment, and some more lines."""
    app = an_app(**use)
    assert builders.build_log(truth or testing.a_truth(), plan, 1).put(app.log).ok
    assert app.log.append(list(extra)).ok
    return app


def a_run(ident, arm, task="t1", experiment="exp-1", **more):
    return testing.a_row(ident, experiment=experiment, arm=arm, task_id=task, **more)


def report_of(app, experiment="exp-1"):
    report = pipeline.describe_answer(app, experiment)
    assert not answers.describe_problems(report)
    return report


def entry(report, name):
    return next(c for c in report["candidates"] if c["name"] == name)


def said(text, name):
    """The lines of the text about one candidate, the first without its first word."""
    lines = text.splitlines()
    at = next(i for i, x in enumerate(lines) if x.split()[:2] == ["candidate", name])
    out = [lines[at].split(None, 1)[1]]
    for line in lines[at + 1:]:
        if not line.startswith("  "):
            break
        out.append(" ".join(line.split()))
    return out


def codes(report):
    return [w["code"] for w in report["warnings"]]


def test_it_is_a_describer():
    assert isinstance(FullDescriber(), Describer) and ThinDescriber is FullDescriber


# A cost that is not known.


def test_a_missing_cost_is_unknown_and_never_0():
    report = report_of(filled(truth=builders.with_arm(testing.a_truth(), "new", usd=None)))
    assert entry(report, "new")["cost_usd"] is None
    assert (entry(report, "new")["own_runs"], entry(report, "new")["priced_runs"]) == (6, 0)
    assert entry(report, "old")["cost_usd"]["mean"] > 0
    text = render(report)
    assert "cost unknown" in said(text, "new") and not [x for x in said(text, "new") if "USD" in x]
    assert "  new: 6 runs of its own (0 with dollars)" in text.splitlines()
    assert report["spent"]["unknown"] == 6 and "6 runs with unknown dollars" in text


def test_a_cost_hint_is_no_cost():
    truth = builders.with_arm(testing.a_truth(), "new", usd=None, cost_hint_usd=2.0)
    assert entry(report_of(filled(truth=truth)), "new")["cost_usd"] is None


def test_runs_that_cost_nothing_are_shown_as_0():
    report = report_of(filled(truth=builders.with_arm(testing.a_truth(), "new", usd=0.0)))
    assert entry(report, "new")["cost_usd"]["mean"] == 0 and entry(report, "new")["priced_runs"] == 6
    assert any(x.startswith("cost 0 USD") for x in said(render(report), "new"))


def test_a_goal_that_reads_cost_is_not_sure_of_a_candidate_with_none():
    plan = Plan(goal={"kind": "cheapest_within_margin", "margin": 0.1}, blocks=2)
    report = report_of(filled(truth=builders.with_arm(testing.a_truth(), "new", usd=None), plan=plan))
    assert entry(report, "new")["sure"] is None and "sure unknown" in said(render(report), "new")


# Each candidate.


def test_a_candidate_holds_the_counts_it_rests_on():
    app = filled(a_run("more-1", "new", pair="t1#1"), testing.a_score("more-s", "more-1"),
                 a_run("more-2", "new", "t2", pair="t2#9"), testing.a_score("more-t", "more-2"))
    report = report_of(app)
    for name, held in report["rests_on"]["candidates"].items():
        for member in ("own_runs", "priced_runs", "not_asked_runs"):
            assert entry(report, name)[member] == held[member], (name, member)
    assert entry(report, "new")["not_asked_runs"] >= 1


def test_the_numbers_of_a_candidate_are_those_of_the_belief():
    app = filled()
    seen, report = pipeline.look(app, "exp-1"), report_of(app)
    assert [c["name"] for c in report["candidates"]] == list(seen.experiment.names)
    for name in seen.experiment.names:
        held = entry(report, name)
        assert held["quality"]["mean"] == float(seen.engine.q([goals.key_of(seen.engine, name)])[0])
        assert held["sure"] == goals.sure(seen.engine, seen.experiment, name)
    assert report["fit"] == answers.fit_of(seen.engine) and report["goal"] == goals.describe_goal(seen.experiment)


def test_a_candidate_that_is_not_listed_is_shown_and_marked():
    app = filled(a_run("x-1", "stray", cost={"usd": 3.0}), testing.a_score("x-s", "x-1"),
                 a_run("x-2", "stray", "t2"), testing.a_score("x-t", "x-2"))
    report = report_of(app)
    assert [(c["name"], c["listed"]) for c in report["candidates"]] == [("old", True), ("new", True), ("stray", False)]
    held = entry(report, "stray")
    assert held["quality"]["lo"] < held["quality"]["mean"] < held["quality"]["hi"]
    assert (held["own_runs"], held["not_asked_runs"], held["sure"], held["base"]) == (0, 2, None, False)
    text = render(report)
    assert said(text, "stray")[0].startswith("stray (not listed") and "sure unknown" in said(text, "stray")
    assert said(text, "new")[0] == "new" and said(text, "old")[0] == "old (base)"
    assert "candidate_not_listed" in codes(report)
    shown = [t["means"] for t in report["tasks"]]
    assert shown and all(set(means) == {"old", "new", "stray"} for means in shown)
    assert not [w for w in report["lost_where"] if w["candidate"] == "stray"]


def test_one_whose_runs_the_belief_cannot_use_is_shown_with_nothing_known():
    app = filled(a_run("x-1", "ghost", status="failed"), a_run("x-2", "typo", "t9"), testing.a_score("x-s", "x-2"))
    report = report_of(app)
    assert [c["name"] for c in report["candidates"] if not c["listed"]] == ["ghost", "typo"]
    full = set(entry(report, "new"))
    for name in ("ghost", "typo"):
        held = entry(report, name)
        assert set(held) == full and held["not_asked_runs"] == 1
        assert [held[m] for m in ("quality", "cost_usd", "sure", "misfit")] == [None] * 4
        lines = said(render(report), name)
        assert lines[0].startswith(f"{name} (not listed")
        assert {"quality unknown", "cost unknown", "sure unknown"} <= set(lines)
    assert all(set(t["means"]) == {"old", "new"} for t in report["tasks"])


def test_one_that_joins_is_listed_from_then_on():
    app = filled(a_run("x-1", "late"), testing.a_score("x-s", "x-1"))
    assert entry(report_of(app), "late")["listed"] is False
    assert app.log.append([{"schema": LOG_SCHEMA, "kind": "experiment", "event": "candidate", "id": "join-1",
                            "experiment": "exp-1", "candidate": {"name": "late", "parts": {"prompt": "v3"}},
                            "at": testing.AT}]).ok
    report = report_of(app)
    assert entry(report, "late")["listed"] is True and entry(report, "late")["parts"] == {"prompt": "v3"}
    assert all("late" in t["means"] for t in report["tasks"])


# Each task.


class Asked(fakes.FakeEngine):
    """An engine that does not answer about a held back task."""

    def by_task(self, keys, tasks):
        assert "t3" not in tasks
        return super().by_task(keys, tasks)


def test_held_back_tasks_are_masked():
    truth = testing.a_truth(criteria={"tone": 0.05, "facts": -0.05})
    plain = report_of(filled(truth=truth, plan=Plan(blocks=2, held_back=("t3",))))
    app = filled(a_run("h-1", "new", "t3"), testing.a_score("h-s", "h-1", criterion="tone", value=0.01),
                 a_run("h-2", "old", "t3"), testing.a_score("h-t", "h-2", criterion="tone", value=0.99),
                 truth=truth, plan=Plan(blocks=2, held_back=("t3",)), engine=Asked)
    report = report_of(app)
    assert [(t["task"], t["held_back"]) for t in report["tasks"]] == [("t1", False), ("t2", False), ("t3", True)]
    assert report["tasks"][2] == {"task": "t3", "means": None, "held_back": True}
    assert not [w for w in report["lost_where"] if w["where"] == "t3"]
    assert report["criteria"] == plain["criteria"]
    assert [x for x in render(report).splitlines() if " t3" in x and not x.startswith("warning")] == \
        ["task        t3: held back, no numbers"]


def test_the_means_of_a_task_are_those_of_the_engine():
    app = filled(a_run("x-1", "stray"), testing.a_score("x-s", "x-1", value=0.2))
    seen, report = pipeline.look(app, "exp-1"), report_of(app)
    names = ("old", "new", "stray")
    mean, _ = seen.engine.by_task([goals.key_of(seen.engine, n) for n in names], ["t1", "t2", "t3"])
    for j, task in enumerate(report["tasks"]):
        assert task["means"] == {n: float(mean[i, j]) for i, n in enumerate(names)}
        shown = ", ".join(f"{n} {task['means'][n]:.3g}" for n in sorted(names))
        assert f"task        {task['task']}: {shown}" in render(report).splitlines()


def test_the_means_of_a_candidate_that_is_not_listed_are_masked_on_held_back_tasks_too():
    report = report_of(filled(a_run("x-1", "stray"), testing.a_score("x-s", "x-1"), a_run("x-2", "stray", "t3"),
                              testing.a_score("x-t", "x-2"), plan=Plan(blocks=2, held_back=("t3",)), engine=Asked))
    assert [set(t["means"] or ()) for t in report["tasks"]] == [{"old", "new", "stray"}, {"old", "new", "stray"}, set()]
    assert report["tasks"][2] == {"task": "t3", "means": None, "held_back": True}


def test_where_a_candidate_lost_is_by_the_means_that_are_shown():
    truth = Truth({"old": Arm(0.6, 1.0, base=True), "new": Arm(0.5, 1.0, {"prompt": "v2"})},
                  {f"t{i}": 0.0 for i in range(1, 7)})
    report = report_of(filled(truth=truth))
    means = {t["task"]: t["means"] for t in report["tasks"]}
    lost = report["lost_where"]
    assert 0 < len(lost) <= 3 and {w["candidate"] for w in lost} == {"new"}
    assert all(w["by"] == "task" and w["lost"] > 0 for w in lost)
    assert [w["lost"] for w in lost] == sorted((w["lost"] for w in lost), reverse=True)
    for one in lost:
        assert one["lost"] == means[one["where"]]["old"] - means[one["where"]]["new"]
        assert f"lost        new by {one['lost']:.3g} on task {one['where']}" in render(report).splitlines()


def test_with_no_base_nothing_is_lost_and_each_candidate_is_compared_with_all():
    truth = builders.with_arm(testing.a_truth(), "old", base=False)
    report = report_of(filled(truth=truth))
    assert report["lost_where"] == [] and not [c for c in report["candidates"] if c["base"]]
    assert sum(c["sure"] for c in report["candidates"]) == pytest.approx(1.0)


# The effects of parts.


def test_a_thin_engine_shows_no_part_and_all_the_rest():
    thin, full = report_of(filled(engine=testing.thin(fakes.FakeEngine))), report_of(filled())
    assert thin["parts"] == [] and full["parts"]
    assert {k: v for k, v in thin.items() if k not in ("parts", "id")} == \
        {k: v for k, v in full.items() if k not in ("parts", "id")}
    assert not [x for x in render(thin).splitlines() if x.startswith("part ")]


def test_a_fault_of_the_engine_is_not_taken_for_not_built():
    class Broken(fakes.FakeEngine):
        def effects(self):
            raise NotImplementedError("a fault of its own")

    with pytest.raises(NotImplementedError, match="a fault of its own"):
        pipeline.describe_answer(filled(engine=Broken), "exp-1")


# Decisions.


def test_each_decision_shows_whether_it_went_against_its_answer():
    app = an_app()
    answer = testing.play(app, testing.a_truth(), Plan(budget={"runs": 120}), 1)
    assert answer["stop"]["verdict"] == "adopt"
    now = answer["as_of"]
    follows = answers.act_line("adopt", answer, by="ana", at="2027-01-01T00:00:00+00:00", now=now)
    over = answers.act_line("overrule", None, by="bo", at="2027-01-02T00:00:00+00:00", now=now, experiment="exp-1",
                            target=follows["id"])
    against = answers.act_line("keep", answer, by="cy", at="2027-01-03T00:00:00+00:00", now=now)
    assert app.log.append([follows, over, against]).ok
    for report in (report_of(app), report_of(app, None)):
        held = {d["id"]: d for d in report["decisions"]}
        assert [held[x["id"]]["against"] for x in (follows, against)] == [False, True]
        assert held[follows["id"]]["overruled_by"] == over["id"] and held[against["id"]]["overruled_by"] is None
        text = render(report).splitlines()
        assert f"decision    {follows['id']}: adopt new by ana, overruled by {over['id']}" in text
        assert f"decision    {against['id']}: keep by cy, against the answer" in text


# Warnings.


class Talks(fakes.FakeEngine):
    """An engine with a note, a candidate it does not fit, and one it did not look at."""

    def notes(self):
        return ["a stated prior was not used"]

    def misfit(self, key):
        return "its runs are spread too wide" if key == "new" else "not checked"


def test_what_the_engine_says_is_said_as_next_says_it():
    app = filled(a_run("x-1", "stray"), engine=Talks)
    report, answer = report_of(app), pipeline.next_answer(app, "exp-1")
    of_engine = ("engine_note", "misfit", "prior_only")
    mine = [w for w in report["warnings"] if w["code"] in of_engine]
    assert [w["code"] for w in mine] == ["engine_note", "misfit", "prior_only"]
    assert [w for w in mine if w.get("candidate") != "stray"] == \
        [w for w in answer["warnings"] if w["code"] in of_engine]
    assert mine[1]["candidate"] == "new" and mine[2]["candidate"] == "stray"
    said_so = "warning     the model does not fit candidate new: its runs are spread too wide"
    assert said_so in render(report).splitlines()


def test_a_candidate_with_no_run_rests_on_a_prior_alone():
    app = an_app()
    testing.define(app, testing.a_truth(), Plan())
    report = report_of(app)
    assert codes(report) == ["prior_only", "prior_only"]
    assert all(c["own_runs"] == c["priced_runs"] == c["not_asked_runs"] == 0 for c in report["candidates"])
    assert all(c["cost_usd"] is None and c["quality"] is not None for c in report["candidates"])


def test_what_the_store_refused_or_waits_for_is_shown():
    app = filled(testing.a_score("waits", "no-run"), a_run("early", "a", experiment="exp-x"))
    app.log.files["fake.jsonl"] += b"not json\n"
    for experiment in ("exp-1", None):
        report = report_of(app, experiment)
        held = {w["code"]: w for w in report["warnings"]}
        assert {"line_refused", "waiting_run", "waiting_experiment"} <= set(held)
        text = render(report).splitlines()
        for code in ("line_refused", "waiting_run", "waiting_experiment"):
            assert f"warning     {held[code]['text']}" in text and held[code]["hint"]


def test_the_warnings_of_another_experiment_are_not_shown():
    app = filled(a_run("x-1", "stray"))
    testing.define(app, testing.a_truth(), Plan(id="exp-2"))
    assert app.log.append([a_run("y-1", "other-stray", experiment="exp-2")]).ok
    texts = {e: [w["text"] for w in report_of(app, e)["warnings"]] for e in ("exp-1", "exp-2", None)}
    assert any("other-stray" in t for t in texts["exp-2"]) and not any("other-stray" in t for t in texts["exp-1"])
    assert any("x-1" in t for t in texts["exp-1"]) and not any("x-1" in t for t in texts["exp-2"])
    assert any("x-1" in t for t in texts[None]) and any("other-stray" in t for t in texts[None])


# Everything in the log.


def test_with_no_experiment_it_lists_them_with_their_counts():
    app = filled(testing.a_row("alone-1"), testing.a_row("alone-2"))
    testing.define(app, testing.a_truth(), Plan(id="exp-2"))
    report = report_of(app, None)
    assert report["experiment"] is None and report["fit"] is None and report["budget"] is None
    assert [(e["id"], e["runs"]) for e in report["numbers"]["experiments"]] == [("exp-1", 12), ("exp-2", 0)]
    assert report["numbers"]["runs"] == 2
    assert [report[m] for m in ("candidates", "tasks", "criteria", "lost_where", "parts")] == [[]] * 5
    one = report_of(app)["rests_on"]
    assert report["rests_on"]["experiments"]["exp-1"]["own_runs"] == \
        sum(c["own_runs"] for c in one["candidates"].values())
    text = render(report).splitlines()
    assert "holds       experiment exp-1: 12 runs" in text and "holds       experiment exp-2: 0 runs" in text
    assert "holds       2 runs that name no experiment; the belief of an experiment uses none of them" in text
    assert not report["warnings"]


def test_runs_of_no_experiment_are_said_only_when_there_are_some():
    assert "name no experiment" not in render(report_of(filled(), None))
    assert "name no experiment" not in render(report_of(filled(testing.a_row("alone"))))


def test_an_empty_log_has_a_report():
    report = report_of(an_app(), None)
    assert (report["numbers"]["experiments"], report["numbers"]["runs"], report["warnings"]) == ([], 0, [])
    assert report["numbers"]["was_right"]["decisions"] == [] and more(report) == ""
    assert render(report).startswith("experiment  everything in the log\n")


# It only reads.


def test_it_changes_nothing_it_was_given():
    app = filled(a_run("x-1", "stray"))
    seen = pipeline.look(app, "exp-1")
    before, stamp = list(seen.state.warnings), app.log.stamp()
    first = app.describer.describe(seen.experiment, seen.engine, seen.state)
    for task in first["tasks"]:
        task["means"].clear()
    first["candidates"].clear()
    again = app.describer.describe(seen.experiment, seen.engine, seen.state)
    assert again["candidates"] and all(t["means"] for t in again["tasks"])
    assert seen.state.warnings == before and app.log.stamp() == stamp


def test_every_number_is_plain():
    def walk(value):
        if isinstance(value, dict):
            for held in value.values():
                yield from walk(held)
        elif isinstance(value, (list, tuple)):
            for held in value:
                yield from walk(held)
        else:
            yield value

    report = report_of(filled(a_run("x-1", "stray")))
    assert not [x for x in walk(report) if isinstance(x, (np.generic, np.ndarray))]


@pytest.mark.parametrize("name", kit.names())
def test_the_scenarios_of_the_kit_pass(name, tmp_path):
    result = kit.run(kit.load(name), an_app(), tmp_path)
    assert result.ok, result.problems
    assert result.reports
