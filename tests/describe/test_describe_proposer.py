"""`describe --for proposer`: where each candidate lost, by task and by criterion, and the effect of each part."""

import json
import re
from dataclasses import replace

import pytest

from loopmath import cmd
from loopmath.app import INTERFACES, build
from loopmath.contracts import answers, builders, fakes, pipeline, testing
from loopmath.contracts.builders import Plan
from loopmath.contracts.interfaces import NotBuilt
from loopmath.describe import FullDescriber
from loopmath.describe.text import proposer
from loopmath.output import EXIT_USER

TRUTH = builders.with_arm(
    builders.with_arm(testing.a_truth(criteria={"tone": 0.05, "facts": -0.05}, judges={"j1": builders.Reader()},
                                      tasks={"t1": -0.1, "t2": 0.0, "t3": 0.1, "t4": 0.05}),
                      "worse", quality=0.3, usd=2.0, parts={"prompt": "v3", "tool": "off"}),
    "unpriced", quality=0.55, usd=None, parts={"prompt": "v1", "tool": "on"})
PLAN = Plan(blocks=3, held_back=("t4",))


class Pools(fakes.FakeDesigner):
    """A designer that gives `twin` the key of `new`."""

    def design(self, experiment, observed):
        plain = super().design(experiment, observed)
        keys = {n: "new" if n == "twin" else k for n, k in plain.keys.items()}
        return replace(plain, keys=keys, listed=tuple(n for n in plain.listed if n != "twin"))


def an_app(truth=TRUTH, plan=PLAN, extra=(), **use):
    app = build({**dict.fromkeys(INTERFACES, "fake"), "describer": FullDescriber, **use})
    assert builders.build_log(truth, plan, 1).put(app.log).ok and app.log.append(list(extra)).ok
    return app


def both(app, experiment="exp-1"):
    """The report and its short text."""
    report = pipeline.describe_answer(app, experiment)
    assert not answers.describe_problems(report)
    return report, proposer(report)


def fixed(value):
    return f"{value:.3f}"


def lines(text, label):
    return [x[12:] for x in text.splitlines() if x.startswith(f"{label} ")]


def test_it_holds_every_effect_and_its_range():
    report, text = both(an_app())
    assert {(p["part"], p["value"]) for p in report["parts"]} == \
        {("prompt", "v1"), ("prompt", "v2"), ("prompt", "v3"), ("tool", "on"), ("tool", "off")}
    assert lines(text, "part") == [f"{p['part']}={p['value']}: {fixed(p['effect'])} ({fixed(p['lo'])} to {fixed(p['hi'])})"
                                   for p in report["parts"]]
    for p in report["parts"]:
        assert p["lo"] < p["effect"] < p["hi"]


def test_the_effects_are_the_engines():
    app = an_app()
    seen, (report, _) = pipeline.look(app, "exp-1"), both(app)
    assert report["parts"] == seen.engine.effects()


class Odd(fakes.FakeEngine):
    """An engine whose effects are hard to print."""

    def effects(self):
        return [{"part": "p", "value": "two\nlines  here", "effect": -0.0001, "sd": 0.1, "lo": -12.5, "hi": 0.0004},
                {"part": "q", "value": True, "effect": 1e-9, "sd": 0.0, "lo": 0.0, "hi": 1.0}]


def test_an_effect_is_one_line_and_no_number_is_a_minus_0():
    _, text = both(an_app(engine=Odd))
    assert lines(text, "part") == ["p=two lines here: 0.000 (-12.500 to 0.000)", "q=True: 0.000 (0.000 to 1.000)"]


class Thin(fakes.FakeEngine):
    def effects(self):
        raise NotBuilt("the thin engine has no effects")


def test_with_no_effects_it_says_so():
    report, text = both(an_app(engine=Thin))
    assert report["parts"] == [] and lines(text, "part") == ["no part has an effect yet"]


def test_it_holds_where_each_candidate_lost_by_task_and_by_criterion():
    report, text = both(an_app())
    by_task = {t["task"]: t["means"] for t in report["tasks"] if t["means"] is not None}
    by_criterion = {c["criterion"]: c["means"] for c in report["criteria"]}
    assert set(by_task) == {"t1", "t2", "t3"} and set(by_criterion) == {"facts", "tone"}
    want = []
    for by, rows in (("task", by_task), ("criterion", by_criterion)):
        for name in ("new", "worse", "unpriced"):
            lost = sorted(((m["old"] - m[name], where) for where, m in rows.items()), key=lambda x: (-x[0], x[1]))
            want += [{"candidate": name, "by": by, "where": where, "lost": x} for x, where in lost if x > 0]
    assert report["lost_where"] == want
    assert {(w["candidate"], w["by"], w["where"]) for w in want} >= \
        {("worse", by, where) for by, rows in (("task", by_task), ("criterion", by_criterion)) for where in rows}
    assert lines(text, "lost") == [f"{w['candidate']} by {fixed(w['lost'])} on {w['by']} {w['where']}" for w in want]


def test_where_it_lost_by_criterion_is_by_the_readings():
    rows = [testing.a_row(f"x-{arm}-{i}", experiment="exp-1", arm=arm, task_id="t1")
            for arm in ("old", "worse") for i in range(2)]
    read = [testing.a_score(f"s-{arm}-{i}-{c}", f"x-{arm}-{i}", criterion=c, value=v)
            for arm, held in (("old", {"facts": 0.9, "tone": 0.4}), ("worse", {"facts": 0.6, "tone": 0.5}))
            for i in range(2) for c, v in held.items()]
    app = build({**dict.fromkeys(INTERFACES, "fake"), "describer": FullDescriber})
    testing.define(app, TRUTH, PLAN)
    assert app.log.append([*rows, *read]).ok
    report, _ = both(app)
    assert [(w["candidate"], w["where"], pytest.approx(w["lost"])) for w in report["lost_where"]
            if w["by"] == "criterion"] == [("worse", "facts", pytest.approx(0.3))]


def test_only_the_worst_three_of_each_kind_are_named():
    criteria = {f"c{i}": 0.0 for i in range(5)}
    truth = builders.with_arm(testing.a_truth(criteria=criteria, tasks={f"t{i}": 0.0 for i in range(6)}), "new", quality=0.1)
    report, _ = both(an_app(truth, Plan(blocks=3)))
    for by in ("task", "criterion"):
        lost = [w["lost"] for w in report["lost_where"] if w["by"] == by]
        assert len(lost) == 3 and lost == sorted(lost, reverse=True)


def test_with_no_criterion_there_is_none_to_lose_on():
    report, text = both(an_app(builders.with_arm(testing.a_truth(), "new", quality=0.1), Plan(blocks=3)))
    assert {w["by"] for w in report["lost_where"]} == {"task"} and "criterion" not in text


def test_a_held_back_task_is_counted_and_not_named():
    secret = builders.with_arm(TRUTH, "worse", quality=0.1)
    report, text = both(an_app(secret, Plan(blocks=3, held_back=("t2", "t4"))))
    assert lines(text, "held back") == ["2 tasks, which show no numbers"]
    assert not re.search(r"\bt[24]\b", text) and re.search(r"\bt[13]\b", text)
    assert {w["where"] for w in report["lost_where"] if w["by"] == "task"} <= {"t1", "t3"}


def test_no_held_back_tasks_is_no_line():
    _, text = both(an_app(plan=Plan(blocks=3)))
    assert "held back" not in text


def test_the_readings_of_held_back_tasks_move_no_criterion():
    extra = [testing.a_row("x-1", experiment="exp-1", arm="worse", task_id="t4"),
             *(testing.a_score(f"s-{c}", "x-1", criterion=c, value=1.0) for c in ("facts", "tone"))]
    plain, more = (both(an_app(extra=x))[0] for x in ((), extra))
    assert plain["criteria"] == more["criteria"]
    assert [w for w in plain["lost_where"] if w["by"] == "criterion"] == \
        [w for w in more["lost_where"] if w["by"] == "criterion"]


def test_a_candidate_is_a_line_with_its_parts_and_a_missing_cost_is_not_0():
    report, text = both(an_app(extra=[testing.a_row("x-1", experiment="exp-1", arm="ghost", status="failed")]))
    held = {c["name"]: c for c in report["candidates"]}
    said = {x.split(" ")[0].rstrip(":"): x for x in lines(text, "candidate")}
    assert set(said) == set(held) == {"old", "new", "worse", "unpriced", "ghost"}
    for name, c in held.items():
        if c["quality"] is not None:
            q = c["quality"]
            assert f"quality {fixed(q['mean'])} ({fixed(q['lo'])} to {fixed(q['hi'])})" in said[name]
        assert f"{c['own_runs']} runs of its own ({c['priced_runs']} with dollars" in said[name]
        assert all(f"{p}={v}" in said[name] for p, v in c["parts"].items())
        assert (f"sure {fixed(c['sure'])}" in said[name]) if c["sure"] is not None else "sure" not in said[name]
    assert "cost unknown" in said["unpriced"] and "cost unknown" in said["ghost"] and " 0 USD" not in text
    assert f"cost {held['new']['cost_usd']['mean']:,.4g} USD" in said["new"]
    assert said["old"].startswith("old (base): ") and said["ghost"].startswith("ghost (not listed): quality unknown")


def test_it_says_which_runs_nobody_asked_for_and_which_fit_it_came_from():
    app = build({**dict.fromkeys(INTERFACES, "fake"), "describer": FullDescriber})
    testing.define(app, testing.a_truth(), Plan(blocks=3))
    for i, arm in enumerate(("old", "new")):
        assert app.log.append([testing.a_row(f"x-{i}", experiment="exp-1", arm=arm, task_id="t1", cost={"usd": 1.0}),
                               testing.a_score(f"s-{i}", f"x-{i}", value=0.5 + i / 10)]).ok
    report, text = both(app)
    assert [c["not_asked_runs"] for c in report["candidates"]] == [1, 1]
    said = lines(text, "candidate")
    assert len(said) == 2 and all("1 runs of its own (1 with dollars, 1 not asked for)" in x for x in said)
    assert lines(text, "fit") == [f"{report['fit']['engine']}, {report['fit']['kind']}"] and report["fit"]["kind"] == "quick"


def test_it_says_what_is_pooled_and_what_rests_on_a_prior_alone():
    app = build({**dict.fromkeys(INTERFACES, "fake"), "describer": FullDescriber, "designer": Pools})
    testing.define(app, builders.with_arm(testing.a_truth(), "twin", quality=0.7, parts={"prompt": "v2"}), Plan())
    report, text = both(app)
    new = next(x for x in lines(text, "candidate") if x.startswith("new"))
    assert "pooled with twin" in new and "a prior alone" in new


def test_it_says_which_runs_count_in_another_way():
    app = an_app(extra=[testing.a_row("x-1", experiment="exp-1", arm="ghost", status="failed"),
                        testing.a_row("x-2", experiment="exp-1", arm="old", task_id="t1", status="failed")])
    report, text = both(app)
    assert report["rests_on"]["failed"] == 2
    assert lines(text, "other runs") == [", ".join(f"{n} {w.replace('_', ' ')}" for w, n in sorted(
        (w, n) for w, n in report["rests_on"].items() if w != "candidates" and n))]


def test_a_free_candidate_costs_0():
    _, text = both(an_app(builders.with_arm(testing.a_truth(), "free", quality=0.5, usd=0.0, parts={"m": "x"}),
                          Plan(blocks=3)))
    assert next(x for x in lines(text, "candidate") if x.startswith("free")).count("cost 0 USD") == 1


class Doubts(fakes.FakeEngine):
    def misfit(self, key):
        return f"the model misses {key}" if key == "worse" else None


def test_it_says_what_the_model_does_not_fit():
    report, text = both(an_app(engine=Doubts))
    flags = [w["text"] for w in report["warnings"] if w["code"] == "misfit"]
    assert flags and lines(text, "misfit") == flags


def test_it_ends_with_the_answer_it_is_made_from():
    report, text = both(an_app())
    assert text.splitlines()[-1] == f"answer      {report['id']}" and text.splitlines()[0].endswith("exp-1, for a proposer")


# The command.


@pytest.fixture
def tell(capsys, tmp_path):
    def run(app, *argv, code=0):
        capsys.readouterr()
        assert cmd.main(["describe", *argv], app) == code
        out = capsys.readouterr()
        return out.out if code == 0 else out.err

    return run


def test_the_command_prints_it_and_the_json_is_the_whole_report(tell):
    app = an_app()
    report, text = both(app)
    assert tell(app, "--experiment", "exp-1", "--for", "proposer") == text
    assert tell(app, "--for", "proposer") == text  # it is the only experiment there is
    assert json.loads(tell(app, "--for", "proposer", "--json")) == json.loads(json.dumps(report))
    assert tell(app, "--experiment", "exp-1", "--json") == tell(app, "--for", "proposer", "--json")


def test_it_is_about_one_experiment(tell):
    app = an_app()
    testing.define(app, testing.a_truth(), Plan(id="exp-2"))
    assert "name the experiment" in tell(app, "--for", "proposer", code=EXIT_USER)
    assert tell(app, "--experiment", "exp-2", "--for", "proposer").startswith("experiment  exp-2, for a proposer\n")
    assert tell(app).startswith("experiment  everything in the log\n")


def test_on_an_empty_log_it_says_what_to_do(tell):
    app = build({**dict.fromkeys(INTERFACES, "fake"), "describer": FullDescriber})
    assert "define one first" in tell(app, "--for", "proposer", code=EXIT_USER)


def test_before_the_first_run_it_says_what_is_known(tell):
    app = build({**dict.fromkeys(INTERFACES, "fake"), "describer": FullDescriber})
    testing.define(app, TRUTH, PLAN)
    text = tell(app, "--for", "proposer")
    assert "cost unknown" in text and "0 runs of its own" in text and " 0 USD" not in text
