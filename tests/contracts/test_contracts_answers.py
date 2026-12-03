"""The answers: one object, the text printed from it, and what is recorded when somebody acts on one."""

import dataclasses
import json
import math
import random
import re
from functools import partial

import pytest

from loopmath.app import build
from loopmath.contracts import answers, builders, goals, lines, pipeline, printing, testing
from loopmath.contracts import fakes as fakes_
from loopmath.contracts import state as st
from loopmath.contracts.canon import canonical
from loopmath.contracts.testing import a_row, a_score, an_experiment
from test_contracts_goals import Hand

GOALS = [{"kind": "best_under_cost"}, {"kind": "best_under_cost", "cost_cap_usd": 0.5},
         {"kind": "cheapest_within_margin", "margin": 0.1}, {"kind": "cost_per_accepted", "accept_at": 1}]


def fakes(**use):
    from loopmath.app import INTERFACES

    return build({**dict.fromkeys(INTERFACES, "fake"), **use})


class Full(Hand):
    """A belief written by hand, with everything an answer reads."""

    def misfit(self, key):
        return "not checked"

    def notes(self):
        return []


def drawn(seed):
    """A random answer of `next`: any goal, any verdict, any action."""
    rng = random.Random(seed)
    names = ["old", "new", "newer"][:rng.choice([2, 3])]
    base = rng.choice(["old", None])
    exp = an_experiment(candidates=[{"name": n, "base": n == base} for n in names],
                        goal={"score": "quality", **rng.choice(GOALS)},
                        budget={"runs": 40, "usd": rng.choice([None, 10.0])})
    level = {n: rng.choice([0.1, 0.5, 0.9]) for n in names}
    q = {n: [min(1.0, max(0.0, v + rng.choice([0, 0.3, -0.3]))) for _ in range(rng.choice([1, 3]))]
         for n, v in level.items()}
    c = {n: [rng.choice([0.1, 0.4, 2.0, math.nan])] for n in names}
    engine = Full(q, c, runs={n: rng.choice([0, 3, 9]) for n in names},
                  priced={n: rng.choice([0, 3]) for n in names}, price=rng.choice([None, 0.2]))
    state = st.LoopState(exp.id, {"log": f"sha256:{seed:064x}", "prices": "0" * 64, "software": "1", "files": []})
    state.spent.runs_usd = rng.choice([0.0, 9.9])
    found = goals.verdict(engine, exp, state, ended=rng.choice([None, "no run is worth its price"]))
    if found is not None:
        return answers.next_answer(exp, engine, state, action="stop", stop=found)
    if rng.random() < 0.3:
        return answers.next_answer(exp, engine, state, action="wait",
                                   wait={"reason": "scores are not in yet", "blocking": ["r-1"]})
    runs = [st.hand_out(exp, state, (n, "t1", "t1#1")) for n in names]
    return answers.next_answer(exp, engine, state, action="run", runs=runs)


def test_the_text_says_what_the_object_says():
    seen = {}
    for seed in range(200):
        answer = drawn(seed)
        assert answers.next_problems(answer) == [], seed
        text = printing.render(answer)
        said = re.findall(r"^verdict +(\w+)$", text, re.M)
        assert said == ([answer["stop"]["verdict"]] if answer["stop"] else [])
        assert re.findall(r"^action +(\w+)$", text, re.M) == [answer["action"]]
        if answer["stop"] and answer["stop"]["candidate"]:
            assert re.findall(r"^candidate +(.+)$", text, re.M) == [answer["stop"]["candidate"]]
        for word in goals.VERDICTS:
            assert (re.search(rf"^verdict +{word}$", text, re.M) is not None) == bool(
                answer["stop"] and answer["stop"]["verdict"] == word)
        for run in answer["runs"]:
            assert run["id"] in text
        assert answer["id"] in text and printing.render(json.loads(canonical(answer))) == text
        seen[said[0] if said else answer["action"]] = seen.get(said[0] if said else answer["action"], 0) + 1
    assert set(seen) == {*goals.VERDICTS, "run", "wait"}, seen


def test_every_answer_has_what_it_rests_on_and_null_dollars_have_a_reason():
    for seed in range(60):
        answer = drawn(seed)
        assert set(answer["rests_on"]["candidates"]) <= {"old", "new", "newer"} and answer["rests_on"]["candidates"]
        for member in ("value", "price_usd"):
            assert answer[member]["usd"] is not None or answer[member]["why"]


def test_the_value_says_why_it_is_not_there():
    app = fakes()
    testing.define(app, testing.a_truth(), builders.Plan())
    assert "no dollars for a point" in pipeline.next_answer(app, "exp-1")["value"]["why"]
    app = fakes()
    testing.define(app, testing.a_truth(), builders.Plan(more={"usd_per_point": 2}))
    answer = pipeline.next_answer(app, "exp-1")
    assert answer["value"]["usd"] is not None or "does not work out" in answer["value"]["why"]


def test_an_answer_is_sealed():
    answer = drawn(1)
    assert answers.seal(answer)["id"] == answer["id"] and answer["id"].startswith("ans_")
    for change in ({"action": "stop"}, {"experiment": "exp-2"}, {"warnings": []}, {"runs": []}, {"extra": 1}):
        other = {**answer, **change}
        if other != answer:
            assert answers.answer_problems(other)
    assert answers.answer_problems(None) and answers.answer_problems({"schema": "x"})


def test_the_same_snapshot_gives_the_same_bytes():
    apps = []
    for _ in range(2):
        app = fakes()
        testing.define(app, testing.a_truth(), builders.Plan())
        for minute, run in enumerate(pipeline.next_answer(app, "exp-1")["runs"]):
            app.log.append(builders.draw_run(testing.a_truth(), builders.Plan(), {**run, "experiment": "exp-1"}, 1,
                                             minute).lines)
        app.log.writer = "w1"
        apps.append(app)
    one, two = (pipeline.next_answer(a, "exp-1") for a in apps)
    plain = lambda a: canonical({k: v for k, v in a.items() if k not in ("as_of", "id")})  # noqa: E731
    assert plain(one) == plain(two)
    assert canonical(pipeline.next_answer(apps[0], "exp-1")) == canonical(one)


def two_logs(lines_, attached):
    """The same lines in one file, in two files, and in two files the other way round."""
    made = []
    for split in ((lines_,), (lines_[::2], lines_[1::2]), (lines_[1::2][::-1], lines_[::2][::-1])):
        app = fakes()
        for data in attached.values():
            app.log.attach(data)
        for i, part in enumerate(split):
            app.log.files[f"{'zyx'[i]}.jsonl"] = b"".join(lines.to_bytes(x) for x in part)
        made.append(app)
    return made


def test_a_log_split_over_files_gives_the_same_answers():
    truth, plan = testing.a_truth(late=0.2, failed=0.1), builders.Plan(blocks=3, held_back=("t3",))
    built = builders.build_log(truth, plan, 5)
    every = built.lines + built.late
    apps = two_logs(every, built.files)
    for ask in (lambda a: pipeline.next_answer(a, "exp-1"), lambda a: pipeline.describe_answer(a, "exp-1"),
                lambda a: pipeline.describe_answer(a, None)):
        found = [ask(a) for a in apps]
        assert len({f["as_of"]["log"] for f in found}) == 3
        assert len({canonical({k: v for k, v in f.items() if k not in ("as_of", "id")}) for f in found}) == 1


def test_two_experiments_never_share_an_answer():
    app = fakes()
    one, two = builders.Plan(), builders.Plan(id="exp-2")
    for plan in (one, two):
        testing.define(app, testing.a_truth(), plan)
    first = pipeline.next_answer(app, "exp-1")
    second = pipeline.next_answer(app, "exp-2")
    assert first["experiment"] == "exp-1" and second["experiment"] == "exp-2" and first["id"] != second["id"]
    assert pipeline.next_answer(app, "exp-1") == first and pipeline.next_answer(app, "exp-2") == second
    assert not {r["id"] for r in first["runs"]} & {r["id"] for r in second["runs"]}
    assert pipeline.describe_answer(app, "exp-1")["experiment"] == "exp-1"
    assert pipeline.describe_answer(app, "exp-2")["experiment"] == "exp-2"


def test_the_key_of_a_cached_answer():
    as_of = {"log": "l", "prices": "p", "software": "s", "files": []}
    base = ("next", "exp-1", {}, {"engine": "e"}, as_of)
    keys = {answers.key(*base)}
    for i, other in enumerate(("describe", "exp-2", {"check": True}, {"engine": "f"}, {**as_of, "log": "m"})):
        keys.add(answers.key(*base[:i], other, *base[i + 1:]))
    for member in ("prices", "software"):
        keys.add(answers.key(*base[:4], {**as_of, member: "other"}))
    assert len(keys) == 8
    assert answers.key(*base[:4], {**as_of, "files": [{"name": "x", "lines": 1}]}) == answers.key(*base)


def looked(*lines_):
    """A look at an experiment on the fakes, with some lines in its log."""
    app = build()
    testing.define(app, testing.a_truth(criteria={"accuracy": 0.0}), builders.Plan())
    assert app.log.append(list(lines_)).ok
    return app, pipeline.look(app, "exp-1")


def a_run(ident, arm, value=None, **more):
    row = a_row(ident, experiment="exp-1", arm=arm, **more)
    return [row] if value is None else [row, a_score(f"s-{ident}", ident, criterion="accuracy", value=value)]


def test_next_and_describe_show_the_same_dollars_left_while_runs_are_taken():
    exp = an_experiment(budget={"runs": 40, "usd": 10.0})
    engine = Full({"old": [0.5], "new": [0.6]}, {"old": [0.4], "new": [0.4]}, runs={"old": 3, "new": 3},
                  priced={"old": 3, "new": 3}, price=0.2)
    state = st.LoopState(exp.id, {"log": "sha256:" + "0" * 64, "prices": "0" * 64, "software": "1", "files": []})
    state.spent.runs_usd = 2.0
    state.decisions = [{"id": "d-1", "experiment": exp.id, "did": "take", "by": "a", "at": "2026-11-02T00:00:00+00:00",
                        "runs": [{"id": "r-1", "arm": "new"}],
                        "answer": {"numbers": {"planned_usd": {"new": 1.25}}, "price_usd": {"usd": 1.25}}}]
    state.takes = st.Takes(held={("new", "t1", "t1#1"): ["r-1"]})
    asked = answers.next_answer(exp, engine, state, action="wait", wait={"reason": "runs are out", "blocking": ["r-1"]})
    told = answers.describe_answer(exp, engine, state, candidates=[], tasks=[], criteria=[], lost_where=[], parts=[])
    assert asked["budget"] == told["budget"] == {"runs": 40, "usd": 10.0, "runs_left": 39, "usd_left": 6.75}
    assert goals.left(exp, state) == {**asked["budget"], "usd_left": 8.0}, "`left` takes off only what was paid"


def test_the_mean_of_a_criterion_is_over_the_runs_the_belief_uses():
    _, seen = looked(*a_run("good", "new", 0.8), *a_run("bad", "new", 0.0, status="failed"),
                     *a_run("off", "new", 0.0, task_id="t9"), *a_run("x-1", "stray", 0.2), *a_run("x-2", "stray", 0.4),
                     *a_run("a-1", "also", 1.0), *a_run("o-1", "old", 0.5))
    means, = answers.criteria_means(seen.experiment, seen.state)
    assert means["criterion"] == "accuracy"
    assert list(means["means"].items()) == [("old", 0.5), ("new", 0.8), ("also", 1.0), ("stray", pytest.approx(0.3))]


def test_the_warning_about_runs_nobody_asked_for_says_how_many_the_belief_uses():
    lines_ = [*a_run("g-1", "new", 0.8), *a_run("g-2", "new", 0.6, pair="t1#2"), *a_run("bare", "new", pair="t1#3"),
              *a_run("bad", "new", 0.0, status="failed", pair="t1#4"), *a_run("x-1", "stray", 0.2)]
    app, seen = looked(*lines_)
    handed = [r for r in seen.engine.rows if not r.asked] if hasattr(seen.engine, "rows") else None
    for answer in (pipeline.next_answer(app, "exp-1"), pipeline.describe_answer(app, "exp-1")):
        warning, = (w for w in answer["warnings"] if w["code"] == "run_not_asked")
        assert (warning["count"], warning["used"]) == (5, 3)
        assert warning["text"] == "runs of exp-1 that were not asked for: 5; the belief uses 3 of them"
        assert f"warning     {warning['text']}" in printing.render(answer).splitlines()
    assert handed is None or len(handed) == 3
    before, = (w for w in st.loop_state(app.store, seen.experiment).warnings if w["code"] == "run_not_asked")
    assert (before["count"], before["used"]) == (5, 3)


def test_the_text_of_describe_says_in_plain_words_what_is_no_fault():
    """Asked for by lane `describe`: `sure unknown` under the base and `misfit not checked` under every candidate read
    as faults, and the runs that name no experiment were in the JSON alone."""
    app, _ = looked(*a_run("g-1", "new", 0.2), a_row("alone-1"), a_row("alone-2"))
    report = pipeline.describe_answer(app, "exp-1")
    text = printing.render(report).splitlines()
    base = text[text.index("candidate   old (base)") + 1:text.index("candidate   new")]
    assert "  sure      the base, which the others are held against" in base
    assert all(c["misfit"] == "not checked" for c in report["candidates"])
    assert not [x for x in text if x.startswith("  misfit")]
    assert text.count("misfit      this engine does not check how well a candidate fits") == 1
    odd = {**report, "candidates": [{**report["candidates"][0], "misfit": None},
                                    {**report["candidates"][1], "misfit": "its runs disagree"}]}
    assert [x for x in printing.render(odd).splitlines() if "misfit" in x] == ["  misfit    its runs disagree"]
    assert not [x for x in text if "name no experiment" in x]
    everything = pipeline.describe_answer(app, None)
    assert everything["numbers"]["runs"] == 2
    assert not [w for w in everything["warnings"] if "no experiment" in w["text"]]  # a count, and no warning
    assert "holds       2 runs that name no experiment; the belief of an experiment uses none of them" in \
        printing.render(everything).splitlines()
    # A report on everything has no goal, so a candidate in it has no `sure` line: `sure unknown` read as a fault.
    shown = {**everything, "candidates": [{**report["candidates"][1], "sure": None}]}
    said = printing.render(shown).splitlines()
    assert "candidate   new" in said and not [x for x in said if x.startswith("  sure")]


def test_what_the_engine_has_to_say_is_the_same_in_next_and_in_describe():
    exp = an_experiment()

    class Says(Hand):
        def notes(self):
            return ["one part could not be fitted"]

        def misfit(self, key):
            return {"new": "its runs disagree", "old": "not checked"}[key]

        def support(self, key):
            return {**super().support(key), "prior_only": key == "old"}

    said = answers.engine_says(Says({"old": [0.5], "new": [0.7]}), exp.names)
    assert exp.names == ("old", "new")
    assert [(w["code"], w.get("candidate")) for w in said] == \
        [("engine_note", None), ("prior_only", "old"), ("misfit", "new")]
    assert answers.engine_says(Says({"old": [0.5], "new": [0.7]}), []) == said[:1]


def test_the_text_of_an_answer_names_its_fit_and_the_runs_of_a_candidate_that_is_not_listed():
    app, _ = looked(*a_run("g-1", "new", 0.2))
    report, answer = pipeline.describe_answer(app, "exp-1"), pipeline.next_answer(app, "exp-1")
    for one in (report, answer):
        assert f"fit         {one['fit']['engine']}, {one['fit']['kind']}" in printing.render(one).splitlines()
    other = {**report["candidates"][-1], "base": False, "listed": False}  # as a describer gives one it found in the runs
    more = [{**other, "name": "ghost", "not_asked_runs": 1}, {**other, "name": "stray", "not_asked_runs": 2},
            {**other, "name": "bare"}]
    text = printing.render({**report, "candidates": [*report["candidates"], *more]}).splitlines()
    for name, runs in (("stray", 2), ("ghost", 1), ("bare", None)):
        at = text.index(f"candidate   {name} (not listed)")
        block = text[at + 1:next(i for i in range(at + 1, len(text)) if not text[i].startswith("  "))]
        assert [x for x in block if x.startswith("  runs")] == \
            ([] if runs is None else [f"  runs      {runs}, none of them asked for"])
    listed = text[text.index("candidate   new") + 1:text.index("candidate   ghost (not listed)")]
    assert not [x for x in listed if x.startswith("  runs")]
    everything = pipeline.describe_answer(app, None)
    assert everything["fit"] is None and not [x for x in printing.render(everything).splitlines() if x[:3] == "fit"]


class Moving(fakes_.FakeStore):
    """A store that another call on the same application moves at one chosen moment, as a second thread would."""

    arm = None

    def _now(self, window):
        arm = type(self).arm
        if arm and arm["window"] == window:
            type(self).arm = None
            return arm

    def cached(self, key):
        out = super().cached(key)
        arm = self._now("an older refresh lands after the lookup")
        if arm:
            self._folded = arm["old"]
        return out

    def decisions(self, experiment):
        out = super().decisions(experiment)
        arm = self._now("a newer refresh lands between the runs and the stamp")
        if arm:
            arm["correct"]()
            self.refresh(arm["app"].log, arm["table"])
        return out

    def runs(self, experiment):
        arm = self._now("an older state for the runs alone")
        if not arm:
            return super().runs(experiment)
        now, self._folded = self._folded, arm["old"]
        out = super().runs(experiment)
        self._folded = now
        return out


ASKED = {"next": pipeline.next_answer, "describe": pipeline.describe_answer}


def moving(tmp_path):
    """An application with a few scored runs, the state its store is at, and a correction of one score."""
    app = build({"store": Moving, "log": "fake"}, home=tmp_path / "home")
    testing.define(app, testing.a_truth(criteria={"accuracy": 0.0}), builders.Plan())
    assert app.log.append([*a_run("g-1", "new", 0.2), *a_run("o-1", "old", 0.5)]).ok
    table = pipeline.refresh(app)

    def correct():
        late = {**a_score("s-late", "g-1", criterion="accuracy", value=0.9, replaces="s-g-1"),
                "at": "2026-12-01T00:00:00+00:00"}
        assert app.log.append([late]).ok

    return app, {"old": app.store._folded, "app": app, "table": table, "correct": correct}


def fresh(app, what):
    """The same question to an application of its own on the same log."""
    return ASKED[what](build({"log": lambda folders: app.log}), "exp-1")


@pytest.mark.parametrize("what", ["next", "describe"])
@pytest.mark.parametrize("window, corrected", [
    ("an older refresh lands after the lookup", True), ("a newer refresh lands between the runs and the stamp", False),
    ("an older state for the runs alone", True)])
def test_an_answer_is_of_the_state_of_its_key_though_the_store_moves_meanwhile(tmp_path, what, window, corrected):
    """Found by the review of lane score: an answer of an older state was kept under the newer stamp, and served."""
    app, arm = moving(tmp_path)
    if corrected:
        arm["correct"]()
    Moving.arm = {**arm, "window": window}
    try:
        second = ASKED[what](app, "exp-1")
        assert Moving.arm is None, "the window was not reached"
    finally:
        Moving.arm = None
    third, new = ASKED[what](app, "exp-1"), fresh(app, what)
    assert second["as_of"]["log"] == third["as_of"]["log"] == new["as_of"]["log"]
    assert canonical(second) == canonical(third) == canonical(new)


@pytest.mark.parametrize("what", ["next", "describe"])
def test_a_kept_answer_of_another_state_is_not_served(tmp_path, what):
    app, arm = moving(tmp_path)
    old = ASKED[what](app, "exp-1")
    arm["correct"]()
    pipeline.refresh(app)
    app.store.cache(pipeline.key_of(app, what, "exp-1"), old)
    got = ASKED[what](app, "exp-1")
    assert got["as_of"]["log"] != old["as_of"]["log"] and canonical(got) == canonical(fresh(app, what))


@pytest.mark.parametrize("ask", [("next", "--experiment", "exp-1"), ("describe", "--experiment", "exp-1"),
                                 ("describe",)])
def test_a_store_that_never_stands_still_gives_no_answer_and_says_so(tmp_path, capsys, ask):
    from loopmath import cmd

    class Restless(fakes_.FakeStore):
        moves = 0

        def runs(self, experiment):
            out = super().runs(experiment)
            type(self).moves += 1
            stamp = {**self._folded.as_of, "log": f"sha256:{type(self).moves:064d}"}
            self._folded = dataclasses.replace(self._folded, as_of=stamp)
            return out

    app = build({"store": Restless, "log": "fake", "policy": "fake", "describer": "fake"}, home=tmp_path / "home")
    testing.define(app, testing.a_truth(), builders.Plan())
    with pytest.raises(pipeline.Moved):
        (pipeline.next_answer if ask[0] == "next" else pipeline.describe_answer)(app, ask[-1] if ask[1:] else None)
    assert cmd.main([*ask, "--json"], app=app) == 4
    said = json.loads(capsys.readouterr().out)
    assert said["schema"] == "loopmath.error/1" and "the log moved 3 times" in said["error"]
    assert said["hint"] == "try again"
    assert not [k for k in app.store._answers], "nothing is kept of a state that did not stand still"


def test_the_pipeline_says_under_which_key_it_keeps_an_answer(tmp_path):
    app = build({"log": fakes_.FakeLog, "store": fakes_.FakeStore}, home=tmp_path / "h")
    testing.play(app, testing.a_truth(), builders.Plan(budget={"runs": 120}), 1)
    asked = {"next": pipeline.next_answer(app, "exp-1"), "describe": pipeline.describe_answer(app, "exp-1")}
    for what, answer in asked.items():
        assert app.store.cached(pipeline.key_of(app, what, "exp-1")) == answer
    assert pipeline.key_of(app, "next", "exp-1") != pipeline.key_of(app, "describe", "exp-1")
    assert app.store.cached(pipeline.key_of(app, "next", "exp-1", {"check": True})) is None


class Low(fakes_.FakeScorer):
    """Gives every run the same quality."""

    def score(self, given):
        found = super().score(given)
        same = {r: (0.5, sd) for r, (_, sd) in found.quality.items()}
        return type(found)(same, found.cut, found.skipped, found.judges)


def test_another_station_never_gives_the_answer_that_was_kept(tmp_path):
    use = {"log": fakes_.FakeLog, "store": fakes_.FakeStore}
    one = build({**use, "scorer": "fake"}, home=tmp_path / "h")
    assert testing.play(one, testing.a_truth(), builders.Plan(budget={"runs": 120}), 1)["stop"]["verdict"] == "adopt"
    for factory in (Low, lambda: Low()):
        two = build({**use, "scorer": factory}, home=tmp_path / "h")
        fresh = pipeline.look(two, "exp-1")
        want = two.policy.next(fresh.experiment, fresh.engine, fresh.state)
        got = pipeline.next_answer(two, "exp-1")
        assert got == want and (got["action"], (got["stop"] or {}).get("verdict")) != ("stop", "adopt")
        reports = [pipeline.describe_answer(app, "exp-1")["candidates"] for app in (one, two)]
        assert reports[0] != reports[1]
    assert pipeline.next_answer(one, "exp-1")["stop"]["verdict"] == "adopt"


def test_what_is_made_on_the_spot_has_a_name_of_its_own():
    first, second = (build({"policy": lambda n=n: fakes_.FakePolicy(n)}) for n in (1, 2))
    assert first.name_of("policy") == first.name_of("policy") != second.name_of("policy")
    assert build({"policy": partial(fakes_.FakePolicy, 1)}).name_of("policy") != \
        build({"policy": partial(fakes_.FakePolicy, 2)}).name_of("policy")
    assert build({"policy": "fake"}).name_of("policy") == "loopmath.contracts.fakes.FakePolicy"
    made = type(build().policy)
    assert build().name_of("policy") == f"{made.__module__}.{made.__qualname__}"


def test_a_run_with_dollars_and_no_quality_is_no_evidence_of_a_price():
    app = fakes()
    testing.define(app, testing.a_truth(), builders.Plan())
    app.log.append([a_row("r-1", experiment="exp-1", arm="new", pair="t1#1", cost={"usd": 1.0}),
                    a_score("s-1", "r-1", value=None),
                    a_row("r-2", experiment="exp-1", arm="new", pair="t2#1", task_id="t2", cost={"usd": 2.0}),
                    a_score("s-2", "r-2")])
    seen = pipeline.look(app, "exp-1")
    held = answers.rests_on(seen.experiment, seen.engine, seen.state)["candidates"]["new"]
    assert held["own_runs"] == 2 and held["priced_runs"] == seen.engine.support("new")["own_priced_runs"] == 1
    assert seen.state.spent.runs_usd == 3.0
    report = pipeline.describe_answer(app, "exp-1")
    assert {c["name"]: c["priced_runs"] for c in report["candidates"]} == {"old": 0, "new": 1}


def test_a_report_on_everything_says_what_it_rests_on():
    app = fakes()
    for plan in (builders.Plan(), builders.Plan(id="exp-2")):
        testing.define(app, testing.a_truth(), plan)
    app.log.append([a_row("r-1", experiment="exp-1", arm="new"), a_row("r-2", experiment="exp-1", arm="old"),
                    a_row("r-3", experiment="exp-2", arm="nobody")])
    report = pipeline.describe_answer(app, None)
    held = report["rests_on"]
    assert answers.describe_problems(report) == []
    assert held["not_asked_runs"] == 3 and held["undeclared"] == 1
    assert {k: v["not_asked_runs"] for k, v in held["experiments"].items()} == {"exp-1": 2, "exp-2": 1}
    text = printing.render(report)
    assert "experiment exp-1" in text and "not asked" in text
    assert answers.describe_problems(answers.seal({**report, "rests_on": None}))


@pytest.mark.parametrize("value", [None, 3, "x", [], {}, {"schema": answers.NEXT_SCHEMA},
                                   {"schema": answers.NEXT_SCHEMA, "stop": 3, "runs": 4, "as_of": [], "numbers": 1},
                                   {"schema": answers.DESCRIBE_SCHEMA, "rests_on": [], "candidates": 3}])
def test_a_check_of_an_answer_never_raises(value):
    for check in (answers.answer_problems, answers.next_problems, answers.describe_problems):
        assert check(value)


def test_a_run_id_does_not_show_its_candidate():
    app = fakes()
    truth = builders.with_arm(testing.a_truth(), "abc", quality=0.6)
    testing.define(app, truth, builders.Plan())
    for run in pipeline.next_answer(app, "exp-1")["runs"]:
        assert re.fullmatch(r"run_[0-9a-f]{12}", run["id"]) and run["arm"] not in run["pair"]


def test_acting_on_an_answer_that_is_older_than_the_log():
    app = fakes()
    testing.define(app, testing.a_truth(), builders.Plan())
    answer = pipeline.next_answer(app, "exp-1")
    app.log.append([a_row("r-1", experiment="exp-1", arm="old", pair="t1#1"), a_score("s-1", "r-1")])
    now = pipeline.next_answer(app, "exp-1")["as_of"]
    line = answers.act_line("adopt", answer, by="ana", at=testing.AT, now=now, candidate="new", why="we like it")
    assert app.log.append([line]).ok
    held = app.log.read(["decision"])[0]
    assert held["answer"] == answer and held["as_of"]["log"] == now["log"] != answer["as_of"]["log"]
    assert held["as_of"] == {k: now[k] for k in ("log", "prices", "software")}


def test_a_late_score_does_not_change_a_decision():
    app = fakes()
    testing.define(app, testing.a_truth(), builders.Plan())
    app.log.append([a_row("r-1", experiment="exp-1", arm="old", pair="t1#1")])
    answer = pipeline.next_answer(app, "exp-1")
    app.log.append([answers.act_line("adopt", answer, by="ana", at=testing.AT, now=answer["as_of"], candidate="new")])
    before = [canonical(d) for d in app.log.read(["decision"])]
    app.log.append([a_score("s-1", "r-1", value=0.0, at="2027-01-01T00:00:00+00:00")])
    assert [canonical(d) for d in app.log.read(["decision"])] == before
    after = pipeline.next_answer(app, "exp-1")
    assert after["action"] == "stop" and after["stop"]["verdict"] == "adopt" and after["stop"]["candidate"] == "new"
    assert "decided to adopt" in after["stop"]["grounds"]


def test_an_answer_is_made_again_from_the_lines_it_saw():
    """The answer in a decision line is the answer of the same policy on the log as it was then."""
    app = fakes()
    testing.define(app, testing.a_truth(), builders.Plan())
    first = pipeline.next_answer(app, "exp-1")
    then = app.log.snapshot()
    app.log.append([a_row("r-1", experiment="exp-1", arm="old", pair="t1#1")])
    assert pipeline.next_answer(app, "exp-1")["id"] != first["id"]
    again = fakes()
    for line in then.lines:
        sha = (line.get("document") or {}).get("sha256")
        if sha:
            again.log.attach(app.log.attached(sha))
    again.log.files = {f"{app.log.writer}.jsonl": b"".join(lines.to_bytes(x) for x in then.lines)}
    assert pipeline.next_answer(again, "exp-1") == first


def test_a_line_of_an_act_that_cannot_be():
    app = fakes()
    testing.define(app, testing.a_truth(), builders.Plan())
    answer = pipeline.next_answer(app, "exp-1")
    for did, more in (("adopt", {}), ("overrule", {}), ("sell", {})):
        with pytest.raises(ValueError):
            answers.act_line(did, answer, by="ana", at=testing.AT, now=answer["as_of"], **more)
    with pytest.raises(ValueError):
        answers.act_line("keep", None, by="ana", at=testing.AT, now=answer["as_of"], experiment="exp-1")
    with pytest.raises(ValueError):
        answers.act_line("keep", answer, by="", at=testing.AT, now=answer["as_of"])


def test_a_report_shows_what_went_against_the_answer():
    app = fakes()
    testing.define(app, testing.a_truth(), builders.Plan())
    answer = pipeline.next_answer(app, "exp-1")
    line = answers.act_line("adopt", answer, by="ana", at=testing.AT, now=answer["as_of"], candidate="new")
    app.log.append([line])
    report = pipeline.describe_answer(app, "exp-1")
    assert report["decisions"][0]["against"] is True and answers.describe_problems(report) == []
    assert "against the answer" in printing.render(report)


def a_stop(looks):
    """An answer to stop, of a belief written by hand, with the line read with these looks."""
    exp = an_experiment()
    old, new = exp.names
    engine = Full({old: [0.5], new: [0.9]}, {n: [0.4] for n in exp.names}, runs=dict.fromkeys(exp.names, 9),
                  priced=dict.fromkeys(exp.names, 3), price=0.2)
    state = st.LoopState(exp.id, {"log": "sha256:" + "0" * 64, "prices": "0" * 64, "software": "1", "files": []})
    return answers.next_answer(exp, engine, state, action="stop",
                               stop=goals.verdict(engine, exp, state, ended="no more", looks=looks))


@pytest.mark.parametrize("looks", [None, goals.Looks(1, 1), goals.Looks(3, 8), goals.Looks(7, None)])
def test_a_stop_states_the_looks_its_line_was_read_with(looks):
    answer = a_stop(looks)
    assert answers.next_problems(answer) == []
    assert answer["stop"]["looks"] == (None if looks is None else {"nth": looks.nth, "planned": looks.planned})
    assert answers.looks_of(answer["stop"]) == looks
    exp = an_experiment()
    assert answer["stop"]["line"] == goals.line_for(exp, answers.looks_of(answer["stop"]))


@pytest.mark.parametrize("wrong", [{}, 3, "1 of 2", {"nth": 0, "planned": 1}, {"nth": 3, "planned": 2}, {"nth": 1},
                                   {"nth": 1.5, "planned": 2}, {"nth": True, "planned": 2},
                                   {"nth": 1, "planned": 2, "more": 1}])
def test_looks_that_cannot_be_are_a_problem_of_the_stop(wrong):
    answer = a_stop(goals.Looks(1, 2))
    other = answers.seal({**answer, "stop": {**answer["stop"], "looks": wrong}})
    assert [why.split(":")[0] for why in answers.next_problems(other)] == ["stop.looks"]


@pytest.mark.parametrize("did, more", [("adopt", {"candidate": "new"}), ("keep", {})])
def test_a_decision_keeps_the_line_and_the_looks_of_the_stop_it_acted_on(did, more):
    """Also when it went against the answer: the line of that look is a fact of the experiment, not of the verdict."""
    app = fakes()
    truth = builders.with_arm(testing.a_truth(), "new", quality=0.7)
    answer = testing.play(app, truth, builders.Plan(budget={"runs": 60}), 1)
    assert answer["stop"]["verdict"] == "adopt" and answer["stop"]["looks"] == {"nth": 1, "planned": 1}
    app.log.append([answers.act_line(did, answer, by="ana", at=testing.AT, now=answer["as_of"], **more)])
    after = pipeline.next_answer(app, "exp-1")
    assert answers.next_problems(after) == [] and after["stop"]["verdict"] == did
    assert (after["stop"]["line"], after["stop"]["looks"]) == (answer["stop"]["line"], answer["stop"]["looks"])
    assert (after["stop"]["sure"] is None) == (did == "keep")  # to keep went against the answer


def test_a_decision_on_an_answer_that_did_not_stop_states_no_looks():
    app = fakes()
    testing.define(app, testing.a_truth(), builders.Plan())
    answer = pipeline.next_answer(app, "exp-1")
    assert answer["stop"] is None
    app.log.append([answers.act_line("adopt", answer, by="ana", at=testing.AT, now=answer["as_of"], candidate="new")])
    after = pipeline.next_answer(app, "exp-1")
    assert answers.next_problems(after) == [] and after["stop"]["looks"] is None
    assert after["stop"]["line"] == goals.line_for(pipeline.look(app, "exp-1").experiment)


def test_only_an_answer_is_printed():
    for value in ({}, {"schema": "loopmath.define/1"}):
        with pytest.raises(ValueError):
            printing.render(value)


def test_a_handed_out_run_carries_its_whole_config():
    """`config` is every part a run runs with: the base's, with the candidate's in their place. `parts` stays the
    candidate's own. A candidate that lists none is a config of its own, so its `config` is `{}`."""
    exp = an_experiment(candidates=[
        {"name": "old", "base": True, "parts": {"planner.model": "m1", "worker.model": "m1", "build": "b1"}},
        {"name": "new", "parts": {"worker.model": "m2"}},
        {"name": "own"}])
    state = st.LoopState(exp.id, {"log": "sha256:" + "0" * 64, "prices": "0" * 64, "software": "1", "files": []})
    run = {n: st.hand_out(exp, state, (n, "t1", "t1#1")) for n in ("old", "new", "own")}
    assert run["new"]["parts"] == {"worker.model": "m2"}
    assert run["new"]["config"] == {"planner.model": "m1", "worker.model": "m2", "build": "b1"}
    assert run["old"]["config"] == run["old"]["parts"] == {"planner.model": "m1", "worker.model": "m1", "build": "b1"}
    assert run["own"]["parts"] == run["own"]["config"] == {}


def test_without_a_base_a_runs_config_is_its_candidates_parts():
    exp = an_experiment(candidates=[{"name": "a", "parts": {"prompt": "v1"}}, {"name": "b", "parts": {"prompt": "v2"}}],
                        goal={"kind": "best_under_cost", "score": "quality"})
    state = st.LoopState(exp.id, {"log": "sha256:" + "0" * 64, "prices": "0" * 64, "software": "1", "files": []})
    assert st.hand_out(exp, state, ("b", "t1", "t1#1"))["config"] == {"prompt": "v2"}


def test_a_take_line_of_0_5_1_with_no_config_is_still_read():
    """A take line keeps the answer it took, and 0.5.1 handed out runs with no `config`."""
    exp = an_experiment()
    state = st.LoopState(exp.id, {"log": "sha256:" + "0" * 64, "prices": "0" * 64, "software": "1", "files": []})
    answer = drawn(3)
    runs = [st.hand_out(exp, state, ("new", "t1", "t1#1"))]
    old = [{k: v for k, v in r.items() if k != "config"} for r in runs]
    def run_problems(given):
        plain = {k: v for k, v in answer.items() if k != "id"}
        said = answers.next_problems(answers.seal({**plain, "action": "run", "runs": given, "stop": None, "wait": None}))
        return [p for p in said if p.startswith("runs.")]

    assert run_problems(old) == [] and run_problems(runs) == []
    assert run_problems([{**runs[0], "config": "worker.model=m2"}]) == ["runs.0.config: an object"]
