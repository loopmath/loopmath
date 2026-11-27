"""The thin tier of the dry test kit, tested on its own: the scenarios it makes, the truth each one plants, the
watch on writes and network, and each check shown a planted bug that it must catch (`bugs.py`).

The application is the default one: a fake for every interface that has no real implementation yet.
"""

from __future__ import annotations

import json
import shlex
import os
import shutil
import socket
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import bugs  # noqa: E402

from loopmath import kit  # noqa: E402
from loopmath.contracts import error_rates, prices  # noqa: E402
from loopmath.contracts.experiment import input_problems  # noqa: E402
from loopmath.contracts.lines import check_line  # noqa: E402
from loopmath.flows.plan import margin_problem  # noqa: E402
from loopmath.harness_runs.costs import price_tokens  # noqa: E402
from loopmath.kit.thin import checks, drill, later, matrix, run  # noqa: E402
from loopmath.kit.thin import frame as frames  # noqa: E402
from loopmath.kit.thin.customer import Customer  # noqa: E402
from loopmath.kit.thin.guard import watch  # noqa: E402
from loopmath.kit.thin.seam import Seam, Step, build, core  # noqa: E402

Scenario = matrix.Scenario


def default_app(scratch: Path):
    return build({}, scratch)


def play(scenario: Scenario, tmp_path: Path, bug: str | None = None, **more) -> run.Played:
    if bug is None:
        return run.run(scenario, default_app, tmp_path, **more)
    planted = bugs.Bugged(bug)
    return run.run(scenario, planted.app, tmp_path, main=planted.main, **more)


def a_run(arm: str = "new", task: str = "t1", ident: str = "run_1") -> dict:
    return {"id": ident, "experiment": "e", "task_id": task, "arm": arm, "pair": f"{task}#1",
            "chosen": {"by": "plan", "p": None, "predicted": None}, "replaces": None}


# The scenarios

def test_the_quick_tier_is_the_base_and_every_single_change():
    quick = matrix.quick()
    assert quick[0].name == "base.s1"
    assert len(quick) == 1 + sum(len(values) - 1 for values in matrix.AXES.values())
    assert len({s.name for s in quick}) == len(quick)


def test_the_full_tier_holds_every_pair_of_values():
    rows = matrix.pairwise(matrix.AXES)
    held = {frozenset(pair) for row in rows for pair in combinations(row.items(), 2)}
    wanted = {frozenset(((a, x), (b, y))) for a, b in combinations(matrix.AXES, 2)
              for x in matrix.AXES[a] for y in matrix.AXES[b]}
    assert wanted <= held
    assert rows == matrix.pairwise(matrix.AXES)  # the same rows on every machine
    assert len(matrix.full(seeds=(1, 2))) == 2 * len(rows)


def test_the_full_tier_plays_the_base_scenario_under_each_truth_on_ten_seeds():
    full = drill.scenarios("full")
    assert len(full) == len(set(full))
    for truth in matrix.AXES["truth"]:
        assert sum(s == Scenario(truth=truth, seed=s.seed) for s in full) == len(drill.SWEEP_SEEDS) == 10
    assert not [s for s in drill.scenarios("quick") if s.seed != 1]


def a_play(truth: str, seed: int, got: bool) -> run.Played:
    """A play that ended, with or without the verdict for the candidate that was planted."""
    one = run.Played(Scenario(truth=truth, seed=seed), frames.frame(Scenario(truth=truth, seed=seed)))
    stop = {"verdict": one.frame.expects["verdict"], "candidate": one.frame.winner} if got else \
        {"verdict": "undecided", "candidate": None}
    one.final = Step(("next",), 0, "", "", {"action": "stop", "stop": stop})
    return one


def plays(none: int, small: int, of: int = 10) -> list[run.Played]:
    """`of` plays of no gain and of a gain of 0.10, with the verdict in `none` and in `small` of them."""
    return [a_play(truth, seed, seed <= got) for truth, got in (("no_gain", none), ("gain_0.10", small))
            for seed in range(1, of + 1)]


def test_no_gain_must_get_the_verdict_less_often_than_a_small_gain():
    assert run.rates(plays(none=1, small=9), compare=True)[1] == []
    for none, small in ((2, 2), (5, 5), (0, 0)):  # the last one: a policy that never adopts a small gain
        measured, problems = run.rates(plays(none, small))
        assert "no gain got the verdict as often as a gain of 0.10" in [text.split(":")[0] for text in problems]
        assert (measured["side +0.00"]["got"], measured["side +0.10"]["got"]) == (none, small)


def test_where_no_candidate_meets_the_goal_adoptions_are_held_to_the_target():
    """The limit is the wanted error rate of the table of lines, with room for what few plays can say."""
    assert checks.ADOPT_AT_MOST == error_rates.ALPHA
    assert [run.allowed(n) for n in (1, 3, 10, 30, 100)] == [1, 1, 2, 4, 10]
    for none, fails in ((0, False), (2, False), (3, True), (9, True)):
        measured, problems = run.rates(plays(none, small=10))
        assert measured[run.NONE_MEETS] == {"plays": 10, "got": none, "rate": none / 10}
        assert [text.split(":")[0] for text in problems] == (["the target"] if fails else []), none
    # whichever candidate is adopted counts, and a clear loss counts as no gain does
    other = [a_play(truth, seed, False) for truth in ("no_gain", "loss_0.10") for seed in range(1, 6)]
    for one in other[:3]:
        one.final.data["stop"] = {"verdict": "adopt", "candidate": "alt1"}
    measured, problems = run.rates(other)
    assert measured[run.NONE_MEETS]["got"] == 3 and [text.split(":")[0] for text in problems] == ["the target"]
    assert "3 of 10 plays" in problems[0] and "allows 2" in problems[0]
    # the table was measured on the real engine and the real policy: a play on a fake of either is not held to it
    for fake in ("engine", "policy"):
        for one in other:
            one.fake = frozenset({fake, "log"})
        measured, problems = run.rates(other)
        assert run.NONE_MEETS not in measured and problems == []
    for one in other:
        one.fake = frozenset({"log", "store"})
    assert [text.split(":")[0] for text in run.rates(other)[1]] == ["the target"]


def test_the_target_is_about_a_base_and_about_candidates_that_do_not_meet_the_goal():
    def held(**axes):
        return frames.frame(Scenario(**axes)).expects["none_meets"]

    assert held(truth="no_gain") and held(truth="loss_0.10") and held(truth="no_gain", candidates="30")
    assert not held(truth="gain_0.10") and not held(truth="gain_0.30")
    assert not held(truth="no_gain", candidates="2_no_base")  # the study measured no goal without a base
    # under a margin a candidate that is as good and cheaper meets the goal; one that is 0.10 worse does not
    assert not held(truth="no_gain", goal="margin") and held(truth="loss_0.10", goal="margin")


def test_a_tier_that_must_compare_the_rates_fails_when_it_has_too_few_plays_for_it():
    few = plays(none=2, small=2, of=9)
    assert run.rates(few)[1] == []  # nine plays say too little; the quick tier has one
    measured, problems = run.rates(few, compare=True)
    assert len(problems) == 1 and "was not held against" in problems[0] and "9 and 9 plays" in problems[0]
    assert not run.Report(few, measured, problems).ok
    report = run.Report(few, measured, [], compared=run.comparable(measured))
    assert report.ok and "not compared here" in report.text() and report.data()["rates_compared"] is False
    enough = run.rates(plays(none=1, small=9))[0]
    assert "not compared here" not in run.Report(plays(1, 9), enough, [], compared=run.comparable(enough)).text()


def test_a_scenario_refuses_a_value_that_is_not_on_its_axis():
    with pytest.raises(ValueError, match="goal"):
        Scenario(goal="fastest")


def test_a_tier_can_be_cut_down_to_the_scenarios_of_one_axis():
    faults = drill.scenarios("quick", only="fault=")
    assert len(faults) == len(matrix.AXES["fault"]) - 1 and all("fault=" in s.name for s in faults)
    rows = matrix.full(drill.FULL_SEEDS)
    assert len(rows) == len(drill.FULL_SEEDS) * len(matrix.pairwise(matrix.AXES))
    assert drill.scenarios("full") == rows + [s for s in drill.sweep() if s not in rows]
    with pytest.raises(ValueError, match="tier"):
        drill.scenarios("slow")


# The truth a scenario plants

@pytest.mark.parametrize("scenario", matrix.quick(), ids=lambda s: s.name)
def test_every_scenario_plants_a_truth_its_goal_can_read(scenario):
    fr = frames.frame(scenario)
    assert input_problems(fr.experiment) == []
    names = [c["name"] for c in fr.experiment["candidates"]]
    assert [name for name in fr.names if name != fr.late] == names  # one that joins late is not in the input file
    assert (fr.late is not None) == (scenario.candidates == "joins_late")
    assert (fr.base is not None) == any(c.get("base") for c in fr.experiment["candidates"])
    assert fr.winner in names and fr.winner != fr.base
    if scenario.goal == "margin":  # the margin as the plan check sees it, on 0 to 1
        assert margin_problem(frames.MARGIN, k=1) is None
    if fr.trap:
        usd = {name: arm.usd for name, arm in fr.truth.arms.items()}
        assert usd[fr.trap] > frames.CAP_USD > max(usd[fr.winner], usd[fr.base or "one"])
    assert fr.expects["verdict"] == ("adopt" if fr.base else "best")


def test_pass_or_fail_has_no_scale_so_its_margin_is_on_the_pass_rate():
    scored, passed = frames.frame(Scenario(goal="margin")), frames.frame(Scenario(goal="margin", scores="pass_fail"))
    assert (scored.plan.range, scored.experiment["goal"]["margin"]) == (frames.SPAN, 0.2)
    assert (passed.plan.range, passed.experiment["goal"]["margin"]) == (None, frames.MARGIN)


def test_tokens_are_priced_at_the_dollars_that_were_planted():
    for usd in (0.12, 0.15, 0.30):
        priced, why = price_tokens(frames.PRICED_MODEL, frames.tokens_for(usd), prices.load())
        assert why is None and priced == pytest.approx(usd, rel=1e-3)


def test_a_cost_goal_with_no_dollars_has_no_rate_and_must_name_cost():
    expects = frames.frame(Scenario(goal="cost_cap", dollars="missing_all")).expects
    assert expects == {"decidable": False, "verdict": "adopt", "never": True, "not_checked": "cost"}
    assert frames.frame(Scenario(dollars="missing_all")).expects["decidable"]  # quality alone needs no dollars
    doubled = frames.frame(Scenario(goal="cost_cap", dollars="tokens", fault="new_price_table")).expects
    assert doubled == {"decidable": False, "verdict": "adopt"}  # twice the price moves both over the cap


# The made up customer

def customer(scenario: Scenario, tmp_path: Path) -> Customer:
    return Customer(Seam(default_app(tmp_path), tmp_path), frames.frame(scenario))


@pytest.mark.parametrize("scenario", [Scenario(), Scenario(scores="pass_fail"), Scenario(dollars="tokens"),
                                      Scenario(goal="margin", scores="correction"), Scenario(scores="all_late"),
                                      Scenario(fault="failed_run")], ids=lambda s: s.name)
def test_a_run_is_fixed_by_its_scenario_and_every_line_of_it_is_a_good_line(scenario, tmp_path):
    c, twin = customer(scenario, tmp_path / "a"), customer(scenario, tmp_path / "b")
    runs = [a_run(arm, task, f"run_{i}{j}") for i, arm in enumerate(c.frame.names) for j, task in enumerate(frames.TASKS)]
    made = c.make(runs)
    assert made == twin.make(runs)
    assert made != customer(Scenario(seed=2), tmp_path / "c").make(runs)
    for entry in made:
        for line in (entry["row"], *entry["now"], *entry["later"]):
            assert check_line(line) == [], line
        assert entry["delivered"] == (not entry["later"])


def test_wait_lists_only_unscored_fillers_when_two_logs_join(tmp_path):
    c = customer(Scenario(machines="two_logs", scores="all_late"), tmp_path)
    assert c.define().code == 0
    mine = c.apart()
    second = sorted(e["row"]["id"] for e in c.entries() if e.get("machine") == 2)
    # Until the holder records its runs, the second machine's runs fill the keys.
    before = c.ask().data
    assert before["action"] == "wait" and sorted(before["wait"]["blocking"]) == second
    assert checks.rests(c, before, injected=0) == []

    c.hand_in(c.launch(mine))
    answer = c.ask().data
    assert answer["action"] == "wait"
    first = sorted(e["row"]["id"] for e in c.entries() if e.get("machine", 1) == 1)
    assert first and len(first) == len(second)
    assert sorted(answer["wait"]["blocking"]) == first
    assert checks.rests(c, answer, injected=0) == []

    for wrong in (first[1:], first + second[:1]):
        changed = {**answer, "wait": {**answer["wait"], "blocking": wrong}}
        problems = checks.rests(c, changed, injected=0)
        assert len(problems) == 1 and "`next` waits for" in problems[0]


def test_earlier_scores_cover_the_candidates_listed_before_a_late_join(tmp_path, monkeypatch):
    from loopmath.kit.thin.events import EVENTS

    c = customer(Scenario(candidates="joins_late", before="earlier_scores"), tmp_path)
    assert c.define().code == 0
    prior = EVENTS["before", "earlier_scores"]
    did = prior.do(c)
    assert did.steps[0].code == 0
    submitted = {s["candidate"] for s in did.steps[0].data["statements"]}
    assert submitted == set(c.names) == {"old", "new", "alt1"}

    assert c.lap().data["action"] == "run"
    joined = EVENTS["candidates", "joins_late"].do(c)
    assert joined.steps[0].code == 0 and set(c.names) == submitted | {"alt2"}
    assert prior.expect(c, did, joined.after) == []
    lines = c.seam.lines("experiment")
    missing = [line for line in lines if (json.loads(line).get("statement") or {}).get("candidate") != "alt1"]
    assert len(missing) == len(lines) - 1
    monkeypatch.setattr(c.seam, "lines", lambda kind: missing)
    assert prior.expect(c, did, joined.after) == ["the earlier scores of alt1 are in no line of the log"]


def test_a_score_on_a_scale_from_1_to_5_is_written_on_that_scale(tmp_path):
    c = customer(Scenario(goal="margin"), tmp_path)
    entry = c.make([a_run()])[0]
    line = c.reading(entry, value=0.5, replaces=entry["now"][0]["id"])
    assert (line["scale"], line["range"], line["value"]) == ("linear", [1.0, 5.0], 3.0)
    assert line["replaces"] == entry["now"][0]["id"] != line["id"] and line["at"] > entry["now"][0]["at"]
    assert check_line(line) == []


# The watch

def test_the_watch_sees_a_write_outside_the_folder_and_a_try_at_the_network(tmp_path):
    inside, outside = tmp_path / "in", tmp_path / "out"
    inside.mkdir(), outside.mkdir()
    with watch(inside) as seen:
        (inside / "a.txt").write_text("x")
        (inside / "a.txt").read_text()
        (outside / "kept").exists()
    assert seen.problems() == []
    with watch(inside) as seen:
        (outside / "b.txt").write_text("x")
        with pytest.raises(OSError):
            socket.create_connection(("127.0.0.1", 9), timeout=0.05)
    assert {p.split(":")[0] for p in seen.problems()} == {"wrote outside the scratch folder", "tried the network"}


def test_the_watch_reads_a_path_that_is_relative_to_an_open_folder_against_that_folder(tmp_path, monkeypatch):
    inside, outside, elsewhere = tmp_path / "in", tmp_path / "out", tmp_path / "cwd"
    for folder in (inside / "tree" / "deep", outside / "tree" / "deep", elsewhere):
        folder.mkdir(parents=True)
        (folder / "f.txt").write_text("x")
    monkeypatch.chdir(elsewhere)  # so a relative path read against the working folder would be outside
    with watch(inside) as seen:
        shutil.rmtree(inside / "tree")
    assert seen.problems() == []
    with watch(inside) as seen:
        shutil.rmtree(outside / "tree")
    assert seen.problems() and all(os.path.realpath(outside / "tree") in p for p in seen.problems())


def test_the_watch_names_a_process_that_was_started_and_lets_the_kits_own_runner_through(tmp_path):
    from loopmath.kit.thin.guard import own_process

    with watch(tmp_path) as seen:
        with own_process():
            subprocess.run([sys.executable, "-c", "pass"], check=True)
    assert seen.problems() == []
    with watch(tmp_path) as seen:
        subprocess.run([sys.executable, "-c", "pass"], check=True)
    assert len(seen.problems()) == 1 and seen.problems()[0].startswith("started a process") and \
        seen.problems()[0].endswith(sys.executable)


def test_a_new_price_table_doubles_every_rate(tmp_path):
    app = default_app(tmp_path)
    Seam(app, tmp_path).raise_prices(2.0)
    old, new = prices.load().rates, prices.load(app.prices).rates
    assert set(old) == set(new) and all(new[m][k] == pytest.approx(2 * v) for m in old for k, v in old[m].items())
    assert prices.digest(prices.load()) != prices.digest(prices.load(app.prices))


def test_a_free_unasked_run_keeps_the_planned_price_at_zero(tmp_path):
    from loopmath.kit.thin.faults import FAULTS

    c = customer(Scenario(dollars="free", fault="unasked_run", truth="no_gain"), tmp_path)
    assert c.define().code == 0 and c.lap().data["action"] == "run"
    answer = FAULTS["unasked_run"].inject(c).after.data
    assert answer["action"] == "run" and answer["price_usd"]["usd"] == 0
    positive = {**answer, "price_usd": {**answer["price_usd"], "usd": 1.0}}
    assert checks.price(c, answer, strays=1) == []
    assert checks.price(c, positive, strays=1)

    row = {**c.entries()[0]["row"], "id": "paid-extra", "cost": {"usd": 1.0}}
    assert c.seam.add([row]).code == 0
    assert checks.price(c, answer, strays=2)
    assert checks.price(c, positive, strays=2) == []


def test_broken_line_adds_two_valid_neighbors_to_the_second_machines_runs(tmp_path, monkeypatch):
    from loopmath.kit.thin.faults import FAULTS
    from loopmath.kit.thin.seam import not_asked

    c = customer(Scenario(machines="two_logs", fault="broken_middle_line"), tmp_path)
    assert c.define().code == 0 and c.lap().data["action"] == "run"
    second = c.second_runs()
    assert second > 0
    fault = FAULTS["broken_middle_line"]
    did = fault.inject(c)
    final = c.ask()
    assert not_asked(did.before.data) == second
    assert not_asked(did.after.data) == not_asked(final.data) == second + 2
    assert fault.expect(c, did, final) == []

    for step, message in ((did.after, "immediately"), (final, "at the end")):
        held = step.data["rests_on"]["candidates"][c.frame.winner]
        for difference in (-1, 1):
            with monkeypatch.context() as changed:
                changed.setitem(held, "not_asked_runs", held["not_asked_runs"] + difference)
                problems = fault.expect(c, did, final)
                assert len(problems) == 1 and message in problems[0]


# The kit on the application

def test_the_quick_tier_passes(tmp_path):
    report = drill.drill("quick", keep=tmp_path)
    assert report.ok, report.text()
    assert not report.skipped
    assert sorted(report.stories) == kit.names() and len(report.stories) >= 3
    assert not report.overdue and set(report.unbuilt) <= later.owed()  # a command may wait for its lane, no other
    assert report.rates["clear gain"]["rate"] == 1.0 and report.rates["clear loss"]["rate"] == 0.0


@pytest.mark.parametrize("bug, scenario, check", [
    ("text_verdict", Scenario(), "text and JSON agree"),
    ("id_names_arm", Scenario(), "run ids"),
    ("zero_cost", Scenario(dollars="missing_all"), "missing cost"),
    ("zero_cost", Scenario(dollars="missing_fifth"), "missing cost"),
    ("zero_cost", Scenario(dollars="missing_all"), "end of scenario"),
    ("clock", Scenario(), "same snapshot, same bytes"),
    ("forgetful", Scenario(), "rebuilt store, same answer"),
    ("second_line", Scenario(), "one line for each run"),
    ("decision_edit", Scenario(), "decision lines"),
    ("wrong_count", Scenario(), "rests_on"),
    ("always_written", Scenario(fault="same_line_twice"), "fault same_line_twice"),
    ("always_written", Scenario(fault="adapter_twice"), "fault adapter_twice"),
    ("writes_outside", Scenario(), "scratch and network"),
    ("phones_home", Scenario(), "scratch and network"),
    ("bad_exit", Scenario(), "exit and schema"),
    ("one_member_more", Scenario(), "exit and schema"),
    ("changed_after_it_was_made", Scenario(), "exit and schema"),
    ("describe_one_member_less", Scenario(), "end of scenario"),
    ("page_leaves_one_out", Scenario(), "end of scenario"),
    ("page_prices_the_unknown", Scenario(dollars="missing_fifth"), "end of scenario"),
    ("live_run_left_out", Scenario(beside="live_work"), "event beside=live_work"),
    ("live_dollars_charged", Scenario(beside="live_work"), "event beside=live_work"),
    ("live_run_moves_the_report", Scenario(beside="live_work"), "event beside=live_work"),
    ("borrowed_sure", Scenario(fault="acts_against"), "next act"),
    ("borrowed_sure", Scenario(fault="acts_against", truth="loss_0.10"), "next act"),
    ("never_against", Scenario(fault="acts_against"), "next act"),
    ("describe_never_against", Scenario(fault="acts_against", candidates="2_no_base"), "next act"),
    ("good_retry_replaces", Scenario(fault="retry_of_good_run"), "fault retry_of_good_run"),
    # stations with one thing wrong, as the review of the kit planted them
    ("writes_twice", Scenario(), "one line for each run"),
    ("writes_twice", Scenario(fault="adapter_twice"), "one line for each run"),
    ("loses_a_member", Scenario(), "one line for each run"),
    ("drops_stated_sd", Scenario(scores="stated_sd"), "one line for each run"),
    ("written_but_refused", Scenario(), "receipts"),
    ("receipt_without_id", Scenario(), "receipts"),
    ("file_order_wins", Scenario(fault="same_id_two_files"), "fault same_id_two_files"),
    ("cuts_every_file", Scenario(fault="torn_last_line"), "fault torn_last_line"),
    ("keeps_its_cache", Scenario(), "rebuilt store, same answer"),
    ("in_its_hands", Scenario(), "rebuilt store, same answer"),
    ("rebuilds_wrong", Scenario(), "rebuilt store, same answer"),
    ("leaves_out_unasked", Scenario(fault="unasked_run"), "fault unasked_run"),
    ("scores_asked_only", Scenario(fault="unasked_run"), "fault unasked_run"),
    ("free_when_unknown", Scenario(dollars="missing_all"), "missing cost"),
    ("lists_what_it_sees", Scenario(fault="unlisted_candidate"), "verdict and evidence"),
    ("first_name_wins", Scenario(candidates="2_no_base"), "verdict and evidence"),
    ("first_name_wins", Scenario(candidates="4_no_base"), "end of scenario"),
    ("other_grounds", Scenario(), "verdict and evidence"),
    ("free_price", Scenario(dollars="missing_all"), "missing cost"),
    ("one_priced_run", Scenario(dollars="missing_fifth"), "rests_on"),
    ("best_with_no_prices", Scenario(goal="cost_cap", dollars="missing_all"), "end of scenario"),
    ("best_with_no_prices", Scenario(goal="margin", dollars="missing_all"), "verdict and evidence"),
    ("shy_of_small_gains", Scenario(truth="gain_0.10"), "verdict and evidence"),
    ("shows_keep", Scenario(), "next act"),
    ("clock_in_describe", Scenario(), "end of scenario"),
    ("helper_process", Scenario(), "scratch and network"),
    # what stage 3 added to the kit
    ("shows_held_back", Scenario(tasks="held_back"), "end of scenario"),
    ("hides_the_last", Scenario(candidates="joins_late"), "event candidates=joins_late"),
    ("verdict_on_no_run", Scenario(), "a verdict rests on runs"),
    ("counts_every_reading", Scenario(scores="judge_study"), "event scores=judge_study"),
    ("quiet_about_prices", Scenario(dollars="model_priced"), "event dollars=model_priced"),
    ("ignores_priors", Scenario(before="stated_prior"), "event before=stated_prior"),
    ("ignores_priors", Scenario(before="earlier_scores"), "event before=earlier_scores"),
    ("writes_twice", Scenario(before="old_data"), "event before=old_data"),
    ("pools_in_silence", Scenario(candidates="identical_parts"), "verdict and evidence"),
    ("merges_in_silence", Scenario(candidates="overlapping_parts"), "verdict and evidence"),
    ("silent_plugins", Scenario(fault="plugin_fails"), "fault plugin_fails"),
    ("real_but_quiet", Scenario(candidates="overlapping_parts"), "verdict and evidence"),
    ("names_one_that_did_not_run", Scenario(candidates="2_no_base", tasks="held_back"), "verdict and evidence"),
    ("blind_to_takes", Scenario(machines="two_take"), "no key to two runners"),
    ("reads_one_folder", Scenario(machines="two_logs"), "two logs joined"),
], ids=lambda v: v if isinstance(v, str) else v.name)
def test_a_planted_bug_is_caught_by_its_check(bug, scenario, check, tmp_path):
    played = play(scenario, tmp_path, bug, kills=False)
    assert check in {p.check for p in played.problems}, [str(p) for p in played.problems]


@pytest.mark.parametrize("good, scenario, fakes_too", [
    ("pools", Scenario(candidates="identical_parts"), False),
    ("says_merged", Scenario(candidates="overlapping_parts"), False),
    ("knows_rubrics", Scenario(scores="rubric_change"), True),
], ids=lambda v: v if isinstance(v, (str, bool)) else v.name)
def test_a_station_that_does_what_the_fakes_do_not_passes_where_they_do_not(good, scenario, fakes_too, tmp_path):
    """Three checks of stage 3 are about a thing no fake does. Each is shown a station that does it, and passes."""
    with_it = play(scenario, tmp_path / "a", good, kills=False)
    assert [str(p) for p in with_it.problems] == []
    without = run.run(scenario, lambda scratch: build({"designer": "fake", "scorer": "fake"}, scratch), tmp_path / "b",
                      kills=False)
    assert without.problems and without.waits  # and a scenario that waits fails no tier


@pytest.mark.parametrize("bug, said", [
    ("leaves_out_unasked", "the engine believes the same of new on the same scores with it and without it"),
    ("scores_asked_only", "it is not among the runs the belief is handed")])
def test_a_run_nobody_asked_for_that_the_belief_passes_by_is_seen_beside_any_scorer(bug, said, tmp_path, monkeypatch):
    """The quality in `describe` moves with a scorer that fits all readings together, whether or not the engine took
    the run. So the engine is asked itself, with the run and without it, on the same scores."""
    from loopmath.kit.thin import faults

    monkeypatch.setattr(faults, "_quality", lambda c, name, n=iter(range(10 ** 6)): 0.5 + next(n) / 1000)
    played = play(Scenario(fault="unasked_run"), tmp_path, bug, kills=False)
    assert [str(p) for p in played.problems if said in str(p)], [str(p) for p in played.problems]
    honest = play(Scenario(fault="unasked_run"), tmp_path / "honest", kills=False)
    assert honest.problems == []


def test_a_log_that_keeps_its_lines_in_its_hands_does_not_survive_the_customers_restart(tmp_path):
    planted = bugs.Bugged("in_its_hands")  # with no check after an answer, so only the restart can show it
    played = run.play(Scenario(), planted.app, tmp_path, main=planted.main, kill_after=5, deep=0)
    lost = [p.text for p in played.problems if p.check == "one line for each run"]
    assert lost and "written down 0 times" in lost[0], [str(p) for p in played.problems]


def test_a_store_built_again_wrongly_cannot_hide_behind_an_answer_it_kept(tmp_path):
    played = play(Scenario(), tmp_path, "rebuilds_wrong", kills=False)
    said = {p.text for p in played.problems if p.check == "rebuilt store, same answer"}
    # the kept answer hid it from the question asked again, and a copy of the log builds no store a second time
    assert said == {"after the store was deleted, `next` worked out with no kept answer is another answer"}


def test_a_repair_that_cuts_its_own_file_and_leaves_another_writers_passes(tmp_path):
    played = play(Scenario(fault="torn_last_line"), tmp_path, "repair", kills=False)
    assert played.problems == [] and "record repair" not in played.unbuilt


def test_a_scenario_that_could_not_be_played_fails_the_report(tmp_path):
    played = play(Scenario(), tmp_path, kills=False)
    assert run.Report([played], {}, []).ok
    played.skipped = "the log has no files that another writer could add to"
    report = run.Report([played], {}, [])
    assert not report.ok and "[skipped] 1 scenarios could not be played" in report.text()


def test_a_store_that_hides_how_the_fake_keeps_itself_is_still_played(tmp_path):
    from loopmath.contracts.fakes import FakeStore

    class Hidden(FakeStore):
        _kept = None

    played = run.run(Scenario(), lambda scratch: build({"store": Hidden}, scratch), tmp_path, kills=False)
    assert played.skipped is None and played.problems == []


def test_the_stories_are_played_too_and_what_does_not_hold_in_one_fails_the_report(tmp_path, monkeypatch):
    told = drill.stories(default_app, tmp_path / "a")
    assert sorted(told) == kit.names() and not any(told.values()), told
    assert list(drill.stories(default_app, tmp_path / "b", only="planted_gain")) == ["planted_gain"]
    gain = kit.load("planted_gain")
    monkeypatch.setattr(kit, "load", lambda name: gain.with_(holds={**gain.holds, "verdict": "keep"}))
    report = drill.drill("quick", only="planted_gain", keep=tmp_path / "c")
    assert not report.played and not report.ok
    assert [(p.scenario, p.check) for p in report.problems] == [("planted_gain", "story")]
    assert "planted_gain [story] end: verdict: wanted 'keep', found 'adopt'" in report.text()


def test_no_bug_planted_no_problem_found(tmp_path):
    for i, scenario in enumerate((Scenario(), Scenario(dollars="missing_all"), Scenario(fault="adapter_twice"))):
        assert play(scenario, tmp_path / str(i), kills=False).problems == []


def test_checking_every_fifth_answer_still_checks_the_stop(tmp_path):
    assert "text and JSON agree" in {p.check for p in play(Scenario(), tmp_path / "a", "text_verdict", deep=5, kills=False).problems}
    few = play(Scenario(), tmp_path / "b", "clock", deep=5, kills=False).problems[0].times
    assert few < play(Scenario(), tmp_path / "c", "clock", kills=False).problems[0].times


def test_a_problem_names_its_scenario_its_check_and_the_step(tmp_path):
    found = play(Scenario(), tmp_path, "id_names_arm", kills=False).problems
    first = next(p for p in found if p.check == "run ids")
    assert first.scenario == "base.s1"
    assert str(first).startswith("base.s1 [run ids, after 2 commands] run id ")
    same = play(Scenario(), tmp_path / "again", "clock", kills=False).problems  # the same sentence at every answer
    assert [p.check for p in same].count("same snapshot, same bytes") == 1
    assert same[0].times > 1 and str(same[0]).endswith(f"({same[0].times} times)")


def test_a_command_that_is_not_built_is_named_and_what_hangs_on_it_is_not_counted_as_a_problem(tmp_path):
    def main(argv, app):  # a command line with no `describe` yet
        from loopmath import cmd

        if argv[0] == "describe":
            print("error: describe is not built yet", file=sys.stderr)
            return 3
        return cmd.main(argv, app=app)

    played = run.run(Scenario(dollars="missing_all"), default_app, tmp_path, main=main, kills=False)
    assert played.problems == [] and "describe" in played.unbuilt
    report = run.Report([played], {}, [])
    assert "not checked, the command is not built yet: describe" in report.text()


def test_self_drill_plays_the_tier_in_scratch_folders_and_leaves_the_applications_own_log_alone(tmp_path, capsys):
    from loopmath import cmd

    app = default_app(tmp_path / "mine")
    with watch(tmp_path) as seen:
        code = cmd.main(["self", "drill", "--only", "truth=", "--every", "5", "--keep", str(tmp_path / "kept"), "--json"], app=app)
    said = json.loads(capsys.readouterr().out)
    assert (code, said["schema"], said["ok"], said["played"]) == (0, "loopmath.drill/1", True, 3)
    assert set(said["verdicts"]) == {"truth=gain_0.10.s1", "truth=no_gain.s1", "truth=loss_0.10.s1"}
    assert seen.problems() == [] and app.log.read() == []
    assert cmd.main(["self", "drill", "--only", "no such scenario"], app=app) == 1
    assert "no scenario of the quick tier" in capsys.readouterr().err


MADE_UP_RUNNER = f"{shlex.quote(sys.executable)} -m loopmath.kit.thin.runner"


@pytest.mark.parametrize("scenario", [Scenario(), Scenario(scores="one_late", fault="unlisted_candidate"),
                                      Scenario(scores="pass_fail", dollars="tokens")], ids=lambda s: s.name)
def test_the_runner_given_as_a_command_ends_in_the_same_answer_as_the_made_up_one(scenario, tmp_path):
    inside = play(scenario, tmp_path / "inside")
    outside = play(scenario, tmp_path / "outside", runner=MADE_UP_RUNNER)
    assert inside.problems == outside.problems == []
    assert outside.rows == inside.rows > 0
    assert core(outside.final.data) == core(inside.final.data)  # the stamp of a log is its own, the answer is not


def test_a_runner_that_fails_or_gives_no_row_is_a_problem_of_its_own(tmp_path):
    for i, (line, said) in enumerate((("false", "exited 1"), ("true", "gave no row for"),
                                      ("no-such-runner-here", "did not run"), ("echo []", "not an object with a `row`"))):
        problems = play(Scenario(), tmp_path / str(i), runner=line, kills=False).problems
        assert [p.check for p in problems] == ["runner"] and said in problems[0].text, [str(p) for p in problems]


def test_self_drill_takes_the_runner_as_a_command(tmp_path, capsys):
    from loopmath import cmd

    argv = ["self", "drill", "--only", "scores=two_judges", "--runner", MADE_UP_RUNNER, "--json"]
    code = cmd.main(argv, app=default_app(tmp_path))
    said = json.loads(capsys.readouterr().out)
    assert (code, said["ok"], said["played"], said["verdicts"]) == (0, True, 1, {"scores=two_judges.s1": "adopt"})
    assert cmd.main([*argv[:-3], "--runner", "false", "--json"], app=default_app(tmp_path)) == 1
    assert [p["check"] for p in json.loads(capsys.readouterr().out)["problems"]] == ["runner"]


def test_a_command_that_is_missing_after_its_lane_is_merged_fails_the_report(tmp_path, monkeypatch):
    from loopmath import app as application
    from loopmath.contracts.fakes import FakeLog

    def main(argv, app):  # a command line with no `record check`
        from loopmath import cmd

        if argv[:2] == ["record", "check"]:
            print("error: record check is not built yet", file=sys.stderr)
            return 3
        return cmd.main(argv, app=app)

    played = run.run(Scenario(), default_app, tmp_path, main=main, kills=False)
    monkeypatch.delitem(application.REAL, "log", raising=False)  # while lane `log` is out, the command may be missing
    assert "record check" in played.unbuilt and run.Report([played], {}, []).ok
    monkeypatch.setitem(application.REAL, "log", FakeLog)  # once it is merged, it may not
    report = run.Report([played], {}, [])
    assert not report.ok and report.overdue == ["record check"]
    assert "not built, and their module is merged: record check" in report.text()


@pytest.mark.parametrize("candidates", ["2", "4"])  # with 4, one of them is better and breaks the cap
def test_a_cost_goal_with_no_dollars_gets_no_verdict_and_names_cost(candidates, tmp_path):
    played = play(Scenario(goal="cost_cap", dollars="missing_all", candidates=candidates), tmp_path)
    assert played.problems == []
    assert played.verdict == "undecided"
    assert "cost" in str(played.final.data["stop"]["not_checked"])


def test_a_killed_customer_ends_in_the_same_answer_and_writes_no_second_line(tmp_path):
    played = play(Scenario(fault="kill_restart", truth="gain_0.10"), tmp_path)
    assert played.problems == []
    assert sorted(p.name for p in tmp_path.iterdir()) == ["killed-0", "killed-1", "killed-2", "straight"]


# What waits for a lane of stage 3

def test_a_value_waits_for_its_lanes_until_they_are_merged_and_for_a_real_station_where_one_is_fake():
    held = Scenario(tasks="held_back", scores="rubric_change")
    assert later.waits(Scenario()) == () and later.waits(Scenario(goal="margin", fault="failed_run")) == ()
    assert later.waits(held, frozenset()) == ("decide-many", "score-tools")
    assert later.waits(held, frozenset({"decide-many"})) == ("score-tools",)
    every = frozenset(lane for lanes in later.WAITS.values() for lane in lanes)
    assert later.waits(held, every) == ()
    assert later.waits(held, every, fake=frozenset({"scorer", "log"})) == ("a real scorer",)
    assert set(later.WAITS) | set(later.REAL_ONLY) <= {(a, v) for a, values in matrix.AXES.items() for v in values}
    assert later.owed(frozenset()) == set(later.COMMANDS) and later.owed(frozenset(later.COMMANDS.values())) == set()


def test_a_scenario_that_waits_is_played_and_named_and_fails_no_tier(tmp_path, monkeypatch):
    scenario = Scenario(scores="rubric_change")
    fakes = lambda scratch: build({"scorer": "fake"}, scratch)  # noqa: E731
    monkeypatch.setattr(later, "MERGED", later.MERGED - {"score-tools"})  # as it was before the lane was merged
    report = run.Report([run.run(scenario, fakes, tmp_path / "a", kills=False)], {}, [])
    assert report.ok and report.problems == [] and list(report.waiting) == ["score-tools, a real scorer"]
    assert [one.scenario for one in report.waiting["score-tools, a real scorer"]] == [scenario]
    assert "[waits for score-tools, a real scorer] 1 scenarios, not counted: 2 problems in 1" in report.text()
    assert report.data()["waiting"]["score-tools, a real scorer"]["scenarios"] == 1
    monkeypatch.setattr(later, "REAL_ONLY", {})
    monkeypatch.setattr(later, "WAITS", {})
    held = run.Report([run.run(scenario, fakes, tmp_path / "b", kills=False)], {}, [])
    assert not held.ok and {p.check for p in held.problems} == {"event scores=rubric_change"}
