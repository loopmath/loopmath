"""The thin tier of the dry test kit, tested on its own: the scenarios it makes, the truth each one plants, the
watch on writes and network, and each check shown a planted bug that it must catch (`bugs.py`).

The application is the default one: a fake for every interface that has no real implementation yet.
"""

from __future__ import annotations

import json
import shlex
import socket
import sys
from itertools import combinations
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import bugs  # noqa: E402

from loopmath import kit  # noqa: E402
from loopmath.contracts import prices  # noqa: E402
from loopmath.contracts.experiment import input_problems  # noqa: E402
from loopmath.contracts.lines import check_line  # noqa: E402
from loopmath.flows.plan import margin_problem  # noqa: E402
from loopmath.harness_runs.costs import price_tokens  # noqa: E402
from loopmath.kit.thin import drill, matrix, run  # noqa: E402
from loopmath.kit.thin import frame as frames  # noqa: E402
from loopmath.kit.thin.customer import Customer  # noqa: E402
from loopmath.kit.thin.guard import watch  # noqa: E402
from loopmath.kit.thin.seam import Seam, build, core  # noqa: E402

Scenario = matrix.Scenario
NOT_BUILT_IN_STAGE_1 = {"record check", "record repair", "self rebuild"}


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


def test_a_scenario_refuses_a_value_that_is_not_on_its_axis():
    with pytest.raises(ValueError, match="goal"):
        Scenario(goal="fastest")


def test_a_tier_can_be_cut_down_to_the_scenarios_of_one_axis():
    faults = drill.scenarios("quick", only="fault=")
    assert len(faults) == len(matrix.AXES["fault"]) - 1 and all("fault=" in s.name for s in faults)
    assert len(drill.scenarios("full")) == len(drill.FULL_SEEDS) * len(matrix.pairwise(matrix.AXES))
    with pytest.raises(ValueError, match="tier"):
        drill.scenarios("slow")


# The truth a scenario plants

@pytest.mark.parametrize("scenario", matrix.quick(), ids=lambda s: s.name)
def test_every_scenario_plants_a_truth_its_goal_can_read(scenario):
    fr = frames.frame(scenario)
    assert input_problems(fr.experiment) == []
    names = [c["name"] for c in fr.experiment["candidates"]]
    assert fr.names == names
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


def test_a_new_price_table_doubles_every_rate(tmp_path):
    app = default_app(tmp_path)
    Seam(app, tmp_path).raise_prices(2.0)
    old, new = prices.load().rates, prices.load(app.prices).rates
    assert set(old) == set(new) and all(new[m][k] == pytest.approx(2 * v) for m in old for k, v in old[m].items())
    assert prices.digest(prices.load()) != prices.digest(prices.load(app.prices))


# The kit on the application

def test_the_quick_tier_passes(tmp_path):
    report = drill.drill("quick", keep=tmp_path)
    assert report.ok, report.text()
    assert not report.skipped
    assert sorted(report.stories) == kit.names() and len(report.stories) >= 3
    assert set(report.unbuilt) <= NOT_BUILT_IN_STAGE_1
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
    ("borrowed_sure", Scenario(fault="acts_against"), "next act"),
    ("borrowed_sure", Scenario(fault="acts_against", truth="loss_0.10"), "next act"),
    ("never_against", Scenario(fault="acts_against"), "next act"),
    ("describe_never_against", Scenario(fault="acts_against", candidates="2_no_base"), "next act"),
    ("good_retry_replaces", Scenario(fault="retry_of_good_run"), "fault retry_of_good_run"),
], ids=lambda v: v if isinstance(v, str) else v.name)
def test_a_planted_bug_is_caught_by_its_check(bug, scenario, check, tmp_path):
    played = play(scenario, tmp_path, bug, kills=False)
    assert check in {p.check for p in played.problems}, [str(p) for p in played.problems]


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
    first = play(Scenario(), tmp_path, "id_names_arm", kills=False).problems[0]
    assert (first.scenario, first.check) == ("base.s1", "run ids")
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

    played = play(Scenario(), tmp_path, kills=False)
    assert "record check" in played.unbuilt and run.Report([played], {}, []).ok
    monkeypatch.setitem(application.REAL, "log", FakeLog)  # as if lane `log` were merged, with no `record check`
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
