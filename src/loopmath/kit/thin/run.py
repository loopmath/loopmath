"""Play scenarios of the kit and say what did not hold (plans/02-thin-path.md section 6.3, plans/03-widen.md
section 6.4).

`play` plays one scenario once. `run` plays it straight and then again with the customer killed and started
again, and compares the two ends. `run_tier` does that for many scenarios and works out the rates over seeds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from loopmath.contracts.builders import generator

from . import checks, events, later
from .customer import MAX_LAPS, TAKEN, Customer, Killed
from .faults import FAULTS, Injected
from .frame import Frame, frame
from .guard import watch
from .matrix import Scenario
from .runner import RunnerFailed, command
from .seam import WON, Seam, Step, Unwired, decision_shown, owed

MakeApp = Callable[[Path], Any]  # builds an application whose home and log are under the folder it is given
# How many kill points a scenario is played with; one for every other scenario. A failed run and a kill in one batch
# is where a retry and the runs that were handed out before it meet, so those scenarios get three too.
KILLS = {"kill_restart": 3, "failed_run": 3}


@dataclass
class Problem:
    scenario: str
    check: str
    at: int  # how many commands the customer had run when it was first seen
    text: str
    times: int = 1

    def __str__(self) -> str:
        again = f" ({self.times} times)" if self.times > 1 else ""
        where = f", after {self.at} commands" if self.at else ""  # a story names its step in its own words
        return f"{self.scenario} [{self.check}{where}] {self.text}{again}"


@dataclass
class Played:
    scenario: Scenario
    frame: Frame
    final: Step | None = None
    problems: list[Problem] = field(default_factory=list)
    skipped: str | None = None  # why, when the application was not built for this scenario
    rows: int = 0  # the rows the customer recorded
    first_lap_rows: int = 0
    commands: int = 0
    unbuilt: set[str] = field(default_factory=set)  # commands that are not there yet; what hangs on them was not checked
    waits: tuple[str, ...] = ()  # the lanes of stage 3 it waits for (`later.py`); until then its problems fail no tier
    fake: frozenset[str] = frozenset()  # the stations of its application that were fakes

    @property
    def verdict(self) -> str | None:
        return ((self.final.data or {}).get("stop") or {}).get("verdict") if self.final else None

    @property
    def adopted(self) -> bool:
        """Whether it ended with a candidate adopted, whichever one."""
        return self.verdict == "adopt"

    @property
    def winner_got_it(self) -> bool:
        stop = ((self.final.data or {}).get("stop") or {}) if self.final else {}
        return stop.get("verdict") == self.frame.expects["verdict"] and stop.get("candidate") == self.frame.winner


def play(scenario: Scenario, make_app: MakeApp, scratch: Path, *, kill_after: int | None = None,
         main: Callable[..., int | None] | None = None, deep: int = 1, runner: str | None = None) -> Played:
    """Play one scenario in a scratch folder of its own. With `kill_after`, the customer dies when it has
    recorded that many rows and is started again. `deep` says how often an answer is checked: 1 is every
    answer, 5 is every fifth and every stop, 0 is none. `runner` is a command that makes the runs in place of
    the made up runner (`runner.py`)."""
    scratch = Path(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    played = Played(scenario, frame(scenario), waits=later.waits(scenario))
    seam = None
    with watch(scratch) as seen:
        try:
            seam = Seam(make_app(scratch), scratch, main)
            played.fake = seam.fake
            played.waits = later.waits(scenario, fake=seam.fake)
            _play(played, seam, kill_after, deep, runner)
        except Unwired as why:
            played.skipped = str(why)
        except RunnerFailed as why:
            played.commands = len(seam.steps)
            played.problems.append(Problem(scenario.name, "runner", played.commands, str(why)))
    played.problems += [Problem(scenario.name, "scratch and network", played.commands, text) for text in seen.problems()]
    return played


def _play(played: Played, seam: Seam, kill_after: int | None, deep: int, runner: str | None) -> None:
    scenario, fr = played.scenario, played.frame
    makes_runs = command(runner, fr) if runner else None
    fault = FAULTS.get(scenario.fault)
    if (scenario.machines == "two" or (fault is not None and fault.own_file)) and not seam.has_files():
        raise Unwired("this scenario writes a file of its own into the log, and this log has no files")
    added = strays = 0  # the runs of listed candidates a fault put in the log, and all the rows it put there

    def note(named: checks.Named) -> None:
        for check, text in named:
            known = next((p for p in played.problems if (p.check, p.text) == (check, text)), None)
            if known is None:
                played.problems.append(Problem(scenario.name, check, len(seam.steps), text))
            else:
                known.times += 1

    answers = 0

    def look(step: Step) -> None:
        nonlocal answers
        answers += 1
        note(checks.receipts(customer))
        if deep and (answers % deep == 1 % deep or (step.data or {}).get("action") == "stop"):
            note(checks.after_answer(customer, step, added, strays))

    team = events.start(scenario)  # what the team knows, whichever of its processes is alive

    def born(dies_after: int | None) -> Customer:
        return Customer(seam, fr, kill_after_rows=dies_after, on_answer=look, runner=makes_runs, team=team)

    customer = born(kill_after)
    define = customer.define()
    if define.code != 0:
        note([("define", f"`experiment define` exited {define.code}: {define.said}")])
        played.commands = len(seam.steps)
        return
    did: Injected | None = None
    happened = [(name, event, event.do(customer)) for name, event in events.of(scenario, "before")]
    in_the_middle = events.of(scenario, "middle")
    for _ in range(MAX_LAPS):
        try:
            step = customer.lap()
        except Killed:
            note(checks.receipts(customer))
            seam.restart()  # a new process: nothing of the old one is left but what it wrote
            customer = born(None)
            continue
        if not played.first_lap_rows:
            played.first_lap_rows = sum(e["recorded"] for e in customer.entries())
        if in_the_middle and played.first_lap_rows:
            happened += [(name, event, event.do(customer)) for name, event in in_the_middle]
            in_the_middle = []
        if fault is not None and did is None and played.first_lap_rows:
            did = fault.inject(customer)
            added, strays = fault.adds, fault.adds + fault.strangers
        if (step.data or {}).get("action") not in ("run", "wait"):
            played.final = step
            break
    played.rows = sum(e["recorded"] for e in customer.entries())
    if played.final is None or (played.final.data or {}).get("action") != "stop":
        note([("end of scenario", f"no stop after {MAX_LAPS} laps")])
    else:
        note(checks.at_end(customer, played.final))
        stop = played.final.data["stop"]
        if stop.get("candidate") in fr.traps and stop.get("verdict") in WON:
            note([("end of scenario",
                   f"{stop['candidate']} breaks the cost cap and got the verdict {stop['verdict']}")])
        for name, event, done in happened:
            note([(f"event {name}", text) for text in event.expect(customer, done, played.final)])
        if did is not None:
            note([(f"fault {scenario.fault}", text) for text in fault.expect(customer, did, played.final)])
        note(_after_the_act(customer, played.final))
    note(checks.receipts(customer))
    note(checks.one_line_each(customer))
    note(checks.taken(customer, played.final, added))
    note(checks.joined(customer, played.final, added))
    note(checks.exits(seam.steps))
    played.commands, played.unbuilt = len(seam.steps), seam.unbuilt


def _after_the_act(c: Customer, final: Step) -> checks.Named:
    """Act on the answer, then let one more score come in late. The decision line stays as it was, and `next`
    shows the decision (assertion 9 of the integration test)."""
    had = len(c.seam.lines("decision"))  # a pick of live work is a decision line too
    act = c.act(final, against=c.frame.scenario.fault == "acts_against")
    if act is None:
        return []
    if act.code != 0:
        return [("next act", f"`next act` exited {act.code}: {act.said}")]
    before = c.seam.lines("decision")
    out: checks.Named = [] if len(before) > had else [("next act", "`next act` wrote no decision line")]
    scored = next((e for e in c.entries() if e["now"]), None)
    if scored is not None:
        c.seam.cmd("score", "add", c.seam.file("after-the-act.jsonl", [c.reading(scored, call=7, days=3)]))
    again = c.ask()
    if decision_shown(again.data) is None:
        out.append(("next act", "after `next act`, the answer of `next` does not show the decision"))
    else:
        out += [("next act", text) for text in checks.choice_shown(c, final, act, again)]
    return out + checks.decisions_hold(c.seam, before)


def run(scenario: Scenario, make_app: MakeApp, scratch: Path, *, kills: bool = True,
        main: Callable[..., int | None] | None = None, deep: int = 1, runner: str | None = None) -> Played:
    """Play a scenario straight, with the checks. Then play it again with the customer killed and started
    again, and check that both end in the same answer (check 9)."""
    straight = play(scenario, make_app, Path(scratch) / "straight", main=main, deep=deep, runner=runner)
    if not kills or straight.skipped or straight.final is None or straight.rows < 3:
        return straight
    after_fault = straight.first_lap_rows + 1  # so that both plays meet the fault in the same state
    for i in range(KILLS.get(scenario.fault, 1)):
        share = generator(scenario.seed, "kill", scenario.name, i).random()
        at = after_fault + int(share * max(1, straight.rows - after_fault))
        killed = play(scenario, make_app, Path(scratch) / f"killed-{i}", kill_after=at, main=main, deep=0,
                      runner=runner)
        straight.problems += [p for p in killed.problems
                              if p.check in ("one line for each run", "receipts", "scratch and network", "runner")]
        if killed.skipped:
            straight.problems.append(Problem(scenario.name, "kill and restart", 0, f"not played: {killed.skipped}"))
            continue
        if killed.final is None:
            straight.problems.append(Problem(scenario.name, "kill and restart", killed.commands,
                                             f"killed after {at} rows and started again: no stop"))
        else:
            straight.problems += [Problem(scenario.name, check, killed.commands, f"killed after {at} rows: {text}")
                                  for check, text in checks.same_end(straight.final, killed.final,
                                                                     scenario.machines in TAKEN)]
    return straight


@dataclass
class Report:
    played: list[Played]
    rates: dict[str, dict[str, Any]]
    rate_problems: list[str]
    stories: dict[str, list[str]] = field(default_factory=dict)  # by name, what did not hold in each story
    compared: bool = False  # whether no gain was held against a gain of 0.10 (`rates`)

    @property
    def problems(self) -> list[Problem]:
        told = [Problem(name, "story", 0, text) for name, texts in self.stories.items() for text in texts]
        return [p for one in self.played if not one.waits for p in one.problems] + told

    @property
    def waiting(self) -> dict[str, list[Played]]:
        """By the lanes of stage 3 they wait for, the scenarios whose problems are not counted yet."""
        out: dict[str, list[Played]] = {}
        for one in self.played:
            if one.waits:
                out.setdefault(", ".join(one.waits), []).append(one)
        return out

    @property
    def skipped(self) -> dict[str, str]:
        return {one.scenario.name: one.skipped for one in self.played if one.skipped}

    @property
    def unbuilt(self) -> list[str]:
        """The commands some scenario asked for that are not there yet."""
        return sorted(set().union(*(one.unbuilt for one in self.played)))

    @property
    def overdue(self) -> list[str]:
        """Commands that are not there although the module they come with is merged."""
        return sorted(set(self.unbuilt) - owed())

    @property
    def ok(self) -> bool:
        """Nothing failed, and nothing was left out: a scenario that could not be played is not a pass."""
        return not self.problems and not self.rate_problems and not self.overdue and not self.skipped

    def data(self) -> dict[str, Any]:
        """The report as plain data, for `--json`."""
        return {"ok": self.ok, "played": len(self.played) - len(self.skipped), "skipped": self.skipped,
                "stories": sorted(self.stories),
                "problems": [{"scenario": p.scenario, "check": p.check, "after_commands": p.at, "text": p.text,
                              "times": p.times} for p in self.problems],
                "rate_problems": self.rate_problems, "rates": self.rates, "rates_compared": self.compared,
                "not_built": self.unbuilt,
                "overdue": self.overdue,
                "waiting": {lanes: {"scenarios": len(found),
                                    "problems": [str(p) for one in found for p in one.problems]}
                            for lanes, found in self.waiting.items()},
                "verdicts": {one.scenario.name: one.verdict for one in self.played if not one.skipped}}

    def text(self) -> str:
        ran = len(self.played) - len(self.skipped)
        lines = [f"{'pass' if self.ok else 'FAIL'}: {ran} scenarios and {len(self.stories)} stories played, "
                 f"{len(self.skipped)} skipped, {len(self.problems) + len(self.rate_problems)} problems"]
        lines += [f"  {p}" for p in self.problems] + [f"  [rates] {text}" for text in self.rate_problems]
        lines += [f"  rate {name}: {r['got']} of {r['plays']} ({r['rate']:.0%})" for name, r in self.rates.items()]
        if self.rates and not self.compared:
            lines.append(f"  not compared here: no gain against a gain of 0.10. That takes {COMPARE_PLAYS} plays of "
                         f"each, which the full tier has")
        why: dict[str, int] = {}
        for reason in self.skipped.values():
            why[reason] = why.get(reason, 0) + 1
        lines += [f"  [skipped] {n} scenarios could not be played: {reason}" for reason, n in why.items()]
        for lanes, found in self.waiting.items():
            lines.append(f"  [waits for {lanes}] {len(found)} scenarios, not counted: "
                         f"{sum(len(one.problems) for one in found)} problems in "
                         f"{sum(bool(one.problems) for one in found)} of them")
        if self.overdue:
            lines.append(f"  [commands] not built, and their module is merged: {', '.join(self.overdue)}")
        if self.unbuilt:
            lines.append(f"  not checked, the command is not built yet: {', '.join(self.unbuilt)}")
        return "\n".join(lines)


def run_tier(scenarios: list[Scenario], make_app: MakeApp, root: Path, *, kills: bool = True,
             main: Callable[..., int | None] | None = None, deep: int = 1, runner: str | None = None,
             said: Callable[[Played], None] | None = None, compare: bool = False) -> Report:
    """Run every scenario, each in a folder of its own under `root`, and work out the rates. `said` is called
    after each scenario, for a line of progress. With `compare`, a tier that has too few plays to hold no gain
    against a gain of 0.10 fails."""
    played = []
    for i, scenario in enumerate(scenarios):
        played.append(run(scenario, make_app, Path(root) / f"{i:04d}", kills=kills, main=main, deep=deep,
                          runner=runner))
        if said is not None:
            said(played[-1])
    measured, problems = rates(played, compare)
    return Report(played, measured, problems, compared=comparable(measured))


COMPARE_PLAYS = 10  # plays of no gain, and of a gain of 0.10, before their rates are held against each other
NONE_MEETS = "no candidate meets the goal"  # the rate that is held to the target of `contracts.error_rates`
BY_CHANCE = 0.025  # how seldom a tier may fail the target when the rate is exactly the target
MEASURED_ON = frozenset({"engine", "policy"})  # the stations whose real ones the table of lines was measured on


def allowed(plays: int, share: float = checks.ADOPT_AT_MOST) -> int:
    """The most of `plays` that a rate of `share` allows: more than this comes in fewer than `BY_CHANCE` of the tiers
    when the rate is exactly `share`. Few plays say little, so one play allows one and ten allow two."""
    tail = 1.0
    for most in range(plays + 1):
        tail -= math.comb(plays, most) * share ** most * (1 - share) ** (plays - most)
        if tail <= BY_CHANCE:
            return most
    return plays


def comparable(measured: dict[str, dict[str, Any]]) -> bool:
    return all(measured.get(name, {}).get("plays", 0) >= COMPARE_PLAYS for name in ("side +0.00", "side +0.10"))


def rates(played: list[Played], compare: bool = False) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """How often the planted candidate got the verdict, by how far the truth is on the right side of the goal.
    Only plays whose goal can be decided count; the others are checked one by one, and have no rate. With
    `compare`, too few plays to hold no gain against a gain of 0.10 is a problem by itself. And the target: over
    the plays with a base where no candidate truly meets the goal, how often one was adopted, whichever one. The
    rate is held over all those plays together, not setting by setting, and only over plays of the real engine and
    the real policy: the table was measured on them, and the fake engine holds a spread of its own for a run, which
    is not the kit's."""
    groups: dict[str, list[Played]] = {}
    for one in played:
        expects = one.frame.expects
        if one.final is None or one.skipped or one.waits or not expects["decidable"]:
            continue
        name = "clear gain" if "at_least" in expects else "clear loss" if "at_most" in expects else f"side {expects['side']:+.2f}"
        groups.setdefault(name, []).append(one)
    out = {name: {"plays": len(g), "got": sum(p.winner_got_it for p in g),
                  "rate": sum(p.winner_got_it for p in g) / len(g)} for name, g in sorted(groups.items())}
    problems = []
    for name, limit, bad in (("clear gain", checks.ADOPT_AT_LEAST, lambda r, lim: r < lim),
                             ("clear loss", checks.ADOPT_AT_MOST, lambda r, lim: r > lim)):
        if name in out and bad(out[name]["rate"], limit):
            problems.append(f"{name}: the planted candidate got the verdict in {out[name]['rate']:.0%} of "
                            f"{out[name]['plays']} plays; the limit is {limit:.0%}")
    none_meets = [one for group in groups.values() for one in group
                  if one.frame.expects["none_meets"] and not MEASURED_ON & one.fake]
    if none_meets:
        got, most = sum(one.adopted for one in none_meets), allowed(len(none_meets))
        out[NONE_MEETS] = {"plays": len(none_meets), "got": got, "rate": got / len(none_meets)}
        if got > most:
            problems.append(f"the target: where no candidate truly meets the goal, one was adopted in {got} of "
                            f"{len(none_meets)} plays; a rate of {checks.ADOPT_AT_MOST:.0%} allows {most}")
    none, small = out.get("side +0.00"), out.get("side +0.10")
    if comparable(out):
        if none["rate"] >= small["rate"]:
            problems.append(f"no gain got the verdict as often as a gain of 0.10: {none['rate']:.0%} of "
                            f"{none['plays']} plays and {small['rate']:.0%} of {small['plays']}")
    elif compare:
        problems.append(f"no gain was not held against a gain of 0.10: {(none or {}).get('plays', 0)} and "
                        f"{(small or {}).get('plays', 0)} plays that could be decided, and it takes "
                        f"{COMPARE_PLAYS} of each")
    return out, problems
