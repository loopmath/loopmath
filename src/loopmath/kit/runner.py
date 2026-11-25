"""Play a scenario through the commands, and say what did not hold."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..contracts import LOG_SCHEMA, answers, builders
from ..contracts.canon import canonical, short
from .scenario import Scenario, differs, says, words

CODES = range(6)  # the exit codes of `loopmath.output`


@dataclass
class Result:
    """What came of a scenario."""

    scenario: str
    problems: list[str] = field(default_factory=list)
    answers: list[dict[str, Any]] = field(default_factory=list)
    reports: list[dict[str, Any]] = field(default_factory=list)
    commands: list[tuple[list[str], int]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Whether everything held."""
        return not self.problems


def run(scenario: Scenario, app: Any = None, folder: str | Path | None = None) -> Result:
    """Play a scenario. With no application given, the default one is built. One that has no folders yet gets some. The
    files go to a folder, a new one when none is named; nothing is deleted."""
    place = Path(folder) if folder is not None else Path(tempfile.mkdtemp(prefix="loopmath-kit-"))
    place.mkdir(parents=True, exist_ok=True)
    if app is None:
        from ..app import build

        app = build()
    if not app.folders():
        app = app.at(place / "home")
    player = _Player(scenario, app, place, Result(scenario.id))
    try:
        for i, step in enumerate(scenario.steps, start=1):
            player.at = f"step {i} ({step['do']})"
            player.step(step)
        player.end()
    except _Broken as exc:
        player.problem(str(exc))
    return player.result


class _Broken(Exception):
    """The scenario cannot go on."""


class _Player:
    """The made up customer."""

    def __init__(self, scenario: Scenario, app: Any, place: Path, result: Result) -> None:
        self.scenario, self.app, self.place, self.result = scenario, app, place, result
        self.held: list[dict[str, Any]] = []  # readings that come late
        self.made: dict[str, dict[str, Any]] = {}  # the runs that were made, by id
        self.extras = 0
        self.minute, self.files, self.at = 1, 0, "start"
        self.answer: dict[str, Any] | None = None

    def problem(self, text: str) -> None:
        self.result.problems.append(f"{self.at}: {text}")

    # Commands.

    def call(self, *argv: str, want: Sequence[int] = (0,)) -> str:
        """Run a command. Gives what it printed."""
        from ..cmd import main

        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = main(list(argv), self.app)
            except SystemExit as exc:  # argparse
                code = exc.code if isinstance(exc.code, int) else 1
            except Exception as exc:
                raise _Broken(f"{' '.join(argv)} broke: {type(exc).__name__}: {exc}") from exc
        self.result.commands.append((list(argv), code))
        if code not in CODES:
            self.problem(f"{' '.join(argv)} ended with {code}, which is no code of ours")
        if code not in want:
            raise _Broken(f"{' '.join(argv)} ended with {code}: {err.getvalue().strip() or out.getvalue().strip()}")
        return out.getvalue()

    def json(self, *argv: str, want: Sequence[int] = (0,)) -> dict[str, Any]:
        """Run a command with --json. Gives its object."""
        text = self.call(*argv, "--json", want=want)
        try:
            found = json.loads(text)
        except ValueError:
            raise _Broken(f"{' '.join(argv)} --json did not print one JSON object") from None
        if not isinstance(found, dict) or not str(found.get("schema", "")).startswith("loopmath."):
            self.problem(f"{' '.join(argv)} --json has no schema")
        return found

    def file(self, text: str, kind: str) -> str:
        """Write a file for a command."""
        self.files += 1
        path = self.place / f"{self.files:04d}.{kind}"
        path.write_text(text, "utf-8")
        return str(path)

    def send(self, group: str, lines: Sequence[Mapping[str, Any]]) -> None:
        """Send lines to the log with `record add` or `score add`, with the faults of the scenario."""
        if not lines:
            return
        faults, order = self.scenario.faults, list(lines)
        texts = [json.dumps(x) for x in (order[::-1] if "reversed" in faults else order)]
        if "broken" in faults:
            texts.insert(len(texts) // 2, '{"schema": "loopmath.log')
        path = self.file("\n".join(texts) + "\n", "jsonl")
        bad = int("broken" in faults)
        report = self.json(group, "add", path, want=(bad,))
        counts = (report["written"], report["unchanged"], report["refused"])
        if counts != (len(lines), 0, bad):
            self.problem(f"{group} add: {len(lines)} lines gave written, unchanged and refused {counts}")
        if "twice" in faults:
            report = self.json(group, "add", path, want=(bad,))
            if (report["written"], report["unchanged"]) != (0, len(lines)):
                self.problem(f"{group} add: the same file again wrote {report['written']} lines")

    # Steps.

    def step(self, step: Mapping[str, Any]) -> None:
        """Do one step, then look at the answer."""
        before = self.answer
        options = {k: v for k, v in step.items() if k not in ("do", "expect")}
        getattr(self, f"do_{step['do']}")(**options)
        self.ask()
        expect = step.get("expect") or {}
        moved = before is not None and canonical(says(before)) != canonical(says(self.answer))
        for text in differs(expect, {**words(self.answer), "moved": moved}):
            self.problem(text)

    def do_define(self) -> None:
        given = builders.experiment_input(self.scenario.truth, self.scenario.plan)
        self.json("experiment", "define", "--file", self.file(json.dumps(given), "json"))

    def do_loop(self, most: int = 100, late: bool = False) -> None:
        """Make what `next` asks for until it asks for nothing more. With `late`, the readings that are late come in when
        it waits for them, and the loop goes on."""
        for _ in range(most):
            action = self.ask()["action"]
            if action == "run":
                self.make(self.answer["runs"])
            elif action == "wait" and late and self.held:
                self.do_late()
            else:
                return
        self.problem(f"it did not end after {most} answers")

    def do_late(self) -> None:
        """The readings that were late come in."""
        lines, self.held = self.held, []
        self.send("score", lines)

    def do_score(self, candidate: str, judge: str, value: float) -> None:
        """A judge reads every run of a candidate again, and gives each this score."""
        plan = self.scenario.plan
        self.minute += 60
        lines = []
        for ident, made in self.made.items():
            if made["arm"] == candidate:
                line = {"schema": LOG_SCHEMA, "kind": "score", "run": ident, "judge": judge, "name": plan.score,
                        "value": value, "scale": "linear" if plan.range else "fraction", "better": plan.better,
                        "call": "1", "at": builders.at_minute(plan.start, self.minute)}
                if plan.range:
                    line["range"] = list(plan.range)
                lines.append({**line, "id": short("s_", line)})
        self.send("score", lines)

    def do_act(self, did: str, candidate: str | None = None, answer: str = "last") -> None:
        """Act on the last answer, or on the first that was given."""
        held = self.answer if answer == "last" else self.result.answers[0]
        argv = ["next", "act", "--did", did, "--by", "ana", "--answer", self.file(json.dumps(held), "json")]
        done = self.json(*argv, *(["--candidate", candidate] if candidate is not None else []))
        if done["line"]["answer"] != held:
            self.problem("the decision line does not hold the answer that was acted on")
        if done["line"]["answer"]["as_of"] != held["as_of"] or "as_of" not in done["line"]:
            self.problem("the decision line does not hold both stamps")

    def do_describe(self) -> None:
        report = self.json("describe", "--experiment", self.scenario.plan.id)
        for text in answers.describe_problems(report):
            self.problem(f"describe: {text}")
        self.result.reports.append(report)

    # What the customer's runner does.

    def make(self, runs: Sequence[Mapping[str, Any]]) -> None:
        """Make runs and send them, and the scores that are there at once."""
        rows, scores = [], []
        for run in [*runs, *self.extra()]:
            drawn = builders.draw_run(self.scenario.truth, self.scenario.plan, run, self.scenario.seed, self.minute)
            self.minute += 3
            rows.append({**drawn.row, "arm": run.get("named", run["arm"])})
            scores += drawn.scores
            self.held += drawn.late
            self.made[run["id"]] = dict(run)
        self.send("record", rows)
        self.send("score", scores)

    def extra(self) -> list[dict[str, Any]]:
        """The runs of the faults."""
        truth = self.scenario.truth
        task = next(t for t in truth.tasks if t not in self.scenario.plan.held_back)
        base = next((n for n, a in truth.arms.items() if a.base), next(iter(truth.arms)))
        self.extras += 1
        wanted = {"unasked": base, "stray": "stray"}
        return [{"id": f"{fault}-{self.extras}", "task_id": task, "arm": base, "named": wanted[fault]}
                for fault in self.scenario.faults if fault in wanted]

    # Asking.

    def ask(self) -> dict[str, Any]:
        """Ask `next`, as JSON twice and as text, and check that they agree."""
        ident = self.scenario.plan.id
        self.answer = self.json("next", "--experiment", ident)
        for text in answers.next_problems(self.answer):
            self.problem(f"next: {text}")
        if canonical(self.json("next", "--experiment", ident)) != canonical(self.answer):
            self.problem("next: two answers on the same log differ")
        text = self.call("next", "--experiment", ident)
        said = dict(x.split(None, 1) for x in text.splitlines() if x.startswith(("verdict ", "candidate ", "action ")))
        for member, value in words(self.answer).items():
            if member != "decided" and said.get(member) != value:
                self.problem(f"next: the text says {member} {said.get(member)!r}, the object {value!r}")
        for handed in self.answer["runs"]:
            for name in self.scenario.truth.arms:
                if name in handed["id"]:
                    self.problem(f"next: run id {handed['id']} shows the candidate")
        self.result.answers.append(self.answer)
        return self.answer

    def end(self) -> None:
        """What must hold of the last answer."""
        self.at = "end"
        if self.answer is None:
            raise _Broken("nothing was asked")
        holds = self.scenario.holds
        for text in differs(holds, words(self.answer)):
            self.problem(text)
        rests = self.answer["rests_on"]["candidates"]
        counted = sum(held["own_runs"] for held in rests.values())
        listed = [m for m in self.made.values() if m.get("named") != "stray"]
        if len(listed) < holds.get("runs_at_least", 0):
            self.problem(f"{len(listed)} runs were made, at least {holds['runs_at_least']} were wanted")
        if not self.scenario.truth.failed and not self.held and counted != len(listed):
            self.problem(f"the answer rests on {counted} runs, and {len(listed)} were made and scored")
        for held in rests.values():
            if not self.scenario.truth.no_usd and held["priced_runs"] != held["own_runs"]:
                self.problem("a run lost its dollars")
