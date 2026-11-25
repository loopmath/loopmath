"""The made up customer: it asks `next`, makes the runs, records them, scores them, and asks again.

It keeps what a real team's loop keeps: one result file for each run, in a folder of its own. Everything else it
learns from `next`. So it can be killed at any point and started again, and a run whose result file exists is
never made a second time.

The runs are made by its runner (`runner.py`): the made up one, which draws each run from the truth the scenario
plants, or a command.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from loopmath.contracts import LOG_SCHEMA
from loopmath.contracts.builders import Drawn, at_minute, generator
from loopmath.contracts.canon import short

from .frame import Frame
from .runner import Runner, made_up
from .seam import WON, Seam, Step, line_reports

FIX_SHARE = 0.25  # under `correction`, the share of runs whose first reading is corrected later
MAX_LAPS = 400
DAY = 24 * 60  # minutes


class Killed(Exception):
    """The customer was killed in the middle of a lap."""


@dataclass
class Customer:
    seam: Seam
    frame: Frame
    by: str = "ana"
    kill_after_rows: int | None = None  # die when this many rows were recorded in this life
    on_answer: Callable[[Step], None] | None = None  # the kit looks at every answer before the customer acts on it
    runner: Runner | None = None  # makes the runs; the made up one when none is given
    # What the team knows that is in no result file: whether its late candidate has joined, and the version of the
    # rubric its judge reads with now. It is kept outside the loop's process, so one that is started again has it.
    team: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        self.runner = self.runner or made_up(self.frame)
        self.team = {} if self.team is None else self.team
        self.results = self.seam.scratch / "results" / self.experiment
        self.results.mkdir(parents=True, exist_ok=True)
        self.recorded_now = 0
        self.receipts: list[str] = []  # what a report of `record add` or `score add` said that it should not
        # What a life before left behind. From here on every change is written to its file at once.
        self._known = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in self.results.glob("*.json")}

    @property
    def experiment(self) -> str:
        return self.frame.experiment["id"]

    @property
    def names(self) -> list[str]:
        """The candidates the experiment lists now: one that joins late is not among them before it has joined."""
        return [name for name in self.frame.names if name != self.frame.late or self.team.get("joined")]

    # The steps a customer takes

    def define(self) -> Step:
        return self.seam.cmd("experiment", "define", "--file", self.seam.file("experiment.json", self.frame.experiment))

    def ask(self, keep: bool = True, as_json: bool = True) -> Step:
        return self.seam.cmd("next", "--experiment", self.experiment, keep=keep, as_json=as_json)

    def lap(self) -> Step:
        """One lap: deliver corrections that are due, ask, and do what the answer says. Returns the answer."""
        self._deliver("fix")
        step = self.ask()
        if self.on_answer is not None:
            self.on_answer(step)
        answer = step.data or {}
        if answer.get("action") == "run":
            made, size = self.launch(answer["runs"]), self.frame.bulk
            for i in range(0, len(made), size):
                self.record_all(made[i:i + size])
        elif answer.get("action") == "wait":
            self._deliver("late")
            self.score_unscored()
        return step

    def play(self, max_laps: int = MAX_LAPS) -> Step:
        """Laps until `next` says stop. Returns the stop answer."""
        for _ in range(max_laps):
            step = self.lap()
            if (step.data or {}).get("action") not in ("run", "wait"):
                return step
        raise AssertionError(f"{self.frame.scenario.name}: no stop after {max_laps} laps")

    def act(self, stop: Step, against: bool = False) -> Step | None:
        """Act on a stop answer as the customer would: adopt what it names, or keep the base. With no base and
        no best candidate there is nothing to act on. With `against`, the customer does what the answer did not
        say, which is theirs to do."""
        told = stop.data["stop"]
        if against:
            did = self._against(told)
        elif told["verdict"] in WON:
            did = ["--did", "adopt"]
        elif self.frame.base is not None:
            did = ["--did", "keep"]
        else:
            return None
        answer = self.seam.file("answer.json", stop.out)
        return self.seam.cmd("next", "act", *did, "--by", self.by, "--answer", answer)

    def _against(self, told: Mapping[str, Any]) -> list[str]:
        """What the answer did not say: keep the base where it names a winner, else adopt a candidate."""
        base = self.frame.base
        if told["verdict"] in WON and base is not None:
            return ["--did", "keep"]
        named = None if told["verdict"] in WON else told.get("candidate")
        others = [name for name in self.names if name not in (base, told.get("candidate"))]
        return ["--did", "adopt", "--candidate", named if named not in (None, base) else others[0]]

    # The runner's side: one result file for each run

    def _save(self, entry: dict[str, Any]) -> None:
        ident = entry["row"]["id"]
        self._known[ident] = entry
        path: Path = self.results / f"{ident}.json"
        path.write_text(json.dumps(entry, sort_keys=True, indent=1) + "\n", encoding="utf-8")

    def entries(self) -> list[dict[str, Any]]:
        """Every run this customer made, in the order of the run ids."""
        return [self._known[run_id] for run_id in sorted(self._known)]

    def make(self, runs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Have the runner make these runs, and give a result file for each: the row, the readings that are there
        at once (`now`), and those that come `later`, as late readings or as corrections (`kind`). `quality` is
        the truth of the run, when the runner tells it; only the made up judges look at it."""
        drawn = self.runner(runs, 3 * len(self._known) + 1)
        return [self._result(run, one) for run, one in zip(runs, drawn)]

    def _result(self, run: Mapping[str, Any], drawn: Drawn) -> dict[str, Any]:
        seed = self.frame.scenario.seed
        for line in (*drawn.scores, *drawn.late) if self.team.get("rubric") else ():
            line["rubric"] = self.team["rubric"]
        entry = {"row": drawn.row, "quality": drawn.quality, "now": drawn.scores, "later": [], "kind": None,
                 "recorded": False, "scored": False}
        if drawn.late:
            entry["later"], entry["kind"] = [dict(line, at=_later(line["at"], 1)) for line in drawn.late], "late"
        elif self.frame.scenario.scores == "correction" and drawn.scores and \
                generator(seed, "fix", run["arm"], run["task_id"], run.get("pair")).random() < FIX_SHARE:
            entry["later"] = [self.reading(entry, line["judge"], replaces=line["id"]) for line in drawn.scores]
            entry["kind"] = "fix"
        entry["delivered"] = not entry["later"]
        return entry

    def launch(self, runs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Make the runs whose result file is not there already from a life before. Gives the result files of all
        of them."""
        new = [run for run in runs if run["id"] not in self._known]
        for entry in self.make(new) if new else ():
            self._save(entry)
        return [self._known[run["id"]] for run in runs]

    def reading(self, entry: dict[str, Any], judge: str | None = None, *, value: float | None = None, call: int = 2,
                days: int = 1, replaces: str | None = None, ident: str | None = None) -> dict[str, Any]:
        """One more score line for a run, as a judge would write it some days later. `value` is on 0 to 1; with
        none given the judge reads the run again."""
        truth, plan, row = self.frame.truth, self.frame.plan, entry["row"]
        judge = judge or next(iter(truth.judges))
        if value is None:
            reader = truth.judges[judge]
            noise = generator(self.frame.scenario.seed, "again", judge, call, row["id"]).normal(0.0, reader.noise)
            value = min(1.0, max(0.0, self._worth(entry) + reader.bias + noise))
        lo, hi = plan.range or (0.0, 1.0)
        line = {"schema": LOG_SCHEMA, "kind": "score", "id": ident or short("s_", [row["id"], judge, call, None]),
                "run": row["id"], "judge": judge, "by": "model", "name": plan.score,
                "value": round(lo + value * (hi - lo), 4), "scale": "linear" if plan.range else "fraction",
                "better": plan.better, "call": str(call), "at": _later(row["ended_at"], days)}
        if plan.range:
            line["range"] = list(plan.range)
        if replaces is not None:
            line["replaces"] = replaces
        if self.team.get("rubric"):
            line["rubric"] = self.team["rubric"]
        return line

    def _worth(self, entry: dict[str, Any]) -> float:
        """What a run is worth on 0 to 1: its truth when the runner told it, else what its readings say."""
        if entry["quality"] is not None:
            return entry["quality"]
        lo, hi = self.frame.plan.range or (0.0, 1.0)
        seen = [(line["value"] - lo) / (hi - lo) for line in entry["now"] + entry["later"]]
        return sum(seen) / len(seen) if seen else float(bool((entry["row"].get("outcome") or {}).get("accepted")))

    # The adapter's side: rows and score lines into the log

    def record(self, entry: dict[str, Any], scores: bool = True) -> dict[str, Any]:
        """Write the run's row, then its readings, unless `scores` says to leave them for later. A row that is in
        the log already comes back as unchanged."""
        return self.record_all([entry], scores)[0]

    def record_all(self, entries: Sequence[dict[str, Any]], scores: bool = True) -> list[dict[str, Any]]:
        """Write the rows of some runs with one command, then their readings with one more: a runner that hands
        in several results at a time."""
        rows = [entry["row"] for entry in entries]
        if self.frame.scenario.machines == "two":  # each machine's runner writes a file of its own in the log
            done = sum(e["recorded"] for e in self.entries())
            for i, row in enumerate(rows):
                text = json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
                self.seam.append_file(f"runner-{'ab'[(done + i) % 2]}.jsonl", text)
        else:
            self._receipt(self.seam.add(rows, "row.jsonl"), rows)
        for entry in entries:
            entry["recorded"] = True
            self._save(entry)
        self.recorded_now += len(entries)
        if self.kill_after_rows is not None and self.recorded_now >= self.kill_after_rows:
            raise Killed
        if scores:
            self._score(entries)
        return list(entries)

    def _receipt(self, step: Step, sent: Sequence[Mapping[str, Any]]) -> None:
        """Read the report of `record add` or `score add` as a customer's adapter does before it calls a line
        written: exit code 0, and for each line sent its id, as written or as in the log already."""
        what = f"`{' '.join(step.argv[:2])}`"
        if step.code != 0:
            self.receipts.append(f"{what} of {len(sent)} good lines exited {step.code}: {step.said[-160:]}")
        told = [(line.get("id"), line.get("status")) for line in line_reports(step)]
        if [ident for ident, _ in told] != [line["id"] for line in sent]:
            self.receipts.append(f"{what} was sent the lines {[line['id'] for line in sent][:4]} and its report "
                                 f"names {[ident for ident, _ in told][:4]}")
        self.receipts += [f"{what} says line {ident} is {status}; it is a good line" for ident, status in told
                          if status not in ("written", "unchanged")]

    def _score(self, entries: Sequence[dict[str, Any]]) -> None:
        """Write the readings that are there at once, of the runs that have none in the log yet, with one command."""
        lines = [line for entry in entries if not entry["scored"] for line in entry["now"]]
        if lines:
            self._receipt(self.seam.cmd("score", "add", self.seam.file("scores.jsonl", lines)), lines)
        for entry in entries:
            entry["scored"] = True
            self._save(entry)

    def score_unscored(self) -> None:
        """A run may be recorded and not scored, as after a restart. `next` waits for it; score it now."""
        for entry in self.entries():
            if not entry["scored"]:
                self._score([entry])

    def _deliver(self, kind: str) -> None:
        """Write the score lines that were held back: late scores when `next` waits, corrections a lap later."""
        for entry in self.entries():
            if entry["kind"] == kind and entry["scored"] and not entry["delivered"]:
                sent = self.seam.cmd("score", "add", self.seam.file(f"{kind}.jsonl", entry["later"]))
                self._receipt(sent, entry["later"])
                entry["delivered"] = True
                self._save(entry)

    # What the customer did, for the kit's checks

    def tally(self) -> dict[str, dict[str, int]]:
        """For each candidate, the runs the customer put in the log: `used` have a reading the belief can use,
        `no_score` wait for one, `failed` gave no result, `no_dollars` of all of them state no cost, and `priced`
        of the used ones state one."""
        out: dict[str, dict[str, int]] = {}
        for entry in self.entries():
            row = entry["row"]
            if not entry["recorded"]:
                continue
            counts = out.setdefault(row["arm"], {"used": 0, "no_score": 0, "failed": 0, "no_dollars": 0, "priced": 0})
            counts["no_dollars"] += "cost" not in row
            if failed(entry):
                counts["failed"] += 1
            else:
                counts["used" if has_reading(entry) else "no_score"] += 1
                counts["priced"] += has_reading(entry) and "cost" in row
        return out


def failed(entry: dict[str, Any]) -> bool:
    """The run gave no result."""
    return entry["row"].get("status") == "failed"


def has_reading(entry: dict[str, Any]) -> bool:
    """A reading of the run is in the log: on its row, or as a score line that was written."""
    return "outcome" in entry["row"] or bool(entry["scored"] and entry["now"]) or \
        bool(entry["later"] and entry["delivered"]) or bool(entry.get("fault_read"))


def _later(at: str, days: int) -> str:
    return at_minute(at, days * DAY)
