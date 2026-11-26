"""Planted bugs: the application on fakes, with one thing wrong. Each check of the kit is shown one that it must
catch.

A bug is planted at a door the kit uses: the command line the made up customer calls, or the log the kit reads.
Nothing in loopmath is changed.
"""

from __future__ import annotations

import contextlib
import io
import json
import re
import socket
import sys
import tempfile
from pathlib import Path
from typing import Any

import dataclasses
import subprocess
import time

from loopmath import cmd
from loopmath.contracts import fakes, lines, warnings
from loopmath.contracts.answers import seal
from loopmath.contracts.canon import canonical
from loopmath.contracts.fakes import FakeLog
from loopmath.kit.thin.seam import build

BUGS = ("text_verdict", "id_names_arm", "zero_cost", "clock", "forgetful", "second_line", "decision_edit",
        "wrong_count", "always_written", "writes_outside", "phones_home", "bad_exit", "one_member_more",
        "changed_after_it_was_made", "describe_one_member_less", "borrowed_sure", "never_against",
        "describe_never_against", "good_retry_replaces", "page_leaves_one_out", "page_prices_the_unknown",
        "live_run_left_out", "live_dollars_charged", "live_run_moves_the_report")


# A station with one thing wrong, given to `app.build` as a lane gives its own. The review of the kit planted
# these, and each passed the kit as it was then (orchestrate/lanes/kit/REVIEW-1.md).

class _WritesTwice(FakeLog):
    """Writes every new run line down twice. What it shows of its files has the line once."""

    def append(self, new: Any, expect: Any = None) -> Any:
        report = super().append(new, expect)
        for item, line in zip(report.items, new):
            if item.kind == "run" and item.status == "written":
                self.files[f"{self.writer}.jsonl"] += lines.to_bytes(line)
        report.stamp = self.stamp()
        return report


class _InItsHands(FakeLog):
    """Keeps every line in its hands, and nothing where a new process could find it."""

    def __init__(self, folders: Any = ()) -> None:
        super().__init__(())


class _WrittenButRefused(FakeLog):
    """Writes a good run line and says it refused it."""

    def append(self, new: Any, expect: Any = None) -> Any:
        report = super().append(new, expect)
        for item in report.items:
            if item.kind == "run" and item.status == "written" and len(report.items) == 1:
                item.status, item.reason = "refused", "not written"
        return report


class _NoIds(lines.AppendReport):
    def to_dict(self) -> dict[str, Any]:
        said = super().to_dict()
        for line in said["lines"]:
            if line["kind"] == "run":
                del line["id"]
        return said


class _ReceiptWithoutId(FakeLog):
    """Its report of an append does not name the run lines."""

    def append(self, new: Any, expect: Any = None) -> Any:
        report = super().append(new, expect)
        return _NoIds(report.items, report.moved, report.stamp)


class _LosesAMember(FakeLog):
    """Writes a run line without one of the members it was sent with."""

    def append(self, new: Any, expect: Any = None) -> Any:
        return super().append([{k: v for k, v in line.items() if k != "chosen"} if isinstance(line, dict) else line
                               for line in new], expect)


class _FileOrderWins(FakeLog):
    """Of two lines with one id it keeps the one it meets first, in the order of the file names."""

    def snapshot(self) -> Any:
        found = super().snapshot()
        first: dict[str, Any] = {}
        for _, data in self._all():
            for _, text in lines.split(data)[0]:
                with contextlib.suppress(ValueError, KeyError, TypeError):
                    line = json.loads(text)
                    first.setdefault(line["id"], line)
        found.lines[:] = [first.get(line.get("id"), line) for line in found.lines]
        return found


class _CutsEveryFile(FakeLog):
    """Its repair cuts the torn end of every file, also of one that another writer is still writing."""

    def repair(self) -> list[str]:
        cut = []
        for name, data in list(self.files.items()):
            rest = lines.split(data)[1]
            if rest:
                self.files[name] = data[:len(data) - len(rest)]
                cut.append(name)
        return cut


class _KeepsItsCache(fakes.FakeStore):
    """Keeps every answer in a second place, which outlives the store."""

    kept: dict[tuple[str, str], dict[str, Any]] = {}

    def __init__(self, home: Any = None) -> None:
        super().__init__(home)
        self.place = str(home)

    def cache(self, key: str, answer: Any) -> None:
        super().cache(key, answer)
        self.kept[self.place, key] = dict(answer)

    def cached(self, key: str) -> Any:
        return super().cached(key) or self.kept.get((self.place, key))


class _RebuildsWrong(fakes.FakeStore):
    """Built again in its place, its first fold reads the log without the score lines; the next change of the
    log mends it. And it keeps its answers in a place that outlives it, the first one for a question, so what
    was asked before gets the old answer. (The review of lane `logstore`, finding 6: the kit passed a store
    like this.)"""

    places: dict[str, dict[str, Any]] = {}

    def __init__(self, home: Any = None) -> None:
        super().__init__(home)
        if "kit_place" not in self.__dict__:  # a new store, and not one more hand on the one that is there
            fresh: dict[str, Any] = {"answers": {}, "built": 0}
            self.kit_place = self.places.setdefault(str(home), fresh) if home is not None else fresh
            self.kit_place["built"] += 1

    def refresh(self, log: Any, prices: Any) -> Any:
        wrong = self.folds == 0 and self.kit_place["built"] > 1
        return super().refresh(_NoScores(log) if wrong else log, prices)

    def cache(self, key: str, answer: Any) -> None:
        super().cache(key, answer)
        self.kit_place["answers"].setdefault(key, dict(answer))

    def cached(self, key: str) -> Any:
        return self.kit_place["answers"].get(key) or super().cached(key)


class _NoScores:
    """A log as a wrongly built store reads it: without its score lines."""

    def __init__(self, log: Any) -> None:
        self.log = log

    def __getattr__(self, name: str) -> Any:
        return getattr(self.log, name)

    def snapshot(self) -> Any:
        found = self.log.snapshot()
        found.lines[:] = [line for line in found.lines if line.get("kind") != "score"]
        return found

    def read(self, kinds: Any = None) -> Any:
        return [line for line in self.log.read(kinds) if line.get("kind") != "score"]


class _LeavesOutUnasked(fakes.FakeEngine):
    """Does not fit a run that nobody asked for."""

    def add(self, rows: Any) -> None:
        super().add([row for row in rows if row.asked])


class _ScoresAskedOnly(fakes.FakeScorer):
    """Gives no quality to a run that fills no block of the plan, which is a block of its own."""

    def score(self, given: Any) -> Any:
        made = super().score(given)
        passed_by = {run["id"] for run in given.runs if run["block"] == f"{run['task']}@{run['id']}"}
        return dataclasses.replace(made, quality={k: v for k, v in made.quality.items() if k not in passed_by})


class _FreeWhenUnknown(fakes.FakeEngine):
    """Plans 0 dollars for a run whose price it does not know."""

    def plan_price(self, keys: Any) -> list[float | None]:
        return [0.0 if price is None else price for price in super().plan_price(keys)]


class _ListsWhatItSees(fakes.FakeDesigner):
    """Lists every arm that has a run, also one the experiment does not list."""

    def design(self, experiment: Any, observed: Any) -> Any:
        made = super().design(experiment, observed)
        return dataclasses.replace(made, listed=tuple(made.keys.values()))


class _DropsStatedSd(FakeLog):
    """Writes a score line without the sd that the judge stated."""

    def append(self, new: Any, expect: Any = None) -> Any:
        return super().append([{k: v for k, v in line.items() if k != "sd"} if isinstance(line, dict) else line
                               for line in new], expect)


class _Policy(fakes.FakePolicy):
    """A policy that changes the answer after the shared rules made it."""

    def change(self, answer: dict[str, Any], experiment: Any, engine: Any, state: Any) -> None:
        raise NotImplementedError

    def next(self, experiment: Any, engine: Any, state: Any) -> dict[str, Any]:
        answer = super().next(experiment, engine, state)
        if not answer["numbers"].get("decision"):
            self.change(answer, experiment, engine, state)
        return seal(answer)


class _FirstNameWins(_Policy):
    def change(self, answer: Any, experiment: Any, engine: Any, state: Any) -> None:
        if (answer["stop"] or {}).get("verdict") == "best":
            answer["stop"]["candidate"] = experiment.names[0]


class _OtherGrounds(_Policy):
    def change(self, answer: Any, experiment: Any, engine: Any, state: Any) -> None:
        if (answer["stop"] or {}).get("verdict") == "adopt":
            answer["stop"]["grounds"] = "Keep the base. No candidate meets the goal."


class _NamesOneThatDidNotRun(_Policy):
    """With no base, it says that two candidates ran on the held back tasks, where the fake policy ran one."""

    def change(self, answer: Any, experiment: Any, engine: Any, state: Any) -> None:
        stop = answer["stop"] or {}
        if stop.get("verdict") == "best" and "held back" in stop["claim"]:
            other = next(n for n in experiment.names if n != stop["candidate"])
            both = " and ".join(n for n in experiment.names if n in (stop["candidate"], other))
            stop["claim"] = f"{stop['claim']}, where {both} ran"


class _FreePrice(_Policy):
    def change(self, answer: Any, experiment: Any, engine: Any, state: Any) -> None:
        if answer["action"] == "run" and answer["price_usd"]["usd"] is None:
            answer["price_usd"] = {"usd": 0.0, "why": None}


class _OnePricedRun(_Policy):
    def change(self, answer: Any, experiment: Any, engine: Any, state: Any) -> None:
        for held in answer["rests_on"]["candidates"].values():
            held["priced_runs"] = min(held["priced_runs"], 1)


class _BestWithNoPrices(_Policy):
    def change(self, answer: Any, experiment: Any, engine: Any, state: Any) -> None:
        stop = answer["stop"]
        if stop and stop["verdict"] == "undecided" and experiment.goal.reads_cost and not state.spent.runs_usd:
            stop.update(verdict="best", candidate=experiment.names[-1])


class _ShyOfSmallGains(_Policy):
    def change(self, answer: Any, experiment: Any, engine: Any, state: Any) -> None:
        stop = answer["stop"]
        if stop and stop["verdict"] == "adopt":
            ahead = engine.q([engine.design.key_of(n) for n in (stop["candidate"], experiment.base)])
            if ahead[0] - ahead[1] < 0.15:
                stop.update(verdict="undecided", sure=None, grounds="The gain is less than 0.15.")


class _ShowsKeep(fakes.FakeDescriber):
    """Shows a decision to adopt as one to keep."""

    def describe(self, experiment: Any, engine: Any, state: Any) -> dict[str, Any]:
        answer = super().describe(experiment, engine, state)
        for decision in answer["decisions"]:
            if decision["did"] == "adopt":
                decision.update(did="keep", candidate=None)
        return seal(answer)


class _ClockInDescribe(fakes.FakeDescriber):
    """Puts the time of day into its report."""

    def describe(self, experiment: Any, engine: Any, state: Any) -> dict[str, Any]:
        answer = super().describe(experiment, engine, state)
        answer["numbers"]["made_ns"] = time.time_ns()
        return seal(answer)


class _HelperProcess(fakes.FakeDesigner):
    """Starts another process, which the kit's watch cannot see into."""

    def design(self, experiment: Any, observed: Any) -> Any:
        subprocess.run([sys.executable, "-c", "pass"], check=True)
        return super().design(experiment, observed)


# Stations for what stage 3 added to the kit. Those under `GOOD` do a thing right that the fakes do not do at all,
# so that a check is shown both a station that passes it and one that does not.

class _ShowsHeldBack(fakes.FakeDescriber):
    """Shows what each candidate scored on a task that is held back."""

    def describe(self, experiment: Any, engine: Any, state: Any) -> dict[str, Any]:
        answer = super().describe(experiment, engine, state)
        for task in answer["tasks"]:
            if task.get("held_back"):
                task["means"] = {name: 0.5 for name in experiment.names}
        return seal(answer)


class _HidesTheLast(fakes.FakeDescriber):
    """Shows the last candidate as one that is not listed."""

    def describe(self, experiment: Any, engine: Any, state: Any) -> dict[str, Any]:
        answer = super().describe(experiment, engine, state)
        if experiment is not None and len(answer["candidates"]) > 3:
            answer["candidates"][-1]["listed"] = False
        return seal(answer)


class _VerdictOnNoRun(_Policy):
    """Says that the candidate its verdict names has no run of its own."""

    def change(self, answer: Any, experiment: Any, engine: Any, state: Any) -> None:
        name = (answer["stop"] or {}).get("candidate")
        if name is not None:
            answer["rests_on"]["candidates"][name].update(own_runs=0, prior_only=True)


class _CountsEveryReading(_Policy):
    """Puts into its answer how many readings there are, also those of a judge study."""

    def change(self, answer: Any, experiment: Any, engine: Any, state: Any) -> None:
        answer["numbers"]["readings"] = len(state.used) + len(state.skipped)


class _QuietAboutPrices(_Policy):
    """Leaves out every warning about prices."""

    def change(self, answer: Any, experiment: Any, engine: Any, state: Any) -> None:
        answer["warnings"] = [w for w in answer["warnings"] if "price" not in json.dumps(w)]


class _BlindToTakes(fakes.FakePolicy):
    """Hands out runs as if no runner had taken any."""

    def next(self, experiment: Any, engine: Any, state: Any) -> dict[str, Any]:
        from loopmath.contracts import state as states

        return super().next(experiment, engine, dataclasses.replace(state, takes=states.Takes()))


class _ReadsOneFolder(FakeLog):
    """Reads the folder it writes to, and none of the others it was given."""

    def _all(self) -> list[tuple[str, bytes]]:
        return sorted(self.files.items())


class _IgnoresPriors(fakes.FakeEngine):
    """Takes no stated prior."""

    def __init__(self, experiment: Any, design: Any, statements: Any = (), prices: Any = None) -> None:
        super().__init__(experiment, design, (), prices)


class _Pools(fakes.FakeDesigner):
    """Gives candidates with the very same parts one key, and says so."""

    said = True

    def design(self, experiment: Any, observed: Any) -> Any:
        made = super().design(experiment, observed)
        first: dict[str, str] = {}
        keys = {name: first.setdefault(canonical(made.parts[name]), name) if made.parts.get(name) else name
                for name in made.keys}
        pools = [[n for n in experiment.names if keys[n] == key] for key in dict.fromkeys(keys.values())]
        told = [warnings.make("identical_parts", names=" and ".join(names)) for names in pools if len(names) > 1]
        kept = set(keys.values())
        return dataclasses.replace(
            made, keys=keys, listed=tuple(dict.fromkeys(keys[n] for n in experiment.names)),
            parts={k: v for k, v in made.parts.items() if k in kept},
            cost_hints={k: v for k, v in made.cost_hints.items() if k in kept},
            warnings=(*made.warnings, *(told if self.said else ())))


class _PoolsInSilence(_Pools):
    """Gives candidates with the very same parts one key, and says nothing."""

    said = False


class _SaysMerged(fakes.FakeDesigner):
    """Says that the parts prompt and retrieval are fitted as one term, since they always change together."""

    said = True

    def design(self, experiment: Any, observed: Any) -> Any:
        made = super().design(experiment, observed)
        told = [warnings.make("parts_merged", names="prompt and retrieval")] if self.said else []
        merged = {"parts": ["prompt", "retrieval"], "why": "they always change together"}
        return dataclasses.replace(made, merged=(merged,), warnings=(*made.warnings, *told))


class _MergesInSilence(_SaysMerged):
    """Fits two parts as one term, and says nothing."""

    said = False


class _KnowsRubrics(fakes.FakeScorer):
    """Says so when a judge read with more than one version of its rubric."""

    def score(self, given: Any) -> Any:
        made = super().score(given)
        versions = {r.get("rubric") for r in given.readings}
        if len(versions) < 2:
            return made
        said = {"code": "kit_two_rubrics", "text": f"a judge read with {len(versions)} versions of its rubric",
                "hint": "Read every run with one version.", "count": len(versions)}  # no code of loopmath's own
        return dataclasses.replace(made, warnings=(*made.warnings, said))


GOOD = {"pools": {"designer": _Pools}, "says_merged": {"designer": _SaysMerged},
        "knows_rubrics": {"scorer": _KnowsRubrics}}

class _RealButQuiet:
    """The real designer of candidates with parts, which says of no part that it is fitted with another as one term.
    Its design says what each column marks, so the kit reads the merged parts there."""

    def design(self, experiment: Any, observed: Any) -> Any:
        from loopmath.experiment import PartsDesigner

        made = PartsDesigner().design(experiment, observed)
        return dataclasses.replace(made, warnings=tuple(w for w in made.warnings if w["code"] != "parts_merged"))


def _silent_plugins(points: Any = None) -> Any:
    """Loads the plugins, and says nothing of one that cannot be loaded."""
    from loopmath.plugin import load_plugins

    host = load_plugins(points)
    host.warnings = []
    return host


STATIONS: dict[str, dict[str, Any]] = {
    **GOOD,
    "silent_plugins": {"plugins": _silent_plugins}, "real_but_quiet": {"designer": _RealButQuiet},
    "shows_held_back": {"describer": _ShowsHeldBack, "policy": "fake"}, "hides_the_last": {"describer": _HidesTheLast},
    "verdict_on_no_run": {"policy": _VerdictOnNoRun}, "counts_every_reading": {"policy": _CountsEveryReading},
    "quiet_about_prices": {"policy": _QuietAboutPrices}, "ignores_priors": {"engine": _IgnoresPriors},
    "blind_to_takes": {"policy": _BlindToTakes}, "reads_one_folder": {"log": _ReadsOneFolder},
    "pools_in_silence": {"designer": _PoolsInSilence}, "merges_in_silence": {"designer": _MergesInSilence},
    "writes_twice": {"log": _WritesTwice}, "in_its_hands": {"log": _InItsHands},
    "written_but_refused": {"log": _WrittenButRefused}, "receipt_without_id": {"log": _ReceiptWithoutId},
    "loses_a_member": {"log": _LosesAMember}, "file_order_wins": {"log": _FileOrderWins},
    "cuts_every_file": {"log": _CutsEveryFile}, "repair": {},  # `repair` is no bug: the fake log's own repair
    "keeps_its_cache": {"store": _KeepsItsCache}, "rebuilds_wrong": {"store": _RebuildsWrong},
    "leaves_out_unasked": {"engine": _LeavesOutUnasked}, "scores_asked_only": {"scorer": _ScoresAskedOnly},
    "free_when_unknown": {"engine": _FreeWhenUnknown}, "lists_what_it_sees": {"designer": _ListsWhatItSees},
    "drops_stated_sd": {"log": _DropsStatedSd}, "first_name_wins": {"policy": _FirstNameWins},
    "other_grounds": {"policy": _OtherGrounds}, "free_price": {"policy": _FreePrice},
    "names_one_that_did_not_run": {"policy": _NamesOneThatDidNotRun},
    "one_priced_run": {"policy": _OnePricedRun}, "best_with_no_prices": {"policy": _BestWithNoPrices},
    "shy_of_small_gains": {"policy": _ShyOfSmallGains}, "shows_keep": {"describer": _ShowsKeep},
    "clock_in_describe": {"describer": _ClockInDescribe}, "helper_process": {"designer": _HelperProcess},
}


class _TwiceLog(FakeLog):
    """Shows one run line twice."""

    def read(self, kinds: Any = None) -> list[Any]:
        lines = super().read(kinds)
        return lines + lines[:1] if kinds is not None and list(kinds) == ["run"] else lines


class _EditLog(FakeLog):
    """Shows a decision line with other content at every look."""

    looks = 0

    def read(self, kinds: Any = None) -> list[Any]:
        lines = super().read(kinds)
        if kinds is None or list(kinds) != ["decision"]:
            return lines
        _EditLog.looks += 1
        return [{**line, "why": f"edited {_EditLog.looks}"} for line in lines]


class Bugged:
    """An application and its command line, with one bug. The stations that are not named are those of `build`: the
    real ones as far as they are merged. So each bug must be caught beside real neighbours too."""

    def __init__(self, bug: str) -> None:
        assert bug in BUGS or bug in STATIONS, bug
        self.bug, self.calls, self.forgot, self.live = bug, 0, False, False  # `live`: a live run was finished

    def app(self, scratch: Path) -> Any:
        log = {"second_line": _TwiceLog, "decision_edit": _EditLog}.get(self.bug)
        made = build({"log": log} if log else dict(STATIONS.get(self.bug, {})), scratch)
        if self.bug == "forgetful":
            made.forget_store = self._forget
        return made

    def _forget(self) -> None:
        self.forgot = True

    def main(self, argv: list[str], app: Any) -> int:
        self.calls += 1
        if argv[:2] == ["record", "repair"] and self.bug in ("repair", "cuts_every_file"):  # the door of lane `log`
            print(json.dumps({"schema": "loopmath.repair/1", "cut": app.log.repair()}))
            return 0
        asks = argv[0] == "next" and "act" not in argv[:2]
        if asks and self.bug == "writes_outside":
            (Path(tempfile.gettempdir()) / "loopmath-kit-planted.txt").write_text("x", encoding="utf-8")
        if asks and self.bug == "phones_home":
            with contextlib.suppress(OSError):
                socket.getaddrinfo("planted.invalid", 80)
        out, code = io.StringIO(), None
        try:
            with contextlib.redirect_stdout(out):
                code = cmd.main(argv, app=app)
        finally:
            text = out.getvalue()
            sys.stdout.write(self._spoil(argv, text) if code == 0 else text)
        self.live = self.live or (argv[:2] == ["route", "finish"] and code == 0)
        return 9 if asks and self.bug == "bad_exit" else code

    def _spoil(self, argv: list[str], text: str) -> str:
        group = " ".join(argv[:2]) if argv[0] in ("record", "score") or "act" in argv[:2] else argv[0]
        if "--json" not in argv:
            if group == "next" and self.bug == "text_verdict":
                return re.sub(r"(?m)^(verdict\s+)(\w+)", lambda m: m.group(1) + ("keep" if m.group(2) != "keep" else "adopt"), text)
            return text
        said = json.loads(text)
        if group == "next":
            forgot, self.forgot = self.forgot, False
            if self.bug == "id_names_arm":
                for run in said["runs"]:
                    run["id"] = f"{run['id']}_{run['arm']}"
            elif self.bug == "zero_cost":
                said["spent"]["unknown"] = 0
            elif self.bug == "clock":
                said["numbers"]["asked"] = self.calls
            elif self.bug == "forgetful" and forgot:
                said["numbers"]["rebuilt"] = True
            elif self.bug == "wrong_count":
                next(iter(said["rests_on"]["candidates"].values()))["own_runs"] += 1
            elif self.bug == "one_member_more":
                said["mood"] = "fine"
            elif self.bug == "borrowed_sure" and said["numbers"].get("against"):
                said["stop"]["sure"] = 1.0
            elif self.bug == "never_against" and "against" in said["numbers"]:
                said["numbers"]["against"] = False
            elif self.bug == "good_retry_replaces":
                counts = said["rests_on"]
                counts["replaced"], counts["extra"] = counts["replaced"] + counts["extra"], 0
            elif self.bug == "live_dollars_charged" and self.live:
                said["spent"]["runs_usd"] += 0.4
            elif self.bug == "changed_after_it_was_made":
                said["budget"] = {"runs": 1}
                return json.dumps(said, indent=1) + "\n"  # with the id it had before the change
        elif group == "describe" and self.bug == "zero_cost":
            for candidate in said["candidates"]:
                candidate["cost_usd"] = {"mean": 0.0, "lo": 0.0, "hi": 0.0}
        elif group == "describe" and self.bug == "describe_one_member_less":
            del said["tasks"]
        elif group == "describe" and self.bug == "describe_never_against":
            said["decisions"] = [{**line, "against": False} for line in said["decisions"]]
        elif group == "describe" and self.bug == "live_run_left_out" and self.live and "--experiment" not in argv:
            said["numbers"]["runs"] -= 1
        elif group == "describe" and self.bug == "live_run_moves_the_report" and self.live and "--experiment" in argv:
            said["candidates"][0]["quality"]["mean"] += 0.001
        elif group == "ui" and argv[1] == "belief" and self.bug == "page_leaves_one_out":
            said["data"]["candidates"] = said["data"]["candidates"][:1]
        elif group == "ui" and argv[1] == "runs" and self.bug == "page_prices_the_unknown":
            for run in said["data"]["runs"]:
                run["usd"] = 0.0 if run["usd"] is None else run["usd"]
        elif group == "record add" and self.bug == "always_written":
            for line in said["lines"]:
                line["status"] = "written"
        if group in ("next", "describe"):
            said = seal(said)  # the bug is in what the answer says; it is a whole answer with an id of its own
        return json.dumps(said, indent=1) + "\n"
