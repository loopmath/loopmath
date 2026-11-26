"""One test class per interface. A module that implements an interface passes the class; the fakes pass it too.

Write a subclass whose name starts with `Test` and give it the factory:

    class TestFolderLog(LogContract):
        def make(self, folders): return FolderLog(folders)

Run it with pytest. A class uses only the contracts and the fakes of the other interfaces.
"""

from __future__ import annotations

import copy
import itertools
import math
import sys
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..ocp import conformance
from . import answers, builders, ext, fakes, fold, goals, lines, pipeline, printing
from . import experiment as experiments
from . import prices as price_tables
from . import state as st
from .canon import canonical, sha256
from .interfaces import Design, NotBuilt, ScoreInput
from .values import same_json

# Shared pieces.

AT = "2026-11-02T00:00:00+00:00"


def table() -> Any:
    """The packaged price table."""
    return price_tables.load()


def a_row(ident: str = "r-1", **more: Any) -> dict[str, Any]:
    """A run line of no experiment."""
    return {"schema": builders.ROW_SCHEMA, "id": ident, "task_id": "t1", **more}


def a_score(ident: str = "s-1", run: str = "r-1", **more: Any) -> dict[str, Any]:
    """A score line."""
    return {"schema": "loopmath.log/0.1", "kind": "score", "id": ident, "run": run, "judge": "j1", "name": "quality",
            "value": 0.5, "scale": "fraction", "at": AT, **more}


def an_input(**more: Any) -> dict[str, Any]:
    """The input of a small experiment."""
    return {"id": "exp-1", "tasks": {"ids": ["t1", "t2"]},
            "candidates": [{"name": "old", "base": True}, {"name": "new", "parts": {"prompt": "v2"}}],
            "goal": {"kind": "best_under_cost", "score": "quality"},
            "scoring": [{"name": "quality", "scale": "fraction"}], "judges": [{"id": "j1", "by": "model",
                                                                              "score": "quality"}], **more}


def an_experiment(**more: Any) -> Any:
    """The experiment of that input."""
    return experiments.read(experiments.from_input(an_input(**more)))


def a_truth(**more: Any) -> builders.Truth:
    """Two candidates on three tasks, the new one better and cheaper."""
    return builders.Truth(**{"arms": {"old": builders.Arm(0.5, 1.0, base=True),
                                      "new": builders.Arm(0.7, 0.6, {"prompt": "v2"})},
                             "tasks": {"t1": -0.1, "t2": 0.0, "t3": 0.1}, **more})


def define(app: Any, truth: builders.Truth, plan: builders.Plan) -> None:
    """Put the definition of an experiment in an application's log."""
    line, data = builders.define_line(builders.experiment_input(truth, plan), plan.start, price_tables.load(app.prices))
    app.log.attach(data)
    report = app.log.append([line])
    assert report.ok, report.to_dict()


def play(app: Any, truth: builders.Truth, plan: builders.Plan, seed: int = 0, most: int = 300,
         late: bool = True) -> dict[str, Any]:
    """Drive a whole loop as a customer would: define, then ask what is next, make the runs, write them, until the answer
    is to stop. Late readings come when the answer is to wait."""
    if plan.id not in {e.id for e in _experiments(app)}:
        define(app, truth, plan)
    held: list[dict[str, Any]] = []
    minute = 1
    for _ in range(most):
        answer = pipeline.next_answer(app, plan.id)
        assert not answers.next_problems(answer), answers.next_problems(answer)
        if answer["action"] == "stop":
            return answer
        if answer["action"] == "wait":
            if not held or not late:
                return answer
            assert app.log.append(held).ok
            held = []
            continue
        new = []
        for run in answer["runs"]:
            drawn = builders.draw_run(truth, plan, run, seed, minute)
            minute += 3
            new += drawn.lines
            held += drawn.late
        report = app.log.append(new)
        assert report.ok, report.to_dict()
    raise AssertionError(f"no stop after {most} answers")


FULL_PART = ("c_by_task", "lookahead", "lookahead_pairs", "lookahead_block", "effects")


def thin(factory: Any) -> Any:
    """An engine factory whose engines have the thin part alone."""
    def not_built(*given: Any, **more: Any) -> Any:
        raise NotBuilt("the full part of the engine is not built")

    def made(*given: Any, **more: Any) -> Any:
        engine = factory(*given, **more)
        for name in FULL_PART:
            setattr(engine, name, not_built)
        return engine

    return made


def _experiments(app: Any) -> list[Any]:
    pipeline.refresh(app)
    return app.store.experiments()


def _codes(found: Sequence[Mapping[str, Any]]) -> list[str]:
    return [w["code"] for w in found]


def _raises(kind: Any, call: Any, *given: Any) -> bool:
    try:
        call(*given)
    except kind:
        return True
    return False


# The log.


class LogContract:
    """The rules of `Log`."""

    def make(self, folders: Sequence[Path]) -> Any:
        """A log that writes to the first folder and reads the others."""
        raise NotImplementedError

    def put_raw(self, folder: Path, name: str, data: bytes) -> None:
        """Put bytes in a file of a folder, as a customer's own program would."""
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(data)

    def get_raw(self, folder: Path) -> dict[str, bytes]:
        """The log files of a folder."""
        return {p.name: p.read_bytes() for p in sorted(folder.glob("*.jsonl"))} if folder.is_dir() else {}

    def test_append_writes_once_and_reads_back(self, tmp_path: Path) -> None:
        log = self.make([tmp_path / "a"])
        report = log.append([a_row(), a_score()])
        assert report.ok and report.count("written") == 2 and report.stamp == log.stamp()
        assert [lines.line_id(x) for x in log.read(["run"])] == ["r-1"]
        assert log.read(["score"]) == [a_score()]
        before = self.get_raw(tmp_path / "a")
        again = log.append([a_row(), a_score()])
        assert again.ok and again.count("unchanged") == 2
        assert self.get_raw(tmp_path / "a") == before

    def test_the_file_is_named_by_the_writer(self, tmp_path: Path) -> None:
        log = self.make([tmp_path / "a"])
        log.append([a_row()])
        assert list(self.get_raw(tmp_path / "a")) == [f"{log.writer}.jsonl"]

    def test_the_same_id_with_other_content_is_refused_and_the_rest_taken(self, tmp_path: Path) -> None:
        log = self.make([tmp_path / "a"])
        log.append([a_row()])
        report = log.append([a_row(arm="x"), a_row("r-2")])
        assert [i.status for i in report.items] == ["refused", "written"]
        assert "r-1" in report.items[0].reason
        assert len(log.read(["run"])) == 2

    def test_it_writes_only_to_the_first_folder_and_checks_them_all(self, tmp_path: Path) -> None:
        self.make([tmp_path / "b"]).append([a_row()])
        theirs = self.get_raw(tmp_path / "b")
        log = self.make([tmp_path / "a", tmp_path / "b"])
        report = log.append([a_row(), a_row(arm="x"), a_row("r-2")])
        assert [i.status for i in report.items] == ["unchanged", "refused", "written"]
        assert self.get_raw(tmp_path / "b") == theirs
        assert len(log.read(["run"])) == 2

    def test_expect(self, tmp_path: Path) -> None:
        log = self.make([tmp_path / "a"])
        log.append([a_row()])
        stamp = log.stamp()
        assert log.append([a_row("r-2")], expect=stamp).ok
        late = log.append([a_row("r-3")], expect=stamp)
        assert late.moved and not late.ok and not late.count("written")
        assert len(log.read(["run"])) == 2

    def test_of_two_writers_that_expect_one_stamp_one_writes(self, tmp_path: Path) -> None:
        before = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)
        try:
            for n in range(20):
                logs = [self.make([tmp_path / f"a{n}"]) for _ in range(2)]
                logs[0].append([a_row()])
                stamp, start, reports = logs[0].stamp(), threading.Barrier(2), []

                def write(which: int) -> None:
                    start.wait()
                    reports.append(logs[which].append([a_row(f"r-{which}x")], expect=stamp))

                threads = [threading.Thread(target=write, args=(i,)) for i in range(2)]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join()
                assert sorted(r.moved for r in reports) == [False, True]
                assert sum(r.count("written") for r in reports) == 1 and len(logs[1].read(["run"])) == 2
        finally:
            sys.setswitchinterval(before)

    def test_a_file_is_attached_before_an_append_or_after_it(self, tmp_path: Path) -> None:
        """A file that a line names is part of the stamp, so none arrives between the check and the writing."""
        before = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)
        line, data = builders.define_line(an_input())
        rows = [a_row(f"r-{i}") for i in range(30)]
        since = time.perf_counter()
        self.make([tmp_path / "first"]).append(rows)
        took = time.perf_counter() - since
        try:
            for n in range(20):
                folder = tmp_path / f"a{n}"
                self.put_raw(folder, "theirs.jsonl", lines.to_bytes(line))
                logs = [self.make([folder]) for _ in range(2)]
                stamp, start, got = logs[0].stamp(), threading.Barrier(2), {}

                def write() -> None:
                    start.wait()
                    got["report"] = logs[0].append(rows, expect=stamp)

                def attach() -> None:
                    start.wait()
                    time.sleep(took * n / 16)  # before the check, between it and the writing, and after
                    logs[1].attach(data)
                    got["seen"] = logs[1].snapshot()

                threads = [threading.Thread(target=f) for f in (write, attach)]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join()
                assert got["report"].moved != bool(got["seen"].of(["run"])), "written on a stamp that held no more"
        finally:
            sys.setswitchinterval(before)

    def test_a_line_that_waits_never_keeps_out_what_it_waits_for(self, tmp_path: Path) -> None:
        row = a_row("r-1", experiment="exp-1", arm="new", cost={"usd": 1.23})
        bad = a_score("s-2", "r-1", replaces="s-none")
        defined, data = builders.define_line(an_input())
        for i, order in enumerate(itertools.permutations([defined, row, bad])):
            log = self.make([tmp_path / f"a{i}"])
            log.attach(data)
            said = {lines.line_id(x): log.append([x]).items[0].status for x in order}
            assert said[defined["id"]] == said["r-1"] == "written", order
            linked = lines.resolve(log.read(), log.attached)
            assert linked.runs["r-1"]["cost"] == {"usd": 1.23} and not linked.scores
            assert said["s-2"] == "refused" or list(linked.refused) == [("score", "s-2")]

    def test_a_refused_line_takes_no_other_with_it(self, tmp_path: Path) -> None:
        log = self.make([tmp_path / "a"])
        defined, data = builders.define_line(an_input())
        third = {"name": "third", "parts": {"v": "v3"}}
        joined = {**an_input(), "candidates": [*an_input()["candidates"], third]}
        other, more = builders.define_line(joined, "2026-01-01T00:00:00+00:00")
        for held in (data, more):
            log.attach(held)
        assert log.append([defined]).ok
        join = {"schema": defined["schema"], "kind": "experiment", "event": "candidate", "experiment": "exp-1",
                "id": "e-9", "candidate": {"name": "third", "parts": {"v": "v2"}}, "at": AT}
        for batch in ([other, join], [join, other]):
            said = {i.id: i.status for i in log.append(batch).items}
            assert said.pop(other["id"]) == "refused" and said["e-9"] in ("written", "unchanged")

    def test_an_id_names_one_line_whatever_its_kind(self, tmp_path: Path) -> None:
        log = self.make([tmp_path / "a"])
        report = log.append([a_row("x"), a_score("x", "x")])
        assert [i.status for i in report.items] == ["written", "refused"] and "run" in report.items[1].reason
        self.put_raw(tmp_path / "b", "other.jsonl", lines.to_bytes(a_row("y")) + lines.to_bytes(a_score("y", "y")))
        both = self.make([tmp_path / "a", tmp_path / "b"])
        assert sorted(lines.line_id(x) for x in both.read()) == ["x", "y"]
        assert "duplicate_id" in _codes(both.diagnostics())
        assert [i.status for i in both.append([a_score("x", "x"), a_row("y"), a_score("y", "y")]).items].count(
            "refused") == 2

    def test_a_line_that_would_undo_another_goes_alone(self, tmp_path: Path) -> None:
        log = self.make([tmp_path / "a"])
        one, data = builders.define_line(an_input())
        earlier, other = builders.define_line({**an_input(), "sure": 0.9}, "2026-01-01T00:00:00+00:00")
        unrelated, third = builders.define_line({**an_input(), "id": "exp-2"})
        for attached in (data, other, third):
            log.attach(attached)
        assert log.append([one]).ok
        for new in ([earlier, unrelated], [unrelated, earlier]):
            report = log.append(new)
            said = {i.id: i.status for i in report.items}
            assert said.pop(earlier["id"]) == "refused" and said.popitem()[1] in ("written", "unchanged")
        assert {x["id"] for x in log.read(["experiment"])} == {one["id"], unrelated["id"]}

    def test_a_stale_stamp_of_another_folder_counts_too(self, tmp_path: Path) -> None:
        other = self.make([tmp_path / "b"])
        log = self.make([tmp_path / "a", tmp_path / "b"])
        stamp = log.stamp()
        other.append([a_row()])
        assert log.append([a_row("r-2")], expect=stamp).moved

    def test_attached_files(self, tmp_path: Path) -> None:
        log = self.make([tmp_path / "a"])
        data = b'{"a": 1}'
        assert log.attach(data) == log.attach(data) == sha256(data)
        assert log.attached(sha256(data)) == data
        assert log.attached("0" * 64) is None
        assert self.make([tmp_path / "c", tmp_path / "a"]).attached(sha256(data)) == data

    def test_a_line_that_names_a_file_needs_it_first(self, tmp_path: Path) -> None:
        log = self.make([tmp_path / "a"])
        line, data = builders.define_line(an_input())
        assert log.append([line]).count("refused") == 1
        log.attach(data)
        assert log.append([line]).ok
        assert log.read(["experiment"]) == [line]

    def test_what_waits_is_kept_and_said(self, tmp_path: Path) -> None:
        log = self.make([tmp_path / "a"])
        report = log.append([a_score(run="r-9"), a_row(experiment="exp-9", arm="x")])
        assert report.ok
        assert "r-9" in " ".join(report.items[0].notes) and "exp-9" in " ".join(report.items[1].notes)
        assert len(log.read()) == 2

    def test_an_unknown_member_is_kept_and_counted(self, tmp_path: Path) -> None:
        log = self.make([tmp_path / "a"])
        report = log.append([a_score(colour="blue")])
        assert report.to_dict()["unknown_members"] == 1
        assert log.read(["score"])[0]["colour"] == "blue"

    def test_a_bad_line_of_an_experiment_is_refused(self, tmp_path: Path) -> None:
        log = self.make([tmp_path / "a"])
        bad = [a_row("r-1", experiment="exp-1"), a_row("r-2", experiment="exp-1", arm="x", chosen={"by": "luck"}),
               a_row("r-3", experiment="exp-1", arm="x", document={"sha256": "x"}), a_score(scale=None),
               a_score("s-2", scale="linear"), {"schema": "loopmath.log/0.1", "kind": "other", "id": "x", "at": AT}]
        report = log.append(bad)
        assert report.count("refused") == len(bad)
        assert not log.read() and not self.get_raw(tmp_path / "a").get(f"{log.writer}.jsonl")

    def test_a_broken_line_in_the_middle_refuses_that_line_only(self, tmp_path: Path) -> None:
        self.put_raw(tmp_path / "a", "theirs.jsonl",
                     lines.to_bytes(a_row()) + b"{not json\n" + lines.to_bytes(a_row("r-2")))
        log = self.make([tmp_path / "a"])
        assert {lines.line_id(x) for x in log.read()} == {"r-1", "r-2"}
        assert _codes(log.diagnostics()) == ["line_refused"]
        assert "theirs.jsonl:2" in log.diagnostics()[0]["text"]

    def test_a_line_that_fails_the_check_is_refused_at_reading_too(self, tmp_path: Path) -> None:
        self.put_raw(tmp_path / "a", "theirs.jsonl", lines.to_bytes(a_score(scale="other")) + lines.to_bytes(a_row()))
        log = self.make([tmp_path / "a"])
        assert len(log.read()) == 1 and _codes(log.diagnostics()) == ["line_refused"]

    def test_a_torn_last_line_is_read_around_and_cut_by_repair(self, tmp_path: Path) -> None:
        log = self.make([tmp_path / "a"])
        log.append([a_row()])
        name = f"{log.writer}.jsonl"
        whole = self.get_raw(tmp_path / "a")[name]
        self.put_raw(tmp_path / "a", name, whole + b'{"schema": "loopm')
        log = self.make([tmp_path / "a"])
        assert len(log.read()) == 1 and _codes(log.diagnostics()) == ["torn_line"]
        assert log.repair() == [name] and log.repair() == []
        assert self.get_raw(tmp_path / "a")[name] == whole and not log.diagnostics()

    def test_an_append_after_a_torn_line_loses_nothing(self, tmp_path: Path) -> None:
        log = self.make([tmp_path / "a"])
        log.append([a_row()])
        name = f"{log.writer}.jsonl"
        self.put_raw(tmp_path / "a", name, self.get_raw(tmp_path / "a")[name] + b'{"schema": "loopm')
        log = self.make([tmp_path / "a"])
        assert log.append([a_row("r-2")]).ok
        assert {lines.line_id(x) for x in log.read()} == {"r-1", "r-2"}

    def test_two_contents_under_one_id_settle_the_same_way_in_any_order(self, tmp_path: Path) -> None:
        early = a_row(ended_at="2026-11-02T10:00:00+02:00", arm="early")
        late = a_row(ended_at="2026-11-02T09:00:00+00:00", arm="late")
        found = []
        for i, (one, two) in enumerate(itertools.permutations([early, late])):
            folder = tmp_path / str(i)
            self.put_raw(folder, "1.jsonl", lines.to_bytes(one))
            self.put_raw(folder, "2.jsonl", lines.to_bytes(two))
            log = self.make([folder])
            found.append(log.read())
            assert _codes(log.diagnostics()) == ["duplicate_id"]
        assert found == [[early], [early]]

    def test_the_same_line_twice_is_one_line(self, tmp_path: Path) -> None:
        self.put_raw(tmp_path / "a", "1.jsonl", lines.to_bytes(a_row()) * 2)
        self.put_raw(tmp_path / "a", "2.jsonl", lines.to_bytes(a_row()))
        log = self.make([tmp_path / "a"])
        assert len(log.read()) == 1 and not log.diagnostics() and log.snapshot().duplicates == 2

    def test_a_missing_attached_file_waits(self, tmp_path: Path) -> None:
        line, data = builders.define_line(an_input())
        self.put_raw(tmp_path / "a", "1.jsonl", lines.to_bytes(line))
        log = self.make([tmp_path / "a"])
        before = log.stamp()
        assert not log.read() and _codes(log.diagnostics()) == ["waiting_document"]
        log.attach(data)
        assert log.read() == [line] and not log.diagnostics() and log.stamp() != before

    def test_split_over_files_and_folders(self, tmp_path: Path) -> None:
        built = builders.build_log(a_truth(late=0.2), builders.Plan(blocks=2), 1)
        every = built.lines + built.late
        whole = self.make([tmp_path / "whole"])
        assert built.put(whole).ok
        parts = [every[0::3], every[1::3], every[2::3]]
        for i, (a, b) in enumerate((("x", "y"), ("y", "x"))):
            folders = [tmp_path / f"{i}{a}", tmp_path / f"{i}{b}"]
            for folder, name, part in zip([folders[0], folders[0], folders[1]], ("1", "2", "3"), parts):
                self.put_raw(folder, f"{name}.jsonl", b"".join(map(lines.to_bytes, part[::-1 if i else 1])))
            log = self.make(folders)
            for data in built.files.values():
                log.attach(data)
            assert log.read() == whole.read()
            assert log.stamp() != whole.stamp()

    def test_the_stamp(self, tmp_path: Path) -> None:
        log = self.make([tmp_path / "a"])
        one = log.stamp()
        log.append([a_row()])
        two = log.stamp()
        assert one != two == log.stamp() == self.make([tmp_path / "a"]).stamp() == log.snapshot().stamp

    def test_two_takes_on_one_stamp_never_hold_the_same_key(self, tmp_path: Path) -> None:
        from ..app import build

        log = self.make([tmp_path / "a"])
        app = build({"log": lambda folders: log})
        truth, plan = a_truth(), builders.Plan()
        define(app, truth, plan)
        answer = pipeline.next_answer(app, plan.id)
        stamp = answer["as_of"]["log"]
        takes = [answers.take_line(answer, by=who, at=AT, now=answer["as_of"], writer=who) for who in ("one", "two")]
        assert log.append([takes[0]], expect=stamp).ok
        assert log.append([takes[1]], expect=stamp).moved
        after = pipeline.next_answer(app, plan.id)
        key = ("arm", "task_id", "pair")
        assert not {tuple(r[m] for m in key) for r in answer["runs"]} & {tuple(r[m] for m in key) for r in after["runs"]}


# The store.


class StoreContract:
    """The rules of `Store`."""

    def make(self, home: Path) -> Any:
        """A store under a folder."""
        raise NotImplementedError

    def _filled(self, tmp_path: Path, late: bool = True, **more: Any) -> tuple[Any, Any, Any]:
        built = builders.build_log(a_truth(late=0.3, **more), builders.Plan(blocks=2), 2)
        log, store = fakes.FakeLog(), self.make(tmp_path / "home")
        assert built.put(log, late).ok
        store.refresh(log, table())
        return built, log, store

    def test_it_holds_what_fold_makes(self, tmp_path: Path) -> None:
        _, log, store = self._filled(tmp_path, no_usd=0.2, failed=0.1)
        made = fold.fold(log.snapshot(), log.attached, table())
        assert canonical(store.runs(None)) == canonical(list(made.documents.values()))
        assert canonical(store.runs("exp-1")) == canonical([made.documents[r] for r in made.of["exp-1"]])
        assert store.as_of == made.as_of and store.report() == made.report
        assert store.decisions(None) == made.decisions and store.setup_lines("exp-1") == made.setup

    def test_every_document_passes_both_checks(self, tmp_path: Path) -> None:
        _, _, store = self._filled(tmp_path, no_usd=0.2, failed=0.1)
        flow = experiments.from_input(builders.experiment_input(a_truth(), builders.Plan(blocks=2)))
        for doc in store.runs(None):
            together = [f for several in conformance.validate_many([flow, doc]) for f in several]
            bad = [f for f in [*together, *conformance.validate_doc(doc)] if f.level == "error"]
            assert not bad, bad[:3]
            assert not ext.check_ext(doc)

    def test_a_run_is_found_by_the_id_of_its_line(self, tmp_path: Path) -> None:
        built, _, store = self._filled(tmp_path)
        ident = lines.line_id(built.lines[1])
        doc = store.run(ident)
        assert doc["run"]["ext"]["dev.loopmath.log"]["run"] == ident != doc["run"]["id"]
        assert _raises(KeyError, store.run, "nobody")

    def test_experiments(self, tmp_path: Path) -> None:
        _, _, store = self._filled(tmp_path)
        assert [e.id for e in store.experiments()] == ["exp-1"]
        assert store.experiment("exp-1").names == ("old", "new")
        assert _raises(KeyError, store.experiment, "nobody")
        assert store.runs("nobody") == [] and store.decisions("nobody") == []

    def test_a_late_score_edits_its_run(self, tmp_path: Path) -> None:
        built, log, store = self._filled(tmp_path, late=False)
        line = built.late[0]
        assert not store.run(line["run"])["run"]["signals"]
        log.append([line])
        store.refresh(log, table())
        signals = store.run(line["run"])["run"]["signals"]
        assert [s["id"] for s in signals] == [line["id"]]
        assert line["id"] in store.run(line["run"])["run"]["ext"]["dev.loopmath.log"]["lines"]

    def test_two_readings_by_one_judge_are_two_signals(self, tmp_path: Path) -> None:
        built, log, store = self._filled(tmp_path)
        run = lines.line_id(built.lines[1])
        before = len(store.run(run)["run"]["signals"])
        log.append([a_score("s-a", run, call="2"), a_score("s-b", run, call="3")])
        store.refresh(log, table())
        assert len(store.run(run)["run"]["signals"]) == before + 2

    def test_a_judge_that_is_twice_on_a_row_is_two_signals(self, tmp_path: Path) -> None:
        _, log, store = self._filled(tmp_path)
        judges = [{"id": "j1", "score": 0.2, "observed_at": "2026-11-02T00:00:00+00:00"},
                  {"id": "j1", "score": 0.8, "observed_at": "2026-11-03T00:00:00+00:00"}]
        assert log.append([a_row("r-j", experiment="exp-1", arm="new", outcome={"judges": judges})]).ok
        store.refresh(log, table())
        signals = store.run("r-j")["run"]["signals"]
        assert [s["value"] for s in signals] == [0.2, 0.8] and len({s["id"] for s in signals}) == 2

    def test_a_row_of_no_experiment_keeps_members_of_any_shape(self, tmp_path: Path) -> None:
        log, store = fakes.FakeLog(), self.make(tmp_path / "home")
        odd = [None, [], {}, "x", 1, ["a"], {"sha256": 3}]
        rows = [a_row(f"r-{m}-{i}", **{m: v}) for m in ("document", "replaces", "chosen") for i, v in enumerate(odd)]
        assert log.append(rows).ok
        store.refresh(log, table())
        assert len(store.runs(None)) == len(rows) and store.report() == []

    def test_a_score_that_waited_is_filled(self, tmp_path: Path) -> None:
        log, store = fakes.FakeLog(), self.make(tmp_path / "home")
        log.append([a_score(run="r-1")])
        store.refresh(log, table())
        assert _codes(store.report()) == ["waiting_run"]
        log.append([a_row()])
        store.refresh(log, table())
        assert store.report() == [] and len(store.run("r-1")["run"]["signals"]) == 1

    def test_nothing_changed_changes_nothing(self, tmp_path: Path) -> None:
        _, log, store = self._filled(tmp_path)
        before = canonical(store.runs(None))
        as_of = store.refresh(log, table())
        assert as_of == store.as_of and canonical(store.runs(None)) == before

    def test_the_order_of_lines_and_files_does_not_matter(self, tmp_path: Path) -> None:
        built, _, store = self._filled(tmp_path)
        log = fakes.FakeLog()
        for data in built.files.values():
            log.attach(data)
        every = (built.lines + built.late)[::-1]
        log.files = {"b.jsonl": b"".join(map(lines.to_bytes, every[::2])),
                     "a.jsonl": b"".join(map(lines.to_bytes, every[1::2]))}
        other = self.make(tmp_path / "other")
        other.refresh(log, table())
        assert canonical(other.runs(None)) == canonical(store.runs(None))

    def test_a_rebuild_gives_the_same_bytes(self, tmp_path: Path) -> None:
        _, log, store = self._filled(tmp_path)
        other = self.make(tmp_path / "other")
        other.refresh(log, table())
        assert canonical(other.runs(None)) == canonical(store.runs(None)) and other.as_of == store.as_of

    def test_a_rebuild_in_place_folds_again_and_keeps_the_answers(self, tmp_path: Path) -> None:
        _, log, store = self._filled(tmp_path)
        answer = answers.seal({"schema": "loopmath.next/1", "experiment": "exp-1"})
        store.cache("key_1", answer)
        before, said, as_of = store.runs(None), store.report(), store.as_of
        assert store.rebuild(log, table()) == as_of == store.as_of
        assert canonical(store.runs(None)) == canonical(before) and store.report() == said
        assert store.cached("key_1") == answer == store.answer(answer["id"])
        log.append([a_row("another")])
        assert store.rebuild(log, table()) != as_of and len(store.runs(None)) == len(before) + 1
        assert store.answer(answer["id"]) == answer

    def test_a_new_price_table_changes_worked_out_dollars_alone(self, tmp_path: Path) -> None:
        tokens = {"tokens": {"input": 1000000, "output": 1000}}
        log, store = fakes.FakeLog(), self.make(tmp_path / "home")
        log.append([a_row("paid", cost={"usd": 0.0000004}), a_row("made", model="claude-opus-5-5", cost=tokens),
                    a_row("none")])
        store.refresh(log, table())
        first = {r: pipeline_usd(store, r) for r in ("paid", "made", "none")}
        assert first["paid"] == (0.0000004, "paid") and first["none"] == (None, None)
        assert first["made"][1] == "worked_out" and first["made"][0] > 0
        dear = dearer(tmp_path)
        store.refresh(log, price_tables.load(dear))
        second = {r: pipeline_usd(store, r) for r in ("paid", "made", "none")}
        assert second["paid"] == first["paid"] and second["none"] == first["none"]
        assert second["made"][0] > first["made"][0]
        fresh = self.make(tmp_path / "fresh")
        fresh.refresh(log, price_tables.load(dear))
        assert canonical(fresh.runs(None)) == canonical(store.runs(None))

    def test_answers_are_cached_and_found_by_their_id(self, tmp_path: Path) -> None:
        _, log, store = self._filled(tmp_path)
        answer = answers.seal({"schema": "loopmath.next/1", "experiment": "exp-1"})
        assert store.cached("key_1") is None and store.answer(answer["id"]) is None
        store.cache("key_1", answer)
        assert store.cached("key_1") == answer == store.answer(answer["id"]) and store.cached("key_2") is None
        log.append([a_row("another")])
        store.refresh(log, table())
        assert store.answer(answer["id"]) == answer

    def test_decisions_and_setup_lines(self, tmp_path: Path) -> None:
        _, log, store = self._filled(tmp_path)
        keep = {"schema": "loopmath.log/0.1", "kind": "decision", "id": "d-1", "experiment": "exp-1", "did": "overrule",
                "target": "d-0", "by": "ana", "at": AT, "as_of": answers.plain_as_of(store.as_of)}
        log.append([{"schema": "loopmath.log/0.1", "kind": "experiment", "event": "candidate", "experiment": "exp-1",
                     "id": "e-2", "candidate": {"name": "newer", "parts": {"prompt": "v3"}}, "at": AT}, keep])
        store.refresh(log, table())
        assert store.decisions("exp-1") == [] and _codes(store.report()) == ["waiting_line"]
        assert store.experiment("exp-1").names == ("old", "new", "newer")
        assert [s["event"] for s in store.setup_lines("exp-1")] == ["define", "candidate"]
        assert store.setup_lines(None) == []


def pipeline_usd(store: Any, run: str) -> tuple[float | None, str | None]:
    """The dollars of a run in a store."""
    from .cost import run_usd

    return run_usd(store.run(run))


def dearer(folder: Path, factor: float = 3.0) -> Path:
    """A price table file whose every price is higher."""
    import re

    from ..price import DEFAULT_PRICES

    def raised(found: Any) -> str:
        return f"{found[1]} = {float(found[2]) * factor}"

    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "dearer.toml"
    text = Path(DEFAULT_PRICES).read_text("utf-8")
    path.write_text(re.sub(r"(?m)^(input|cache_read|cache_write|output) = ([0-9.]+)$", raised, text), "utf-8")
    return path


# The stations.


class ScorerContract:
    """The rules of `Scorer`."""

    def make(self) -> Any:
        """A scorer."""
        raise NotImplementedError

    def given(self, seed: int = 0, **more: Any) -> ScoreInput:
        """What a scorer takes, from a planted truth with two judges."""
        from ..app import build

        judges = {"j1": builders.Reader(noise=0.05), "j2": builders.Reader(bias=-0.1, noise=0.1, share=0.5)}
        built = builders.build_log(a_truth(**{"judges": judges, **more}), builders.Plan(blocks=3), seed)
        app = build()
        assert built.put(app.log).ok
        pipeline.refresh(app)
        found = app.store.experiment("exp-1")
        state = st.loop_state(app.store, found)
        return ScoreInput(found, tuple({"id": i, "arm": r.arm, "task": r.task, "block": state.counted[i].block}
                                       for i, r in sorted(state.runs.items())), tuple(state.used), tuple(state.skipped))

    def test_what_was_left_out_is_passed_on(self) -> None:
        given = self.given()
        left = given.readings[0]
        skipped = ({"id": "s-0", "run": left["run"], "judge": left["judge"], "name": left["name"], "why": "a reason"},)
        more = ScoreInput(given.experiment, given.runs, given.readings, skipped)
        result = self.make().score(more)
        assert [dict(s) for s in result.skipped] == [dict(s) for s in skipped]
        assert dict(result.quality) == dict(self.make().score(given).quality), "it is not read again"

    def test_every_run_with_a_reading_has_a_quality(self) -> None:
        given = self.given()
        result = self.make().score(given)
        assert set(result.quality) == {r["run"] for r in given.readings}
        for value, sd in result.quality.values():
            assert 0 <= value <= 1 and math.isfinite(sd) and sd >= 0

    def test_a_run_with_no_reading_has_none(self) -> None:
        given = self.given()
        left = given.readings[0]["run"]
        less = ScoreInput(given.experiment, given.runs, tuple(r for r in given.readings if r["run"] != left))
        assert left not in self.make().score(less).quality

    def test_nothing_gives_nothing(self) -> None:
        given = self.given()
        assert self.make().score(ScoreInput(given.experiment, given.runs, ())).quality == {}
        assert self.make().score(ScoreInput(given.experiment, (), ())).quality == {}

    def test_the_order_does_not_matter_and_nothing_given_is_changed(self) -> None:
        given = self.given()
        before = copy.deepcopy(given)
        one = self.make().score(given)
        two = self.make().score(ScoreInput(given.experiment, given.runs[::-1], given.readings[::-1]))
        assert given == before and set(one.quality) == set(two.quality)
        for run, (value, sd) in one.quality.items():
            assert math.isclose(value, two.quality[run][0], abs_tol=1e-9)
            assert math.isclose(sd, two.quality[run][1], abs_tol=1e-9)

    def test_a_quality_outside_the_range_is_cut_and_named(self) -> None:
        given = self.given(arms={"old": builders.Arm(0.97, base=True), "new": builders.Arm(0.99)})
        result = self.make().score(given)
        assert set(result.cut) <= set(result.quality)
        assert all(result.quality[r][0] in (0.0, 1.0) for r in result.cut)

    def test_judges_are_counted(self) -> None:
        given = self.given()
        result = self.make().score(given)
        for judge in {r["judge"] for r in given.readings}:
            held = result.judges[judge]
            assert held["readings"] == sum(r["judge"] == judge for r in given.readings)
            assert math.isfinite(held["bias"]) and held["noise"] >= 0

    def test_it_follows_the_truth(self) -> None:
        given = self.given(seed=3)
        quality = self.make().score(given).quality
        arms = {r["id"]: r["arm"] for r in given.runs}
        mean = {a: np.mean([v for r, (v, _) in quality.items() if arms[r] == a]) for a in ("old", "new")}
        assert mean["new"] - mean["old"] > 0.1


class DesignerContract:
    """The rules of `Designer`."""

    pools_identical_parts = True  # the fake gives every name a key of its own

    def make(self) -> Any:
        """A designer."""
        raise NotImplementedError

    def some(self, **more: Any) -> Any:
        """An experiment with parts."""
        return an_experiment(candidates=[{"name": "old", "base": True, "parts": {"model": "m1", "prompt": "a"}},
                                         {"name": "new", "parts": {"model": "m2", "prompt": "a"}},
                                         {"name": "twin", "parts": {"model": "m2", "prompt": "a"}},
                                         {"name": "box", "cost_hint_usd": 0.25}], **more)

    def test_every_name_has_a_key(self) -> None:
        found = self.some()
        design = self.make().design(found, ["old", "stray"])
        assert set(design.keys) == {*found.names, "stray"}
        assert {design.key_of(n) for n in found.names} == set(design.listed)
        assert design.key_of("stray") not in design.listed
        assert design.names_of(design.key_of("box")) == ("box",)

    def test_identical_parts(self) -> None:
        design = self.make().design(self.some(), [])
        same = design.key_of("new") == design.key_of("twin")
        assert same == self.pools_identical_parts
        assert len({design.key_of(n) for n in ("old", "new", "box")}) == 3
        assert not same or "identical_parts" in _codes(design.warnings)

    def test_candidates_with_no_parts_are_never_pooled(self) -> None:
        design = self.make().design(an_experiment(candidates=[{"name": "a", "base": True}, {"name": "b"}]), [])
        assert design.key_of("a") != design.key_of("b")

    def test_it_is_pure(self) -> None:
        found = self.some()
        one, two = self.make().design(found, ["x", "y"]), self.make().design(found, ["y", "x"])
        assert one == two and isinstance(one, Design)

    def test_rows_match_columns(self) -> None:
        design = self.make().design(self.some(), ["stray"])
        assert all(len(row) == len(design.columns) and set(map(math.isfinite, row)) <= {True}
                   for row in design.rows.values())
        assert design.cost_hints.get(design.key_of("box"), design.cost_hints.get("box")) == 0.25

    def grids(self) -> list[Any]:
        """Experiments whose parts give columns of every kind: one part, parts that change together, interactions."""
        def of(*parts: dict[str, Any], base: bool = True) -> Any:
            return an_experiment(candidates=[{"name": f"c{i}", "parts": p, **({"base": True} if base and not i else {})}
                                             for i, p in enumerate(parts)] + [{"name": "box"}])

        grid = [{"model": m, "prompt": p} for m in ("m1", "m2") for p in ("a", "b")]
        return [of(*grid), of(*grid, base=False), of(*grid, {"model": "m2", "prompt": "b", "tools": [1, 2.0]}),
                of({"prompt": "a", "tools": "x"}, {"prompt": "b", "tools": "y"}, {"prompt": "c", "tools": "x"}),
                of({"model": "m1", "effort": "low", "prompt": "a"}, {"model": "m2", "effort": "high", "prompt": "b"},
                   {"model": "m2", "effort": "high", "prompt": "b", "k": None}, {"model": "m1", "effort": 3})]

    def test_terms_say_what_each_column_marks(self) -> None:
        for found in [self.some(), *self.grids()]:
            design = self.make().design(found, ["stray"])
            assert len(design.terms) == len(design.columns)
            for j, terms in enumerate(design.terms):
                assert terms and all(term for term in terms)
                said = [(part, value) for term in terms for part, value in term.items()]
                assert len({part for part, _ in said}) == len(said)  # a key has one value of a part
                assert (design.part_of(j) == said[0]) == (len(said) == 1)
                for key, row in design.rows.items():
                    held = design.parts.get(key) or {}
                    has = all(part in held and same_json(held[part], value) for part, value in said)
                    assert row[j] == float(has), (design.columns[j], key)


class EngineThinContract:
    """The rules of `Engine`, its thin part."""

    def make(self, experiment: Any, design: Design, statements: Sequence[Any] = (), prices: Any = None) -> Any:
        """An engine with no runs."""
        raise NotImplementedError

    def setup_one(self, truth: builders.Truth | None = None, seed: int = 0, blocks: int = 3,
                  **plan: Any) -> tuple[Any, Design, list[st.RunRow]]:
        """An experiment, its design and its rows, from a planted truth, by the fakes of the other stations."""
        from ..app import build

        app = build()
        built = builders.build_log(truth or a_truth(), builders.Plan(blocks=blocks, **plan), seed)
        assert built.put(app.log).ok
        seen = pipeline.look(app, "exp-1")
        return seen.experiment, seen.design, st.run_rows(seen.state, seen.scores, seen.design, seen.experiment)

    def filled(self, *given: Any, **more: Any) -> tuple[Any, Any, list[st.RunRow]]:
        """An engine with the rows of a truth."""
        found, design, rows = self.setup_one(*given, **more)
        engine = self.make(found, design, (), table())
        engine.add(rows)
        return engine, found, rows

    def test_an_engine_with_a_full_fit_says_so_after_it(self) -> None:
        """`refit()` is the name of the full fit, for an engine that has one."""
        engine, _, _ = self.filled()
        if not hasattr(engine, "refit"):
            return
        quick = engine.q(engine.keys)
        engine.refit()
        full = engine.q(engine.keys)
        assert engine.fit_kind == "full" and len(full) == len(quick) and np.all(np.isfinite(full))

    def test_an_engine_with_no_runs_answers(self) -> None:
        found, design, _ = self.setup_one()
        engine = self.make(found, design, (), table())
        assert sorted(engine.keys) == sorted(set(design.keys.values()))
        assert engine.fit_kind in ("quick", "full") and isinstance(engine.name, str)
        mean, cov = engine.normal(engine.keys)
        assert np.all(np.isfinite(mean)) and np.all(np.diag(cov) > 0)
        assert np.all(np.isnan(engine.c(engine.keys)))
        for key in engine.keys:
            held = engine.support(key)
            assert held["own_runs"] == held["own_priced_runs"] == 0 and held["prior_only"]

    def test_shapes(self) -> None:
        engine, found, _ = self.filled()
        k, t = len(engine.keys), len(found.tasks)
        mean, cov = engine.normal(engine.keys)
        assert np.shape(mean) == (k,) and np.shape(cov) == (k, k)
        assert np.shape(engine.q(engine.keys[:1])) == (1,)
        for got in engine.by_task(engine.keys, list(found.tasks)):
            assert np.shape(got) == (k, t)
        for got in engine.draws(engine.keys, 7, np.random.default_rng(0)):
            assert np.shape(got) == (7, k)
        for got in (engine.c(engine.keys), *engine.c_interval(engine.keys, 0.9)):
            assert np.shape(got) == (k,)
        assert len(engine.plan_price(engine.keys)) == k

    def test_the_normal_is_one(self) -> None:
        engine, _, _ = self.filled()
        mean, cov = engine.normal(engine.keys)
        assert np.allclose(mean, engine.q(engine.keys), atol=1e-9) and np.allclose(cov, np.transpose(cov))
        assert np.linalg.eigvalsh(cov).min() > -1e-9
        flipped, turned = engine.normal(engine.keys[::-1])
        assert np.allclose(flipped, mean[::-1], atol=1e-9) and np.allclose(turned, cov[::-1, ::-1], atol=1e-9)

    def test_draws_follow_the_normal_and_their_seed(self) -> None:
        engine, _, _ = self.filled()
        mean, cov = engine.normal(engine.keys)
        q, c = engine.draws(engine.keys, 20000, np.random.default_rng(1))
        sd = np.sqrt(np.diag(cov))
        assert np.all(np.abs(np.mean(q, axis=0) - mean) < 5 * sd / math.sqrt(20000))
        assert np.allclose(np.cov(np.transpose(q)), cov, atol=0.06 * float(sd.max()) ** 2)
        again = engine.draws(engine.keys, 20000, np.random.default_rng(1))
        assert np.array_equal(q, again[0]) and np.array_equal(c, again[1], equal_nan=True)
        assert np.all(np.abs(np.mean(c, axis=0) / engine.c(engine.keys) - 1) < 0.05)

    def test_tasks_none_is_the_search_tasks_under_their_weights(self) -> None:
        engine, found, _ = self.filled(held_back=("t3",), more={"task_weights": {"t1": 3.0}})
        assert found.weight("t1") == 3.0 and found.tasks == ("t1", "t2")
        assert np.allclose(engine.q(engine.keys), engine.q(engine.keys, ["t1", "t2"]), atol=1e-9)
        by, _ = engine.by_task(engine.keys, ["t1", "t2", "t3"])
        assert np.allclose(engine.q(engine.keys), 0.75 * by[:, 0] + 0.25 * by[:, 1], atol=1e-6)
        assert np.allclose(engine.q(engine.keys, ["t3"]), by[:, 2], atol=1e-6)

    def test_adding_in_one_call_or_in_several_gives_the_same(self) -> None:
        found, design, rows = self.setup_one()
        one, two = self.make(found, design, (), table()), self.make(found, design, (), table())
        one.add(rows)
        for i in range(0, len(rows), 5):
            two.add(rows[i:i + 5])
            two.q(two.keys)
        two.add(rows[:3])
        assert np.allclose(one.q(one.keys), two.q(one.keys), atol=1e-6)
        assert np.allclose(one.normal(one.keys)[1], two.normal(one.keys)[1], atol=1e-6)
        assert all(one.support(k) == two.support(k) for k in one.keys)

    def test_cost_evidence(self) -> None:
        truth = builders.with_arm(a_truth(cost_sd=0.0), "new", usd=None, cost_hint_usd=0.25)
        engine, _, _ = self.filled(truth)
        c = engine.c(["old", "new"])
        assert math.isclose(c[0], 1.0, rel_tol=0.5) and math.isnan(c[1])
        lo, hi = engine.c_interval(["old", "new"], 0.9)
        assert lo[0] <= c[0] <= hi[0] and math.isnan(lo[1]) and math.isnan(hi[1])
        q, d = engine.draws(["old", "new"], 50, np.random.default_rng(0))
        assert np.all(np.isfinite(q)) and np.all(d[:, 0] > 0) and np.all(np.isnan(d[:, 1]))
        held = engine.support("new")
        assert held["own_runs"] == 9 and held["own_priced_runs"] == 0 and not held["prior_only"]
        assert engine.plan_price(["new"])[0] == 0.25

    def test_a_plan_price_comes_from_the_others_or_not_at_all(self) -> None:
        truth = builders.with_arm(a_truth(cost_sd=0.0), "new", usd=None)
        engine, _, _ = self.filled(truth)
        old, new = engine.plan_price(["old", "new"])
        assert math.isclose(old, new, rel_tol=1e-9) and math.isclose(old, float(engine.c(["old"])[0]), rel_tol=1e-9)
        none, _, _ = self.filled(builders.with_arm(truth, "old", usd=None))
        assert none.plan_price(["old", "new"]) == [None, None]

    def test_a_free_run_is_taken(self) -> None:
        engine, _, _ = self.filled(builders.with_arm(a_truth(), "new", usd=0.0))
        assert 0 <= engine.c(["new"])[0] < engine.c(["old"])[0] and engine.support("new")["own_priced_runs"] == 9

    def test_runs_and_support_are_plain_counts(self) -> None:
        engine, _, rows = self.filled()
        assert engine.runs("old", "t1") == 3 and engine.support("old")["own_runs"] == 9
        loose = [st.RunRow("loose", "old", "t1", 0.5, 0.05, 1.0, None, False)]
        engine.add(loose)
        assert engine.runs("old", "t1") == 4 and engine.support("old")["own_runs"] == 9

    def test_an_arm_that_is_not_listed_has_a_key_and_no_runs_of_its_own(self) -> None:
        found, _, rows = self.setup_one()
        design = Design(keys={"old": "old", "new": "new", "stray": "stray"}, listed=("old", "new"))
        engine = self.make(found, design, (), table())
        engine.add(rows + [st.RunRow("x", "stray", "t1", 0.9, 0.05, 2.0, None, False)])
        held = engine.support("stray")
        assert held["own_runs"] == 0 and not held["prior_only"] and math.isnan(engine.c(["stray"])[0])
        assert math.isfinite(engine.q(["stray"])[0])

    def test_it_recovers_the_truth(self) -> None:
        engine, _, _ = self.filled(blocks=10, seed=4)
        mean, cov = engine.normal(["old", "new"])
        gap, sd = mean[1] - mean[0], math.sqrt(cov[0][0] + cov[1][1] - 2 * cov[0][1])
        assert abs(gap - 0.2) < max(0.05, 3.5 * sd)
        assert sd < 0.08

    def test_more_runs_make_it_surer(self) -> None:
        few, _, _ = self.filled(blocks=2)
        many, _, _ = self.filled(blocks=8)
        contrast = np.array([1.0, -1.0])
        wide, narrow = (contrast @ e.normal(["new", "old"])[1] @ contrast for e in (few, many))
        assert narrow < wide

    def test_misfit_and_notes(self) -> None:
        engine, _, _ = self.filled()
        assert all(engine.misfit(k) is None or isinstance(engine.misfit(k), str) for k in engine.keys)
        assert all(isinstance(n, str) for n in engine.notes())


class EngineFullContract(EngineThinContract):
    """The rules of `Engine`, with its full part."""

    def test_cost_by_task(self) -> None:
        engine, found, _ = self.filled()
        got = engine.c_by_task(engine.keys, list(found.tasks))
        assert np.shape(got) == (len(engine.keys), len(found.tasks)) and np.all(got > 0)

    def test_a_lookahead_shrinks(self) -> None:
        engine, found, _ = self.filled()
        _, cov = engine.normal(engine.keys)
        for s, key in enumerate(engine.keys):
            shift, after = engine.lookahead(key, list(found.tasks))
            assert np.shape(shift) == np.shape(after) == (len(engine.keys),)
            assert np.all(after <= np.diag(cov) + 1e-9)
            assert shift[s] >= 0 and math.isclose(shift[s] ** 2, cov[s][s] - after[s], abs_tol=1e-9)

    def test_pairs_are_single_lookaheads(self) -> None:
        engine, found, _ = self.filled()
        pairs = [(k, t) for k in engine.keys for t in found.tasks]
        shift, after = engine.lookahead_pairs(pairs)
        for i, (key, task) in enumerate(pairs):
            one, var = engine.lookahead(key, [task])
            assert np.allclose(shift[i], one, atol=1e-8) and np.allclose(after[i], var, atol=1e-8)

    def test_a_block_is_taken_together(self) -> None:
        engine, _, _ = self.filled()
        keys = list(engine.keys)
        _, before = engine.normal(keys)
        pairs = [(k, "t1") for k in keys]
        after = engine.lookahead_block(pairs, keys)
        assert np.shape(after) == (len(keys),) * 2 and np.allclose(after, np.transpose(after), atol=1e-9)
        assert np.linalg.eigvalsh(np.asarray(before) - after).min() > -1e-9
        assert np.allclose(engine.lookahead_block(pairs[::-1], keys), after, atol=1e-8)
        assert np.allclose(np.diag(engine.lookahead_block(pairs[:1], keys)), engine.lookahead(*[keys[0], ["t1"]])[1],
                           atol=1e-8)
        assert np.allclose(engine.lookahead_block([], keys), before, atol=1e-9)
        contrast = np.array([1.0, -1.0])
        single = engine.lookahead_block(pairs[:1], keys)
        assert contrast @ after @ contrast < contrast @ single @ contrast

    def test_effects(self) -> None:
        engine, _, _ = self.filled(blocks=8)
        for held in engine.effects():
            assert {"part", "value", "effect", "sd", "lo", "hi"} <= set(held)
            assert held["lo"] <= held["effect"] <= held["hi"] and held["sd"] >= 0


class LiveBeliefContract:
    """The rules of `LiveBelief`."""

    def make(self) -> Any:
        """A belief with some runs behind it."""
        raise NotImplementedError

    def question(self) -> tuple[Any, list[Any]]:
        """A task and at least two configurations."""
        raise NotImplementedError

    def test_one_and_many_agree(self) -> None:
        belief, (task, configs) = self.make(), self.question()
        many = belief.predict_many(task, configs)
        assert [p.config for p in many] == [c.id for c in configs]
        assert [belief.predict(task, c).to_dict() for c in configs] == [p.to_dict() for p in many]

    def test_draws_go_with_predictions(self) -> None:
        belief, (task, configs) = self.make(), self.question()
        for (prediction, draws), one in zip(belief.predict_with_draws(task, configs), belief.predict_many(task, configs)):
            assert prediction.to_dict() == one.to_dict()
            assert len(draws["g"]) and np.all((np.asarray(draws["g"]) >= 0) & (np.asarray(draws["g"]) <= 1))
            assert 0 <= prediction.p_success.lo <= prediction.p_success.mean <= prediction.p_success.hi <= 1

    def test_the_rest(self) -> None:
        belief, (task, configs) = self.make(), self.question()
        found, info = belief.resolve_task(task)
        assert type(found) is type(task) and isinstance(info, dict)
        assert all(isinstance(n, int) for n in belief.support(task).values())
        assert all(isinstance(n, str) for n in belief.task_notes(task))
        ahead = belief.lookahead(task, configs[1], configs[0], configs)
        assert 0 <= ahead.p_beats_goal <= 1
        after = belief.conditioned(task, configs[0])
        assert math.isclose(after.predict(task, configs[0]).p_success.mean,
                            belief.predict(task, configs[0]).p_success.mean, abs_tol=0.2)

    def test_a_state_behind_it_answers_as_the_belief_does(self) -> None:
        """`state` is the fit that a search may read more of. It need not be there. Where it is, the two agree."""
        belief, (task, configs) = self.make(), self.question()
        state = getattr(belief, "state", None)
        if state is None:
            return
        assert [p.to_dict() for p in state.predict_many(task, configs)] == [
            p.to_dict() for p in belief.predict_many(task, configs)]
        assert state.support(task) == belief.support(task)


class PolicyContract:
    """The rules of `Policy`."""

    def make(self) -> Any:
        """A policy."""
        raise NotImplementedError

    def app(self, **use: Any) -> Any:
        """An application with this policy and the fakes."""
        from ..app import build

        return build({"policy": self.make, **use})

    def test_a_planted_gain_is_adopted(self) -> None:
        answer = play(self.app(), a_truth(), builders.Plan(budget={"runs": 120}), 1)
        assert answer["stop"]["verdict"] == "adopt" and answer["stop"]["candidate"] == "new"
        assert answer["stop"]["sure"] >= answer["stop"]["line"]

    def test_the_verdict_is_that_of_goals(self) -> None:
        for seed, quality in ((1, 0.7), (2, 0.5), (3, 0.3)):
            app = self.app()
            truth = builders.with_arm(a_truth(), "new", quality=quality)
            answer = play(app, truth, builders.Plan(budget={"runs": 60}), seed)
            seen = pipeline.look(app, "exp-1")
            looks = answers.looks_of(answer["stop"])  # the looks the policy read its line with
            found = goals.verdict(seen.engine, seen.experiment, seen.state, ended="done", looks=looks)
            assert (answer["stop"]["verdict"], answer["stop"]["candidate"]) == (found.verdict, found.candidate)
            assert answer["stop"]["line"] == goals.line_for(seen.experiment, looks)

    def test_it_is_pure(self) -> None:
        app = self.app()
        define(app, a_truth(), builders.Plan())
        seen = pipeline.look(app, "exp-1")
        one = app.policy.next(seen.experiment, seen.engine, seen.state)
        two = self.make().next(seen.experiment, seen.engine, seen.state)
        assert canonical(one) == canonical(two) and not answers.next_problems(one)

    def test_runs_come_in_whole_blocks_with_names_that_do_not_show(self) -> None:
        app = self.app()
        define(app, a_truth(), builders.Plan())
        runs = pipeline.next_answer(app, "exp-1")["runs"]
        blocks: dict[str, set[str]] = {}
        for run in runs:
            blocks.setdefault(run["pair"], set()).add(run["arm"])
            assert not any(n in run["id"] for n in ("old", "new"))
            assert run["pair"].startswith(run["task_id"] + "#") and run["purpose"] == "search"
            assert run["judges"] == ["j1"] and run["person"] is False
        assert blocks and all(held == {"old", "new"} for held in blocks.values())
        assert len({r["id"] for r in runs}) == len(runs)

    def test_it_waits_for_scores_and_not_for_ever(self) -> None:
        app = self.app()
        answer = play(app, a_truth(late=0.5), builders.Plan(budget={"runs": 24}), 1, late=False)
        assert answer["action"] in ("wait", "stop")
        if answer["action"] == "wait":
            seen = pipeline.look(app, "exp-1")
            assert set(answer["wait"]["blocking"]) <= set(seen.state.waiting()) and answer["wait"]["reason"]

    def test_a_taken_key_is_not_handed_out_again_until_it_is_freed(self) -> None:
        app = self.app()
        define(app, a_truth(), builders.Plan())
        answer = pipeline.next_answer(app, "exp-1")
        take = answers.take_line(answer, by="ana", at=AT, now=answer["as_of"], writer="one")
        app.log.append([take])
        again = pipeline.next_answer(app, "exp-1")
        keys = {(r["arm"], r["pair"]) for r in answer["runs"]}
        assert not keys & {(r["arm"], r["pair"]) for r in again["runs"]}
        app.log.append([answers.act_line("overrule", None, by="ana", at="2026-11-03T00:00:00+00:00", now=answer["as_of"],
                                         experiment="exp-1", target=take["id"])])
        freed = pipeline.next_answer(app, "exp-1")
        assert {(r["arm"], r["pair"]) for r in freed["runs"]} == keys

    def test_a_failed_run_is_tried_again_at_most_three_times(self) -> None:
        app = self.app()
        define(app, a_truth(), builders.Plan(budget={"runs": 200}))
        tried: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for minute in range(60):
            answer = pipeline.next_answer(app, "exp-1")
            if answer["action"] != "run":
                break
            rows = []
            for run in answer["runs"]:
                bad = run["pair"] == "t1#1" and run["arm"] == "new"
                drawn = builders.draw_run(a_truth(), builders.Plan(), run, 1, minute)
                row = drawn.row if not bad else {k: v for k, v in drawn.row.items() if k != "outcome"}
                if bad:
                    row["status"] = "failed"
                    tried.setdefault((run["arm"], run["pair"]), []).append(run)
                rows += [row] if bad else drawn.lines
            assert app.log.append(rows).ok
        runs = tried[("new", "t1#1")]
        assert len(runs) == st.TRIES and runs[0]["replaces"] is None
        assert [r["replaces"] for r in runs[1:]] == [r["id"] for r in runs[:-1]]
        assert len({r["id"] for r in runs}) == st.TRIES and answer["action"] == "stop"

    def test_a_decision_stands_until_it_is_overruled(self) -> None:
        app = self.app()
        answer = play(app, a_truth(), builders.Plan(budget={"runs": 120}), 1)
        line = answers.act_line("keep", answer, by="ana", at="2027-01-01T00:00:00+00:00", now=answer["as_of"])
        assert app.log.append([line]).ok
        held = pipeline.next_answer(app, "exp-1")
        assert held["action"] == "stop" and held["stop"]["verdict"] == "keep"
        assert held["numbers"]["decision"] == line["id"] and held["numbers"]["against"] is True
        app.log.append([answers.act_line("overrule", None, by="ana", at="2027-01-02T00:00:00+00:00",
                                         now=answer["as_of"], experiment="exp-1", target=line["id"])])
        assert pipeline.next_answer(app, "exp-1")["stop"]["verdict"] == "adopt"

    def test_the_budget_ends_it(self) -> None:
        app = self.app()
        truth = builders.with_arm(a_truth(), "new", quality=0.5)
        answer = play(app, truth, builders.Plan(budget={"runs": 8}), 5)
        seen = pipeline.look(app, "exp-1")
        assert seen.state.made() <= 8
        assert answer["stop"]["verdict"] == "undecided" and answer["stop"]["candidate"] == "new"
        assert answer["budget"]["runs_left"] >= 0

    def test_dollars_end_it_too(self) -> None:
        app = self.app()
        truth = builders.with_arm(a_truth(cost_sd=0.0), "new", quality=0.5)
        answer = play(app, truth, builders.Plan(budget={"usd": 6.0}), 5)
        assert answer["action"] == "stop"
        assert answer["spent"]["runs_usd"] <= 6.0 + 16 * 1.6  # the first answer is given before any price is known

    def test_a_thin_engine_is_enough(self) -> None:
        app = self.app(engine=thin(fakes.FakeEngine))
        answer = play(app, a_truth(), builders.Plan(budget={"runs": 120}), 1)
        assert answer["stop"]["verdict"] == "adopt"

    def test_a_decision_against_the_answer_borrows_no_number(self) -> None:
        for seed, quality, did in ((1, 0.7, "keep"), (5, 0.5, "keep"), (3, 0.3, "adopt")):
            app = self.app()
            answer = play(app, builders.with_arm(a_truth(), "new", quality=quality), builders.Plan(budget={"runs": 12}),
                          seed)
            line = answers.act_line(did, answer, by="ana", at="2027-01-01T00:00:00+00:00", now=answer["as_of"],
                                    candidate="new" if did == "adopt" else None)
            assert app.log.append([line]).ok
            held = pipeline.next_answer(app, "exp-1")
            same = answer["stop"]["verdict"] == did
            assert held["stop"]["verdict"] == did and held["numbers"] == {"decision": line["id"], "against": not same}
            assert held["stop"]["sure"] == (answer["stop"]["sure"] if same else None)
            assert held["stop"]["checked"] == (answer["stop"]["checked"] if same else [])
            assert "ana" in held["stop"]["grounds"] and not answers.next_problems(held)

    def test_no_verdict_rests_on_an_unknown_cost(self) -> None:
        truth = builders.with_arm(a_truth(), "new", usd=None)
        plan = builders.Plan(goal={"kind": "cheapest_within_margin", "margin": 0.1}, budget={"runs": 60})
        answer = play(self.app(), truth, plan, 1)
        assert answer["stop"]["verdict"] == "undecided" and answer["stop"]["sure"] is None
        assert any("cost" in n for n in answer["stop"]["not_checked"])


class DescriberContract:
    """The rules of `Describer`."""

    def make(self) -> Any:
        """A describer."""
        raise NotImplementedError

    def seen(self, **plan: Any) -> tuple[Any, Any]:
        """An application that has seen a whole experiment, with a run of an arm that is not listed."""
        from ..app import build

        app = build({"describer": self.make})
        truth = a_truth(criteria={"tone": 0.05, "facts": -0.05})
        built = builders.build_log(truth, builders.Plan(blocks=3, **plan), 1)
        assert built.put(app.log).ok
        stray = {**a_row("stray-1", experiment="exp-1", arm="stray"), "cost": {"usd": 3.0}}
        assert app.log.append([stray, a_score("stray-s", "stray-1")]).ok
        return app, pipeline.look(app, "exp-1")

    def test_it_holds_every_candidate(self) -> None:
        app, seen = self.seen()
        report = app.describer.describe(seen.experiment, seen.engine, seen.state)
        assert not answers.describe_problems(report)
        held = {c["name"]: c for c in report["candidates"]}
        assert set(held) == {"old", "new", "stray"}
        assert held["old"]["base"] and held["new"]["listed"] and not held["stray"]["listed"]
        for one in held.values():
            assert one["quality"]["lo"] <= one["quality"]["mean"] <= one["quality"]["hi"]
        assert held["new"]["cost_usd"]["mean"] > 0 and held["stray"]["cost_usd"] is None
        assert held["new"]["sure"] == goals.sure(seen.engine, seen.experiment, "new")

    def test_tasks_and_criteria(self) -> None:
        app, seen = self.seen()
        report = app.describer.describe(seen.experiment, seen.engine, seen.state)
        assert {t["task"] for t in report["tasks"]} == {"t1", "t2", "t3"}
        assert {c["criterion"] for c in report["criteria"]} == {"tone", "facts"}

    def test_a_held_back_task_shows_no_numbers(self) -> None:
        app, seen = self.seen(held_back=("t3",))
        report = app.describer.describe(seen.experiment, seen.engine, seen.state)
        held = [t for t in report["tasks"] if t["task"] == "t3"]
        assert all(t["held_back"] and t["means"] is None for t in held)
        assert not [w for w in report["lost_where"] if w["where"] == "t3"]

    def test_decisions_show_whether_they_went_against_the_answer(self) -> None:
        app, _ = self.seen()
        answer = pipeline.next_answer(app, "exp-1")
        app.log.append([answers.act_line("keep", answer, by="ana", at="2027-01-01T00:00:00+00:00", now=answer["as_of"])])
        report = pipeline.describe_answer(app, "exp-1")
        assert [(d["did"], d["by"], d["against"]) for d in report["decisions"]] == [("keep", "ana", True)]

    def test_everything_in_the_log(self) -> None:
        app, _ = self.seen()
        app.log.append([a_row("alone")])
        report = pipeline.describe_answer(app, None)
        assert report["experiment"] is None and not answers.describe_problems(report)
        assert "exp-1" in printing.render(report)

    def test_it_is_pure_and_prints(self) -> None:
        app, seen = self.seen()
        one = app.describer.describe(seen.experiment, seen.engine, seen.state)
        two = self.make().describe(seen.experiment, seen.engine, seen.state)
        assert canonical(one) == canonical(two)
        text = printing.render(one)
        assert all(name in text for name in ("old", "new", "stray"))

    def test_a_thin_engine_is_enough(self) -> None:
        from ..app import build

        app = build({"describer": self.make, "engine": thin(fakes.FakeEngine)})
        define(app, a_truth(), builders.Plan())
        report = pipeline.describe_answer(app, "exp-1")
        assert not answers.describe_problems(report) and report["parts"] == []

    def test_it_says_what_it_rests_on_with_no_experiment_named(self) -> None:
        app, seen = self.seen()
        report = pipeline.describe_answer(app, None)
        one = pipeline.describe_answer(app, "exp-1")["rests_on"]
        held = report["rests_on"]["experiments"]["exp-1"]
        assert held["not_asked_runs"] >= seen.state.count(st.NOT_ASKED) - 1 and held["undeclared"] == one["undeclared"]
        assert held["own_runs"] == sum(c["own_runs"] for c in one["candidates"].values())
        assert "exp-1" in printing.render(report)

    def test_it_works_with_no_runs(self) -> None:
        from ..app import build

        app = build({"describer": self.make})
        define(app, a_truth(), builders.Plan())
        report = pipeline.describe_answer(app, "exp-1")
        assert not answers.describe_problems(report) and len(report["candidates"]) == 2


class GeneratorContract:
    """The rules of `Generator`."""

    def make(self) -> Any:
        """A generator."""
        raise NotImplementedError

    def given(self) -> tuple[Any, Any]:
        """An experiment and a report on it."""
        from ..app import build

        app = build()
        truth = builders.with_arm(builders.with_arm(a_truth(), "other", quality=0.6, parts={"tool": "t2"}), "old",
                                  parts={"prompt": "v1", "tool": "t1"})
        define(app, truth, builders.Plan())
        seen = pipeline.look(app, "exp-1")
        return seen.experiment, app.describer.describe(seen.experiment, seen.engine, seen.state)

    def test_what_it_proposes_could_join(self) -> None:
        found, report = self.given()
        got = self.make().propose(found, report, {"count": 3})
        assert len(got) <= 3 and len({c.name for c in got}) == len(got)
        for one in got:
            assert one.name not in found.names and not one.base
            assert not lines.candidate_problems({"name": one.name, "parts": dict(one.parts)})

    def test_a_part_takes_a_value_it_may_take(self) -> None:
        found, report = self.given()
        got = self.make().propose(found, report, {"parts": {"tool": ["t1", "t3"]}, "count": 50})
        assert "t3" in {c.parts.get("tool") for c in got}
        assert {c.parts.get("tool") for c in got} <= {"t1", "t3", *(c.parts.get("tool") for c in found.candidates)}

    def test_it_is_pure(self) -> None:
        found, report = self.given()
        assert self.make().propose(found, report, {}) == self.make().propose(found, report, {})


class PriorSourceContract:
    """The rules of `PriorSource`."""

    def make(self, log: Any) -> Any:
        """A prior source that reads a log."""
        raise NotImplementedError

    def test_stated_priors_hold_until_they_are_removed(self) -> None:
        from ..app import build

        app = build()
        define(app, a_truth(), builders.Plan())
        said = {"about": "quality", "candidate": "new", "versus": "old", "value": 0.0, "sd": 0.05}
        line = {"schema": "loopmath.log/0.1", "kind": "experiment", "event": "prior", "experiment": "exp-1", "id": "p-1",
                "statement": said, "at": AT}
        source = self.make(app.log)
        pipeline.refresh(app)
        assert source.statements(app.store.experiment("exp-1")) == []
        app.log.append([line])
        pipeline.refresh(app)
        got = source.statements(app.store.experiment("exp-1"))
        assert len(got) == 1 and {k: got[0][k] for k in said} == said and not lines.statement_problems(got[0])
        app.log.append([{"schema": "loopmath.log/0.1", "kind": "experiment", "event": "prior_remove",
                         "experiment": "exp-1", "id": "p-2", "target": "p-1", "at": "2026-11-03T00:00:00+00:00"}])
        pipeline.refresh(app)
        assert source.statements(app.store.experiment("exp-1")) == []

    def test_with_nothing_imported_nothing_is_shared(self) -> None:
        from ..app import build

        app = build()
        define(app, a_truth(), builders.Plan())
        source = self.make(app.log)
        pipeline.refresh(app)
        for experiment in (None, app.store.experiment("exp-1")):
            assert list(source.shared(experiment)) == [] and list(source.documents(experiment)) == []


class PluginHostContract:
    """The rules of `PluginHost`."""

    def make(self) -> Any:
        """A plugin host."""
        raise NotImplementedError

    def test_a_name_is_given_once(self) -> None:
        host = self.make()
        host.add_command("record", "mine", lambda parser: None)
        host.add_generator("mine", object)
        host.add_adapter("mine", object)
        assert _raises(ValueError, host.add_command, "record", "mine", None)
        assert _raises(ValueError, host.add_generator, "mine", None)
        assert _raises(ValueError, host.add_adapter, "mine", None)

    def test_what_was_added_can_be_read(self) -> None:
        host = self.make()
        assert dict(host.added) == {}

        def command(parser: Any) -> None:
            """A command."""

        def generator() -> None:
            """A generator."""

        def adapter() -> None:
            """An adapter."""

        host.add_command("record", "mine", command)
        host.add_generator("mine", generator)
        host.add_adapter("mine", adapter)
        assert dict(host.added) == {("command", "record", "mine"): command, ("generator", "mine"): generator,
                                    ("adapter", "mine"): adapter}
        assert _raises(ValueError, host.add_generator, "mine", generator)
        assert host.added[("generator", "mine")] is generator  # a name that is taken keeps what it had
