"""Every call from the thin tier into the rest of loopmath, in one place.

The made up customer uses the public commands only, as a real customer's agent would. It runs them in process,
on an application it was given, so that a lane can run the same scenarios on its own module with the other
stations fake (plans/02-thin-path.md section 1). When a name in `loopmath.cmd` or `loopmath.app` moves, this file
changes and no other.
"""

from __future__ import annotations

import contextlib
import io
import json
import re
import shutil
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

# What a command may exit with: the codes of `loopmath/output.py`. 1 is also what `record add` gives when a line
# was refused, and 2 what a wrong command line gives.
KNOWN_EXITS = (0, 1, 2, 3, 4, 5)
NOT_BUILT, USAGE = 3, 2
CRASHED = 70  # the kit's own code for a command that raised


@dataclass
class Step:
    """One command the customer ran, and what came back."""

    argv: tuple[str, ...]
    code: int
    out: str  # what it printed for the caller
    err: str = ""  # what it printed for a person, when something went wrong
    data: Any = None  # the parsed JSON, when the command was asked for JSON and printed some

    @property
    def group(self) -> str:
        return self.argv[0]

    @property
    def unbuilt(self) -> bool:
        """The command is not there yet: its group says so, or the group does not know its name."""
        return self.code == NOT_BUILT or (self.code == USAGE and any(
            said in self.err for said in ("invalid choice", "unrecognized arguments")))

    @property
    def said(self) -> str:
        """Everything it printed, cut short, for a problem's text."""
        return (self.err.strip() or self.out.strip())[-300:]


@dataclass
class Seam:
    """An application, a scratch folder, and the commands run on them so far."""

    app: Any
    scratch: Path
    main: Callable[..., int | None] | None = None  # the command line; None means `loopmath.cmd.main`
    steps: list[Step] = field(default_factory=list)
    unbuilt: set[str] = field(default_factory=set)  # the commands the kit asked for that are not there yet
    joined: list["Seam"] = field(default_factory=list)  # the machines whose logs this one reads beside its own
    _written: int = 0
    _colds: int = 0
    _can_forget: bool | None = None

    @property
    def fake(self) -> frozenset[str]:
        """The stations of this application that are fakes, of those that have a real one."""
        from loopmath import app as apps

        use = getattr(self.app, "use", None) or {}
        return frozenset(name for name, real in apps.REAL.items()
                         if getattr(use.get(name), "stands_for", use.get(name)) is not real)

    def cmd(self, *argv: str, as_json: bool = True, keep: bool = True) -> Step:
        """Run one public command in process and return what it printed. `keep=False` is for a question the
        kit asks for its own checks; it is not part of what the customer did."""
        main = self.main
        if main is None:
            from loopmath import cmd as command_line  # late, so that the scenarios can be listed with no app

            main = command_line.main
        full = (*argv, "--json") if as_json else argv
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = main(list(full), app=self.app)
            except SystemExit as stop:  # argparse leaves this way
                code = stop.code if isinstance(stop.code, int) else 1
            except Exception:  # a command never raises; the checks name it by this code
                code = CRASHED
                err.write(traceback.format_exc())
        step = Step(tuple(argv), int(code or 0), out.getvalue(), err.getvalue(),
                    _parse(out.getvalue()) if as_json else None)
        if step.unbuilt:  # not something the customer did, and what hangs on it cannot be checked
            self.unbuilt.add(command_name(argv))
        elif keep:
            self.steps.append(step)
        return step

    def at_once(self, first: Sequence[str], second: Sequence[str]) -> tuple[Step, Step]:
        """Run two commands as two processes do that run at one time: the second runs from its start to its end at
        the moment the first is about to write to the log. So the first has read the log as it was before the
        second wrote, and finds at its own write that the log moved. Where the first writes nothing, the second runs
        after it. Like a new price table, this is nothing a customer does with one command: two processes do it.
        The door is the log's own `append`."""
        log, ran = self.app.log, []
        append = log.append

        def write(*args: Any, **more: Any) -> Any:
            if not ran:
                ran.append(None)  # before the command, so that its own write does not start it again
                ran[0] = self.cmd(*second)
            return append(*args, **more)

        log.append = write
        try:
            one = self.cmd(*first)
        finally:
            del log.append
        if not ran:
            ran.append(self.cmd(*second))
        return one, ran[0]

    def file(self, name: str, content: Any) -> str:
        """Write one input file under the scratch folder and return its path. Lines go one JSON object a line."""
        self._written += 1
        path = self.scratch / "in" / f"{self._written:04d}-{name}"
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, (list, tuple)):
            text = "".join(json.dumps(line, sort_keys=True, separators=(",", ":")) + "\n" for line in content)
        elif isinstance(content, (dict,)):
            text = json.dumps(content, sort_keys=True, indent=1) + "\n"
        else:
            text = str(content)
        path.write_text(text, encoding="utf-8")
        return str(path)

    def add(self, lines: Sequence[dict[str, Any]], name: str = "lines.jsonl") -> Step:
        """Give lines to `record add`, as an adapter does."""
        return self.cmd("record", "add", self.file(name, list(lines)))

    def raise_prices(self, factor: float) -> None:
        """Give the application a price table in which every rate is `factor` times the packaged one. This is
        the one thing the kit does that a customer cannot do with a command: a new price table comes with a new
        loopmath. The application reads the path in `app.prices` at every command."""
        if not hasattr(self.app, "prices"):
            raise Unwired("the application has no `prices` to point at another price table")
        from loopmath.price import DEFAULT_PRICES

        def scaled(found: re.Match) -> str:
            return f"{found.group(1)}{float(found.group(2)) * factor:.6f}"

        text = re.sub(r"(?m)^(\s*(?:input|cache_read|cache_write|output)\s*=\s*)([0-9.]+)", scaled,
                      DEFAULT_PRICES.read_text(encoding="utf-8"))
        self.app.prices = self.file("prices.toml", text)

    def break_plugins(self) -> tuple[str, ...]:
        """Install three plugins that are no good, and start again as a new process: one whose package is gone, one
        that raises when it is loaded, and one that wants the name of a command of the core. Beside a new price table
        this is the other thing the kit does that a customer cannot do with a command: a plugin comes with a package
        that is installed. Gives their names, or none when the application's host loads no plugins."""
        from importlib.metadata import EntryPoint

        group = "loopmath.plugins"
        return self.with_plugins([EntryPoint("kit-gone", "loopmath_kit_no_such_package:join", group),
                                  EntryPoint("kit-raises", "loopmath.kit.thin.faults:plugin_that_raises", group),
                                  EntryPoint("kit-takes", "loopmath.kit.thin.faults:plugin_that_takes_a_command",
                                             group)])

    def with_plugins(self, points: Sequence[Any]) -> tuple[str, ...]:
        """Start again as a new process whose host finds these entry points of plugins, as it would find those of
        installed packages. Once for a seam. Gives their names, or none when the application's host loads no
        plugins."""
        loads = self.app.use.get("plugins")
        try:
            loads(points)
        except TypeError:  # a host that is given no entry points: the fake one
            return ()

        def with_these() -> Any:
            return loads(points)

        with_these.stands_for = getattr(loads, "stands_for", loads)
        self.app.use["plugins"] = with_these
        self.restart()
        return tuple(point.name for point in points)

    def restart(self) -> None:
        """A new process: a new application on the same root folder and the same log. Nothing that the old one
        held in its hands is there any more; what it wrote is."""
        from loopmath.app import App

        old = self.app
        self.app = App(dict(old.use), old.home, tuple(old.logs), old.prices, _own=old._own)
        if hasattr(old, "forget_store"):  # a door a test put on the application
            self.app.forget_store = old.forget_store

    def second(self, name: str, named: bool = True) -> "Seam":
        """A second machine: a root folder of its own under the scratch folder, a writer's name of its own, and a
        copy of this machine's log as it is now, which it reads beside the log it writes. It sets both as a customer
        does (`log.writer`, `log.folders`). What this machine writes from now on it does not see.

        With `named` false it sets no writer's name, as two machines that are called the same: then both write a
        file of one name, each in its own folder."""
        from loopmath.app import App

        if getattr(self.app, "home", None) is None:
            raise Unwired("the application has no root folder, so no second machine's log can be read beside its own")
        held, on_disk = self._files()
        scratch = self.scratch / name
        seen = scratch / "seen"
        (scratch / "home").mkdir(parents=True)
        other = Seam(App(dict(self.app.use), scratch / "home", (), self.app.prices, _own=self.app._own), scratch,
                     self.main)
        if on_disk:
            seen.mkdir()
            for path in held.glob("*.jsonl"):
                shutil.copy2(path, seen / path.name)
            if (held / "docs").is_dir():
                shutil.copytree(held / "docs", seen / "docs")
        else:
            copy = type(self.app.log)([seen])
            copy.files.update(held)
            copy.docs.update(getattr(self.app.log, "docs", {}))
        if named:
            other.cmd("self", "config", "set", "log.writer", name)
        other.cmd("self", "config", "set", "log.folders", json.dumps([str(other.app.folders()[0]), str(seen)]))
        other.restart()  # a log has its writer's name and its folders from the start of its process
        return other

    def join(self, other: "Seam") -> None:
        """Read another machine's log beside this one's, by the setting a customer has for it (`log.folders`), and
        start again as a new process. This machine's own folder stays the one that is written to."""
        mine, theirs = self.app.folders()[0], other.app.folders()[0]
        if self.app.logs:  # an application that was given its folders reads no setting for them
            self.app.logs = (*self.app.logs, theirs)
        else:
            self.cmd("self", "config", "set", "log.folders", json.dumps([str(mine), str(theirs)]))
        self.joined.append(other)
        self.restart()

    def can_forget(self) -> bool:
        """Whether the store can be thrown away in place: by `self rebuild`, or because it is the fake one."""
        from loopmath.contracts.fakes import FakeStore

        if self._can_forget is None:
            self._can_forget = hasattr(self.app, "forget_store") or isinstance(self.app.store, FakeStore) or \
                not self.cmd("self", "rebuild", "--help", as_json=False, keep=False).unbuilt
        return self._can_forget

    def forget_store(self) -> bool:
        """Throw the store away where it is, so that the next command builds it again from the log, and start
        again as a new process. The door for it is the command `self rebuild`. The fake store is dropped from
        the place where the fake keeps it. Says whether it could."""
        from loopmath.contracts.fakes import FakeStore

        forget = getattr(self.app, "forget_store", None)
        if forget is not None:
            forget()
            return True
        rebuild, fake = self.cmd("self", "rebuild", keep=False), isinstance(self.app.store, FakeStore)
        if not rebuild.unbuilt and rebuild.code != 0:
            raise AssertionError(f"`self rebuild` exited {rebuild.code}: {rebuild.said}")
        if fake:  # also when the command is there: it is the door of the real store, and may not reach the fake
            FakeStore._kept.pop(str(self.app.home), None)
        elif rebuild.unbuilt:
            return False
        self.restart()
        return True

    def poison(self, what: str, experiment: str) -> bool:
        """Change the cached answer of `next` or `describe` on the state of now, through the store's own door.
        The fake store loses it when it is thrown away. The real one keeps its answers beside what it folds
        (plans/02-thin-path.md section 3, rule 6), so it must see that this one no longer fits its id, and not
        serve it. Says whether there was an answer to change."""
        from loopmath.contracts import pipeline

        try:
            pipeline.refresh(self.app)
            key = pipeline.key_of(self.app, what, experiment)
            held = self.app.store.cached(key)
            if held is None:
                return False
            self.app.store.cache(key, {**held, "numbers": {**(held.get("numbers") or {}), "kit_changed_this": True}})
        except Exception:  # a store may refuse an answer that was changed; then there is nothing to lose
            return False
        return True

    def uncached(self, what: str, experiment: str) -> Any:
        """The answer of `next` or of `describe`, worked out now from what the store holds, with the answers it
        kept passed by. As plain JSON, so it can be held against what a command printed."""
        from loopmath.contracts import pipeline

        seen = pipeline.look(self.app, experiment)
        made = self.app.policy.next if what == "next" else self.app.describer.describe
        return json.loads(json.dumps(made(seen.experiment, seen.engine, seen.state)))

    def cold(self) -> "Seam":
        """A new application that has a copy of the log and nothing else: no root folder, no store, and nothing
        that this one kept. What it answers comes from the log alone. A log of several folders is copied folder by
        folder."""
        from loopmath.app import App

        self._colds += 1
        scratch = self.scratch / "cold" / f"{self._colds:04d}"
        held, on_disk = self._files()
        if not on_disk:
            fresh = App(dict(self.app.use), None, (), self.app.prices, _own=self.app._own)
            fresh.log.files.update(held)
            fresh.log.docs.update(getattr(self.app.log, "docs", {}))
            for other in getattr(self.app.log, "others", ()):
                beside = type(other)()
                beside.files.update(other.files)
                beside.docs.update(other.docs)
                fresh.log.others.append(beside)
            return Seam(fresh, scratch, self.main)
        folders = []
        for i, held in enumerate(map(Path, self.app.folders())):
            folders.append(scratch / ("log" if not i else f"log-{i + 1}"))
            folders[-1].mkdir(parents=True)
            for path in held.glob("*.jsonl"):
                shutil.copy2(path, folders[-1] / path.name)
            if (held / "docs").is_dir():
                shutil.copytree(held / "docs", folders[-1] / "docs")
        return Seam(App(dict(self.app.use), None, tuple(folders), self.app.prices, _own=self.app._own), scratch,
                    self.main)

    def drop(self) -> None:
        """Remove the scratch folder of a cold copy, which nothing needs once it has answered."""
        shutil.rmtree(self.scratch, ignore_errors=True)

    def evidence(self, experiment: str) -> Any:
        """Everything the application knows about one experiment now, by the one path `next` and `describe` take:
        the experiment, the state, the design, the scores and the engine (`contracts.pipeline.look`)."""
        from loopmath.contracts import pipeline

        return pipeline.look(self.app, experiment)

    def belief_with(self, experiment: str, run: str, name: str) -> str | None:
        """What one run does to the belief about a candidate: "moves" it, leaves it the "same", or is "left out" of
        the rows the belief is handed. It is the application's own engine on the rows of now, with that run and
        without it. The scores are the same in both, so a scorer that fits all readings together cannot hide an
        engine that passes the run by. None when no run of the candidate has a quality, so nothing can be said."""
        from loopmath.contracts import goals, pipeline
        from loopmath.contracts.state import run_rows

        table = pipeline.refresh(self.app)
        seen = pipeline.look_at(self.app, self.app.store.experiment(experiment), table)
        key = goals.key_of(seen.engine, name)
        rows = run_rows(seen.state, seen.scores, seen.design, seen.experiment)
        if run not in {row.run for row in rows}:
            return "left out" if any(row.key == key for row in rows) else None
        stated = pipeline.stated(self.app, seen.experiment)
        other = self.app.engine(seen.experiment, seen.design, stated, table)
        other.add([row for row in rows if row.run != run])
        (mean, spread), (mean_other, spread_other) = (e.normal([key]) for e in (seen.engine, other))
        same = float(mean[0]) == float(mean_other[0]) and float(spread[0][0]) == float(spread_other[0][0])
        return "same" if same else "moves"

    def lines(self, kind: str) -> list[str]:
        """The lines of one kind in the log, each as canonical text, in the log's order. For the kit's own
        checks; the customer never reads the log."""
        return [json.dumps(dict(line), sort_keys=True, separators=(",", ":")) for line in self.app.log.read(kinds=[kind])]

    # Files of another writer in the log: a second machine, or a runner that writes its rows itself. A log in a
    # folder has them as files there. A fake log has them in memory, by name.

    def _files(self) -> tuple[Any, bool]:
        log = self.app.log
        if isinstance(getattr(log, "files", None), dict):
            return log.files, False
        folders = self.app.folders()
        if folders:
            Path(folders[0]).mkdir(parents=True, exist_ok=True)
            return Path(folders[0]), True
        raise Unwired("the log has no files that another writer could add to")

    def has_files(self) -> bool:
        try:
            self._files()
        except Unwired:
            return False
        return True

    def read_file(self, name: str) -> str:
        held, on_disk = self._files()
        if on_disk:
            return (held / name).read_text(encoding="utf-8") if (held / name).exists() else ""
        return held.get(name, b"").decode("utf-8")

    def write_file(self, name: str, text: str) -> None:
        held, on_disk = self._files()
        if on_disk:
            (held / name).write_text(text, encoding="utf-8")
        else:
            held[name] = text.encode("utf-8")

    def append_file(self, name: str, text: str) -> None:
        self.write_file(name, self.read_file(name) + text)

    def file_names(self) -> list[str]:
        held, on_disk = self._files()
        return sorted(p.name for p in held.glob("*.jsonl")) if on_disk else sorted(held)

    def own_file(self) -> str:
        """The name of the file that loopmath itself appends to on this machine."""
        return f"{self.app.log.writer}.jsonl"

    def files_text(self) -> dict[str, str]:
        """Every file of the log as it is written down, by name."""
        return {name: self.read_file(name) for name in self.file_names()}

    def written(self) -> Iterator[tuple[str, dict[str, Any]]]:
        """Every whole JSON line that is written down in the log's files, with the name of its file. This is
        what is there, before the log reads it: a line that is there twice comes twice. What a machine wrote whose
        log is read beside this one's comes too, under that machine's name."""
        files = list(self.files_text().items())
        for other in self.joined:
            files += [(f"{other.scratch.name}/{name}", text) for name, text in other.files_text().items()]
        for name, text in files:
            for line in text.splitlines():
                found = _parse(line)
                if isinstance(found, dict):
                    yield name, found


class Unwired(Exception):
    """A scenario needs something this application was not built with. The scenario is skipped, and named."""


# A command that comes with a lane of the thin path may be missing until that lane's module is the real one.
COMES_WITH = {"record check": "log", "record repair": "log", "self rebuild": "store", "score show": "scorer"}
NAMED_BY_FLAG = ("--take", "--check")  # `next --take` is a command of its own, and comes with a lane of its own


def command_name(argv: Sequence[str]) -> str:
    """The name of a command, as the kit lists one that is not built: `record check`, `next --take`."""
    words = [a for a in argv[:2] if not a.startswith("-") and "/" not in a]
    flags = [a for a in argv if a in NAMED_BY_FLAG]
    return " ".join(words[:1] + flags if flags else words)


def owed() -> set[str]:
    """The commands that may still be missing: those whose lane is not merged yet."""
    from loopmath import app

    from . import later

    return {command for command, interface in COMES_WITH.items() if interface not in app.REAL} | later.owed()


def build(use: dict[str, Any], scratch: Path) -> Any:
    """An application whose root folder is `home` under `scratch`. `use` says, for an interface, `"fake"`,
    `"real"` or a factory (plans/01-contracts.md section 3.12)."""
    from loopmath import app

    return app.build(use=use, home=Path(scratch) / "home")


# How the kit reads an answer. The names are those of plans/01-contracts.md section 3.8.

def core(answer: dict[str, Any] | None) -> dict[str, Any]:
    """An answer without what names the snapshot. Two logs that hold the same lines in other files agree on this."""
    return {k: v for k, v in (answer or {}).items() if k not in ("as_of", "id")}


def rests_on(answer: dict[str, Any] | None, candidate: str) -> dict[str, Any]:
    """What the answer says it rests on, for one listed candidate."""
    return dict(((answer or {}).get("rests_on") or {}).get("candidates", {}).get(candidate) or {})


def counted(answer: dict[str, Any] | None, kind: str) -> int:
    """How many runs the answer counts as `undeclared`, `extra`, `replaced`, `failed`, `no score` or `not used`."""
    return int(((answer or {}).get("rests_on") or {}).get(kind) or 0)


def not_asked(answer: dict[str, Any] | None) -> int:
    """The runs of listed candidates that nobody asked for: those that fill a key, and those on a key that
    was filled already. The second kind is also counted under `extra`."""
    listed = ((answer or {}).get("rests_on") or {}).get("candidates", {})
    return sum(int(v.get("not_asked_runs") or 0) for v in listed.values())


DECIDED = ("adopt", "keep", "best")
WON = ("adopt", "best")  # the verdicts that say the candidate they name is the one to use


def verdict_in_text(text: str) -> str | None:
    """The verdict word in the text a person reads: what stands on its `verdict` line."""
    found = re.search(r"(?m)^verdict\s+(\w+)", text)
    return found.group(1) if found else None


def shape_problems(answer: Any, of: str = "next") -> list[str]:
    """What is wrong with the shape of an answer of `next` or of `describe`, by the contract's own check
    (plans/01-contracts.md section 3.8)."""
    from loopmath.contracts import answers

    if not isinstance(answer, dict):
        return [f"`{of} --json` did not print one JSON object"]
    return (answers.next_problems if of == "next" else answers.describe_problems)(answer)


SHARED = ("price_usd", "rests_on", "spent", "budget", "fit")  # what `contracts.answers.next_answer` fills in


def shared_problems(seen: Any, answer: dict[str, Any]) -> list[str]:
    """What an answer of `next` says that the shared rules, on the same evidence, do not say. A policy asks
    `contracts.goals.verdict` for the verdict and builds its answer with `contracts.answers.next_answer`
    (plans/02-thin-path.md section 5.1); the kit asks both again and compares. `seen` is `Seam.evidence`.

    The line can depend on the looks a policy plans. A stop states the looks its line was read with (`stop.looks`), and
    the kit reads the verdict again with them, so that it reads the line the policy read."""
    from loopmath.contracts import answers, goals

    out = []
    again = answers.next_answer(seen.experiment, seen.engine, seen.state, action=answer["action"],
                                runs=answer["runs"], wait=answer["wait"], stop=answer["stop"],
                                numbers=answer["numbers"])
    for member in SHARED:
        if again[member] != answer[member]:
            out.append(f"`{member}` is {json.dumps(answer[member], sort_keys=True)[:160]}; the shared rules give "
                       f"{json.dumps(again[member], sort_keys=True)[:160]}")
    stop = answer["stop"]
    if answer["action"] != "stop" or stop is None or decision_shown(answer):
        return out
    found = goals.verdict(seen.engine, seen.experiment, seen.state, looks=answers.looks_of(stop))
    said = f"`next` says {stop['verdict']} {stop['candidate']}"
    if found is None:  # the experiment could go on; a policy may end it, and then nothing is decided
        if stop["verdict"] != "undecided":
            out.append(f"{said}; on the same evidence the shared verdict gives none yet")
        return out
    if (found.verdict, found.candidate) != (stop["verdict"], stop["candidate"]):
        out.append(f"{said}; on the same evidence the shared verdict is {found.verdict} {found.candidate}")
        return out
    theirs = {"sure": found.sure, "line": found.line, "claim": found.claim, "checked": list(found.checked),
              "not_checked": list(found.not_checked)}
    if found.verdict in DECIDED:  # the grounds of `undecided` start with the policy's own reason for ending
        theirs["grounds"] = found.grounds
    if seen.experiment.base is None and found.verdict == "best" and stop["claim"] != found.claim:
        out += [f"{said} with `claim` {stop['claim']!r}: {why}" for why in _named(seen, found, stop["claim"])]
        del theirs["claim"]
    out += [f"{said} with `{member}` {stop[member]!r}; the shared verdict has {value!r}"
            for member, value in theirs.items() if stop[member] != value]
    return out


def _named(seen: Any, found: Any, claim: str) -> list[str]:
    """With no base, a policy lets `claim` name the candidates that ran on the held back tasks: alone the best one
    cannot show that it is the best there (plans/03-widen.md section 3.1 point 6). What is wrong with such a claim.
    It is the shared claim and then the one called best with at least one more, each with a score on such a task."""
    experiment, state = seen.experiment, seen.state
    there = {key[0] for key, run in state.filler.items() if key[1] in experiment.held_back and run in state.scored}
    head, _, names = claim.partition(", where ")
    named = names.removesuffix(" ran").split(" and ") if names.endswith(" ran") else []
    if head != found.claim:
        return [f"the shared verdict has {found.claim!r}"]
    if len(named) < 2 or found.candidate not in named:
        return [f"it does not name {found.candidate} and one more that ran on the held back tasks"]
    return [f"{name} has no score on a held back task" for name in named if name not in there]


def spent_on_runs(answer: dict[str, Any] | None) -> tuple[float | None, int]:
    """(the dollars spent on runs, or None when no run has dollars; the runs with unknown dollars)."""
    spent = (answer or {}).get("spent") or {}
    return spent.get("runs_usd"), int(spent.get("unknown") or 0)


def decision_shown(answer: dict[str, Any] | None) -> str | None:
    """The id of the decision line that an answer of `next` shows, once one is in force; else None."""
    return ((answer or {}).get("numbers") or {}).get("decision") or None


def candidate(described: dict[str, Any] | None, name: str) -> dict[str, Any]:
    """One candidate in the answer of `describe`: `quality` and `cost` as numbers, or None where unknown."""
    found = next((c for c in (described or {}).get("candidates") or [] if c.get("name") == name), {})

    def mean(held: Any) -> float | None:
        return held.get("mean") if isinstance(held, dict) else None

    return {**found, "quality": mean(found.get("quality")), "cost": mean(found.get("cost_usd"))}


def line_reports(step: Step) -> list[dict[str, Any]]:
    """The report of `record add` or `score add`, one entry for each line: its `id`, and its `status`, which is
    `written`, `unchanged` or `refused`."""
    return list((step.data or {}).get("lines") or [])


def _parse(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return None
