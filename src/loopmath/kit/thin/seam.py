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
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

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
    _written: int = 0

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
            self.unbuilt.add(" ".join(a for a in argv[:2] if not a.startswith("-") and "/" not in a))
        elif keep:
            self.steps.append(step)
        return step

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

    def forget_store(self) -> None:
        """Throw the store away, so that the next command builds it again from the log. The door for it is the
        command `self rebuild`. A store in memory has no such command; the kit drops what the process keeps
        for it."""
        forget = getattr(self.app, "forget_store", None)
        if forget is not None:
            forget()
            return
        rebuild = self.cmd("self", "rebuild", keep=False)
        if not rebuild.unbuilt:
            if rebuild.code != 0:
                raise AssertionError(f"`self rebuild` exited {rebuild.code}: {rebuild.said}")
            return
        kept = getattr(type(self.app.store), "_kept", None)
        made = getattr(self.app, "_made", None)
        if not isinstance(kept, dict) or not isinstance(made, dict):
            raise Unwired("the application has no store the kit can throw away")
        kept.pop(str(getattr(self.app, "home", None)), None)
        made.pop("store", None)

    def lines(self, kind: str) -> list[str]:
        """The lines of one kind in the log, each as canonical text, in the log's order. For the kit's own
        checks; the customer never reads the log."""
        return [json.dumps(dict(line), sort_keys=True, separators=(",", ":")) for line in self.app.log.read(kinds=[kind])]

    # Files of another writer in the log: a second machine, or a runner that writes its rows itself. A log in a
    # folder has them as files there. A fake log has them in memory, by name.

    def _files(self) -> tuple[Any, bool]:
        log = self.app.log
        if getattr(log, "folder", None) is not None:
            return Path(log.folder), True
        if isinstance(getattr(log, "files", None), dict):
            return log.files, False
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


class Unwired(Exception):
    """A scenario needs something this application was not built with. The scenario is skipped, and named."""


# A command that comes with a lane of the thin path may be missing until that lane's module is the real one.
COMES_WITH = {"record check": "log", "record repair": "log", "self rebuild": "store", "score show": "scorer"}


def owed() -> set[str]:
    """The commands that may still be missing: those whose lane is not merged yet."""
    from loopmath import app

    return {command for command, interface in COMES_WITH.items() if interface not in app.REAL}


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
