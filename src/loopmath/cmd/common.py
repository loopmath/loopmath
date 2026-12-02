"""What several commands need."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any, Mapping

from ..output import EXIT_NOT_FOUND, EXIT_OK, EXIT_USER, emit_json, home


class Stop(Exception):
    """Ends a command with a message and an exit code."""

    def __init__(self, message: str, code: int = EXIT_USER, hint: str | None = None) -> None:
        super().__init__(message)
        self.code, self.hint = code, hint


def open_app(args: argparse.Namespace, app: Any = None, checked: bool = True) -> Any:
    """The application of a command: the one given, or the default one, at the folders the options name. A config
    file in the root folder that cannot be used stops the command here, unless `checked` is false: a command that
    says what is wrong with that file, or mends it, goes on."""
    from ..app import BadConfig, build, writer_in_config

    root, logs = getattr(args, "home", None), getattr(args, "log", None) or ()
    made = app.at(root, logs) if app is not None else build(home=home(root), logs=logs)
    if not checked:
        return made
    if made.home is not None:
        _a_folder(Path(made.home))
    try:
        made.folders()
        if made.home is not None:
            writer_in_config(made.home)
    except BadConfig as exc:
        raise Stop(str(exc)) from None
    return made


def _a_folder(root: Path) -> None:
    """Stop with one plain line when the root folder, or a folder on its path, is a file."""
    there = root
    while not there.exists() and there != there.parent:
        there = there.parent
    if there.exists() and not there.is_dir():
        said = "is a file" if there == root else f"cannot be made: {there} on its path is a file"
        raise Stop(f"the root folder {root} {said}; point --home or LOOPMATH_HOME at a folder")


def now() -> str:
    """The time now, with its offset."""
    return dt.datetime.now().astimezone().isoformat()


def read_bytes(path: str) -> bytes:
    """What a file holds, or standard input for `-`."""
    try:
        return sys.stdin.buffer.read() if path == "-" else Path(path).expanduser().read_bytes()
    except FileNotFoundError:
        raise Stop(f"there is no file {path}", EXIT_NOT_FOUND) from None
    except OSError as exc:
        raise Stop(f"{path}: {exc.strerror or exc}") from None


def read_json(path: str) -> Any:
    """The JSON value a file holds. A number that JSON cannot hold, a value nested too deep and a member given twice
    are refused: of two values under one name, nobody can say which was meant."""
    from ..contracts.values import loads

    def once(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        held: dict[str, Any] = {}
        for name, value in pairs:
            if name in held:
                raise ValueError(f"the member {name!r} is given twice")
            held[name] = value
        return held

    try:
        text = read_bytes(path).decode("utf-8")
        value = loads(text)
        json.loads(text, object_pairs_hook=once)  # the same text again, for the members alone
    except (ValueError, RecursionError) as exc:
        raise Stop(f"{path} is not JSON: {exc}") from None
    return value


def read_lines(path: str) -> list[Any]:
    """The JSON lines of a file, cut as the log cuts its own files. A line that is not JSON is given as its text, so
    that it is refused by itself. No byte is changed on the way: a line with bytes that are not UTF-8 is not JSON."""
    from ..contracts.lines import split
    from ..contracts.values import loads

    out: list[Any] = []
    for _, text in split(read_bytes(path) + b"\n")[0]:  # the last line of a file given whole is a line like the others
        try:
            text.encode("utf-8")
            out.append(loads(text))
        except ValueError:  # not JSON, or bytes that are no text: shown with what is in their place
            out.append(text.encode("utf-8", errors="replace").decode("utf-8"))
    return out


def emit(args: argparse.Namespace, payload: Mapping[str, Any], text: str) -> int:
    """Print a payload as JSON, or its text. The payload names its `schema`."""
    if args.json:
        emit_json(payload["schema"], dict(payload))
    else:
        sys.stdout.write(text if text.endswith("\n") else text + "\n")
    return EXIT_OK


def printable(line: Any) -> Any:
    """A line, or its JSON text when its kind or its id has half a character in it and so cannot be printed. As text it
    is refused by itself, like every line that is no object, and its refusal can be said."""
    from ..contracts.lines import kind_of, line_id

    try:
        str(kind_of(line) and line_id(line)).encode("utf-8")
    except UnicodeEncodeError:
        return json.dumps(line)
    return line


def score_input(line: Any) -> Any:
    """Give an incoming score its stored judge kind before hashing or appending it."""
    from ..contracts.lines import kind_of

    if kind_of(line) == "score" and line.get("by") == "command":
        return {**line, "by": "program"}
    return line


def append(args: argparse.Namespace, app: Any, lines: list[Any]) -> int:
    """Append lines, and print what was done with each. Exit 1 when a line was refused; the others are written."""
    from ..judge_kinds import ALIAS_NOTE

    normalized = [score_input(line) for line in lines]
    try:
        report = app.log.append([printable(line) for line in normalized])
    except OSError as exc:
        where = f"{exc.filename}: " if exc.filename else ""
        raise Stop(f"the log cannot be written: {where}{exc.strerror or exc}", EXIT_USER,
                   "mend the folder and run the command again; a line that is there already is left as it is") from None
    text = [f"written {report.count('written')}, unchanged {report.count('unchanged')}, "
            f"refused {report.count('refused')}"]
    for item, given, stored in zip(report.items, lines, normalized):
        if given is not stored:
            item.notes.append(ALIAS_NOTE)
        name = f"{item.kind or 'line'} {item.id or ''}".strip()
        if item.status == "refused":
            text.append(f"refused  {name}: {item.reason}")
        text += [f"note     {name}: {note}" for note in item.notes]
    emit(args, {"schema": "loopmath.append/1", **report.to_dict()}, "\n".join(text))
    return EXIT_OK if report.ok else EXIT_USER


def experiment_of(args: argparse.Namespace, app: Any) -> str:
    """The experiment a command is about: the one named, or the only one there is."""
    from ..contracts import pipeline
    from ..contracts.values import near

    pipeline.refresh(app)
    known = [e.id for e in app.store.experiments()]
    wanted = getattr(args, "experiment", None)
    if wanted is None and len(known) == 1:
        return known[0]
    if wanted is None:
        raise Stop("name the experiment with --experiment", EXIT_USER,
                   f"the log has {', '.join(known)}" if known else "define one first: experiment define --file FILE")
    if wanted not in known:
        raise Stop(f"there is no experiment {wanted!r}{near(wanted, known)}", EXIT_NOT_FOUND)
    return wanted


def as_text(value: Any) -> str:
    """A value as indented JSON, for people."""
    return json.dumps(value, indent=1, ensure_ascii=False)
