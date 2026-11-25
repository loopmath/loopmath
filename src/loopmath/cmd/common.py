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


def open_app(args: argparse.Namespace, app: Any = None) -> Any:
    """The application of a command: the one given, or the default one, at the folders the options name."""
    from ..app import BadConfig, build

    root, logs = getattr(args, "home", None), getattr(args, "log", None) or ()
    made = app.at(root, logs) if app is not None else build(home=home(root), logs=logs)
    try:
        made.folders()
    except BadConfig as exc:
        raise Stop(str(exc)) from None
    return made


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
    """The JSON value a file holds. A number that JSON cannot hold and a member given twice are refused."""
    from ..ocp import finite

    try:
        return finite.loads(read_bytes(path).decode("utf-8"))
    except ValueError as exc:
        raise Stop(f"{path} is not JSON: {exc}") from None


def read_lines(path: str) -> list[Any]:
    """The JSON lines of a file. A line that is not JSON is given as its text, so that it is refused by itself."""
    from ..ocp import finite

    out: list[Any] = []
    for text in read_bytes(path).decode("utf-8", errors="replace").split("\n"):
        if not text.strip():
            continue
        try:
            out.append(finite.loads(text))
        except ValueError:
            out.append(text)
    return out


def emit(args: argparse.Namespace, payload: Mapping[str, Any], text: str) -> int:
    """Print a payload as JSON, or its text. The payload names its `schema`."""
    if args.json:
        emit_json(payload["schema"], dict(payload))
    else:
        sys.stdout.write(text if text.endswith("\n") else text + "\n")
    return EXIT_OK


def append(args: argparse.Namespace, app: Any, lines: list[Any]) -> int:
    """Append lines, and print what was done with each. Exit 1 when a line was refused; the others are written."""
    report = app.log.append(lines)
    text = [f"written {report.count('written')}, unchanged {report.count('unchanged')}, "
            f"refused {report.count('refused')}"]
    for item in report.items:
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
