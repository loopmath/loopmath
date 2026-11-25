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

from loopmath import cmd
from loopmath.contracts.answers import seal
from loopmath.contracts.fakes import FakeLog
from loopmath.kit.thin.seam import build

BUGS = ("text_verdict", "id_names_arm", "zero_cost", "clock", "forgetful", "second_line", "decision_edit",
        "wrong_count", "always_written", "writes_outside", "phones_home", "bad_exit", "one_member_more",
        "changed_after_it_was_made", "describe_one_member_less", "borrowed_sure", "never_against",
        "describe_never_against", "good_retry_replaces")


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
    """An application on fakes and its command line, with one bug."""

    def __init__(self, bug: str) -> None:
        assert bug in BUGS, bug
        self.bug, self.calls, self.forgot = bug, 0, False

    def app(self, scratch: Path) -> Any:
        log = {"second_line": _TwiceLog, "decision_edit": _EditLog}.get(self.bug)
        made = build({"log": log} if log else {}, scratch)
        if self.bug == "forgetful":
            made.forget_store = self._forget
        return made

    def _forget(self) -> None:
        self.forgot = True

    def main(self, argv: list[str], app: Any) -> int:
        self.calls += 1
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
        elif group == "record add" and self.bug == "always_written":
            for line in said["lines"]:
                line["status"] = "written"
        if group in ("next", "describe"):
            said = seal(said)  # the bug is in what the answer says; it is a whole answer with an id of its own
        return json.dumps(said, indent=1) + "\n"
