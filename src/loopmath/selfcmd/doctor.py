"""What `self doctor` says: today's checks of this machine, with the log and the store in place of the fit."""

from __future__ import annotations

import errno
import os
import stat
from pathlib import Path
from typing import Any, Callable

from ..contracts import prices as price_tables
from ..contracts.fold import fold
from ..contracts.lines import KINDS
from ..skill import doctor

INSTALL = "loopmath self skill install"


def report(home: Path, log: Any, store: Any, prices: Any, progress: Callable[[str], None] | None = None,
           ) -> dict[str, Any]:
    """Every check, in order. `home` is the root folder, `log` and `store` are what it holds."""
    return doctor.run_checks(home, progress=progress, install=INSTALL,
                             held=lambda: [check_log(log), check_cache(log, store, prices)])


def check_log(log: Any) -> dict[str, Any]:
    """Whether the log can be read, and what reading it found."""
    folders = [str(f) for f in getattr(log, "folders", ())]
    try:
        snapshot = log.snapshot()
    except OSError as exc:
        return _check("log", "fail", f"it cannot be read: {_said(exc)}", folders=folders)
    lines = {kind: len(snapshot.of([kind])) for kind in KINDS}
    told = ", ".join(f"{n} {kind}" for kind, n in lines.items() if n) or "no lines yet"
    problems = [dict(p) for p in snapshot.problems]
    detail = dict(folders=folders, writer=log.writer, lines=lines, problems=problems)
    if problems:
        return _check("log", "warn", f"{told}; {len(problems)} problems, see `loopmath record check`", **detail)
    return _check("log", "ok", told, **detail)


def check_cache(log: Any, store: Any, prices: Any) -> dict[str, Any]:
    """Whether the store's folder can be used, and whether the log can be folded into one. A store whose folder cannot
    be used is in memory alone, which no command says. Nothing is written."""
    folder = getattr(store, "folder", None)
    try:
        there = folder is not None and _usable(folder)
        made = fold(log.snapshot(), log.attached, price_tables.load(prices))
    except (OSError, ValueError, RuntimeError) as exc:
        return _check("cache", "fail", f"it cannot be used: {_said(exc)}")
    found = [dict(w) for w in made.report]
    told = (f"{len(made.documents)} runs and {len(made.experiments)} experiments from the log"
            + ("" if there else "; it is not made yet"))
    if found:
        return _check("cache", "warn", f"{told}; {len(found)} lines are not used or wait, see `loopmath record check`",
                      report=found)
    return _check("cache", "ok", told, report=found)


def _usable(folder: Path) -> bool:
    """Whether the store's folder is there. OSError when it, or something in it, is not what the store can use."""
    if not os.path.lexists(folder):
        return False
    for path, is_folder in ((folder, True), (folder / "answers", True), (folder / "lock", False),
                            (folder / "current", False)):
        if not os.path.lexists(path):
            continue
        mode = os.lstat(path).st_mode
        if not (stat.S_ISDIR(mode) if is_folder else stat.S_ISREG(mode)):
            there, goes = ("file", "folder") if is_folder else ("folder", "file")
            raise FileExistsError(errno.EEXIST, f"a link or a {there} is where a {goes} of the store goes", str(path))
        if not os.access(path, os.R_OK | os.W_OK | (os.X_OK if is_folder else 0)):
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
    return True


def _check(name: str, status: str, summary: str, **detail: Any) -> dict[str, Any]:
    return {"name": name, "status": status, "summary": summary, "detail": detail}


def _said(exc: BaseException) -> str:
    where = f"{exc.filename}: " if isinstance(exc, OSError) and exc.filename else ""
    return f"{where}{getattr(exc, 'strerror', None) or exc}"


MARKS = {"ok": "ok  ", "warn": "warn", "fail": "FAIL"}


def text(found: dict[str, Any], version: str) -> str:
    """The checks, for people."""
    out = [f"loopmath {version} doctor, root folder {found['home']}"]
    out += [f"{MARKS[c['status']]}  {c['name']:<7} {c['summary']}" for c in found["checks"]]
    if found["cache"]["bytes"]:
        out.append(f"kept the cache of the agents' logs ({found['cache']['bytes']:,} bytes in "
                   f"{found['cache']['path']}) so the next read is fast")
    return "\n".join(out)
