"""What a line gives on a written path, and the counters of a set of paths.

`outcome` walks the looks of one path (`record.py`) as `contracts.goals.verdict` would with a given line: the first
look where a supported candidate is sure enough, with a supported base, adopts the best of those by `goals.order`;
else the first look where the chance that none meets the goal is high enough, with every candidate supported, keeps
the base; else the last look ends undecided. This is the rule of `goals.verdict` read back from what it saw, so it
gives what the application would have given with that line. `tests/errors` holds the two side by side.

`count` adds up what the outcomes of many paths say against their truths.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

from .record import Path

# A line rule: the line at one look, from the look's `nth` and `planned`, the number of candidates and the goal.
Rule = Callable[[dict[str, Any], int, str], float]

BINS = ((0.5, 0.8), (0.8, 0.9), (0.9, 0.95), (0.95, 0.99), (0.99, 1.0001))


def flat(line: float) -> Rule:
    """The same line at every look."""
    return lambda look, n, goal: line


@dataclass(frozen=True)
class Outcome:
    """What one path gives under a line: the verdict, the candidate it names, the `sure` it states, and the runs and
    dollars when it came. `look` is the index of the look that gave it."""

    verdict: str
    candidate: str | None
    sure: float | None
    runs: int
    usd: float
    look: int


def outcome(path: Path, rule: Rule) -> Outcome:
    """The verdict a line gives on a path."""
    n, goal, base = path.cell.n, path.cell.goal, path.facts.base
    for i, look in enumerate(path.looks):
        line = rule(look, n, goal)
        if look["base_ok"]:
            found = [(math.inf if r is None else r, name, s) for name, (s, ok, r) in look["c"].items()
                     if ok and s is not None and s >= line]
            if found:
                _, name, s = min(found)
                return Outcome("adopt", name, s, look["made"], look["usd"], i)
        none = look["none"]
        if none is not None and none >= line and look["all_ok"]:
            return Outcome("keep", base, none, look["made"], look["usd"], i)
        if look["end"]:
            break
    last = path.looks[-1] if path.looks else {"made": path.runs, "usd": path.usd}
    lead = _leader(last)
    return Outcome("undecided", lead[0], lead[1], last["made"], last["usd"], len(path.looks) - 1)


def _leader(look: dict[str, Any]) -> tuple[str | None, float | None]:
    held = [(-(s if s is not None else -1.0), name, s) for name, (s, _, _) in look.get("c", {}).items()]
    if not held:
        return None, None
    _, name, s = min(held)
    return name, s


@dataclass
class Counts:
    """The counters of a set of paths under one line rule.

    `decided`: the paths where the goal can be decided. `false_adopt`: adopted a candidate that does not meet the goal.
    `wrong_keep`: kept the base while some candidate meets it. `missed`: adopted none of those that meet it (kept, or
    undecided). `found`: adopted one that meets it. `best`: adopted the best of them. `regret`: what the truth's best
    choice is worth less what was chosen (the base when nothing is adopted), in the goal's units. `no_verdict_ok`:
    where the goal reads cost and a candidate never states its dollars, the paths that neither adopted that candidate
    nor kept the base, against `undecidable`, the number of such paths. `stated`: each verdict's stated `sure` with
    whether it was right."""

    paths: int = 0
    decided: int = 0
    false_adopt: int = 0
    wrong_keep: int = 0
    missed: int = 0
    found: int = 0
    best: int = 0
    with_good: int = 0  # the decided paths where some candidate meets the goal
    adopts: int = 0
    keeps: int = 0
    undecided: int = 0
    regret: list[float] = field(default_factory=list)
    runs: list[int] = field(default_factory=list)
    usd: list[float] = field(default_factory=list)
    undecidable: int = 0
    no_verdict_ok: int = 0
    stated: list[tuple[str, float, bool]] = field(default_factory=list)

    def add(self, path: Path, got: Outcome) -> None:
        """Count one path."""
        facts, cell = path.facts, path.cell
        self.paths += 1
        self.runs.append(got.runs)
        self.usd.append(got.usd)
        self.adopts += got.verdict == "adopt"
        self.keeps += got.verdict == "keep"
        self.undecided += got.verdict == "undecided"
        unknown = [n for n, c in facts.usd.items() if c is None]
        if cell.goal != "best_under_cost" and unknown:
            self.undecidable += 1
            given = got.verdict == "keep" or (got.verdict == "adopt" and got.candidate in unknown)
            self.no_verdict_ok += not given
            if given:
                return  # a verdict that could not be given: counted above, not as right or wrong
        self.decided += 1
        good = set(facts.meets)
        self.with_good += bool(good)
        if got.verdict == "adopt":
            right = got.candidate in good
            self.false_adopt += not right
            self.found += right
            self.best += got.candidate == facts.best
            self.stated.append(("adopt", got.sure, right))
        else:
            self.missed += bool(good)
            if got.verdict == "keep":
                self.wrong_keep += bool(good)
                self.stated.append(("keep", got.sure, not good))
        values = [v for n, v in facts.value.items() if n not in unknown]
        top = max(values) if values else 0.0
        chosen = got.candidate if got.verdict == "adopt" else facts.base
        worth = facts.value.get(chosen, -math.inf)
        if math.isfinite(top) and math.isfinite(worth):
            self.regret.append(top - worth)

    def rate(self, name: str) -> float | None:
        """A counter as a share: false adopts and keeps of all decided paths, the others of the paths with a good one."""
        whole = self.decided if name in ("false_adopt", "adopts", "keeps", "undecided") else self.with_good
        return getattr(self, name) / whole if whole else None

    def calibration(self, kind: str = "adopt", bins: Sequence[tuple[float, float]] = BINS) -> list[dict[str, Any]]:
        """Stated against realised: for each band of stated `sure`, how many verdicts of a kind (`adopt` or `keep`)
        stated it and how many were right."""
        out = []
        for lo, hi in bins:
            held = [(s, ok) for k, s, ok in self.stated if k == kind and s is not None and lo <= s < hi]
            if held:
                out.append({"from": lo, "to": min(hi, 1.0), "verdicts": len(held), "right": sum(ok for _, ok in held),
                            "stated_mean": round(sum(s for s, _ in held) / len(held), 4)})
        return out

    def to_dict(self) -> dict[str, Any]:
        """The counters as data."""
        def mean(values: Sequence[float]) -> float | None:
            return round(sum(values) / len(values), 6) if values else None

        return {"paths": self.paths, "decided": self.decided, "with_good": self.with_good,
                "false_adopt": self.false_adopt, "false_adopt_rate": _round(self.rate("false_adopt")),
                "wrong_keep": self.wrong_keep, "missed": self.missed, "found": self.found,
                "found_rate": _round(self.rate("found")), "best": self.best,
                "adopts": self.adopts, "keeps": self.keeps, "undecided": self.undecided,
                "regret_mean": mean(self.regret), "runs_mean": mean(self.runs), "usd_mean": mean(self.usd),
                "undecidable": self.undecidable, "no_verdict_ok": self.no_verdict_ok,
                "calibration": self.calibration(), "calibration_keep": self.calibration("keep")}


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 4)


def count(paths: Iterable[Path], rule: Rule) -> Counts:
    """The counters of some paths under a line rule."""
    out = Counts()
    for path in paths:
        out.add(path, outcome(path, rule))
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """A 95% range for a share of k in n."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (mid - half) / (1 + z * z / n)), min(1.0, (mid + half) / (1 + z * z / n))
