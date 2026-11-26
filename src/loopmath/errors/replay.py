"""What a line gives on a written path, and the counters of a set of paths.

`outcome` gives what the application would have given on a path with a given line. The verdict rule is not written
here: at each look, `contracts.goals.verdict` itself is asked, with the numbers it read at that look (`record.py`)
handed back to it in place of the engine's: each candidate's `sure`, whether it has its least number of runs, where
`goals.order` puts it, and the chance that none meets the goal. The line only enters the rule as a bound on those
numbers, so the verdict at a look changes only where the line passes one of them; it is asked once at each, and once
above them all (`steps`). The first look where the line gives a verdict is the one the application stops at.
`tests/errors` holds the two side by side.

`count` adds up what the outcomes of many paths say against their truths.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Iterator, Sequence

from ..contracts import goals
from .record import Path

# A line rule: the line at one look, from the look's `nth` and `planned`, the number of candidates and the goal.
Rule = Callable[[dict[str, Any], int, str], float]

BINS = ((0.5, 0.8), (0.8, 0.9), (0.9, 0.95), (0.95, 0.99), (0.99, 1.0001))
ABOVE = 2.0  # a line above every `sure`
ENDED = "the experiment ended"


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
    n, goal = path.cell.n, path.cell.goal
    for i, (look, held) in enumerate(zip(path.looks, steps(path))):
        line = rule(look, n, goal)
        made = next(v for upper, v in held if line <= upper)
        if made is not None:
            return Outcome(*made, look["made"], look["usd"], i)
    return Outcome("undecided", None, None, path.runs, path.usd, -1)  # a path with no look


def steps(path: Path) -> list[list[tuple[float, tuple[str, str | None, float | None] | None]]]:
    """For each look of a path, what `goals.verdict` gives at every line: pairs of an upper bound and the verdict,
    candidate and `sure` for the lines above the bound before it and up to this one (None: the experiment goes on).
    The last look ends the experiment. Kept on the path once worked out."""
    if path.steps is None:
        last = len(path.looks) - 1
        path.steps = [_steps_of(look, path.facts.base, look["end"] or i == last) for i, look in enumerate(path.looks)]
    return path.steps


def _steps_of(look: dict[str, Any], base: str, ended: bool) -> list[tuple[float, Any]]:
    numbers = {s for s, _, _ in look["c"].values() if s is not None}
    if look["none"] is not None:
        numbers.add(look["none"])
    out = []
    with _reading(look, base) as line:
        experiment = SimpleNamespace(base=base, names=(base, *look["c"]), goal=None, held_back=(),
                                     held_back_use=None, tasks=())
        for upper in [*sorted(numbers), math.inf]:
            line[0] = ABOVE if upper == math.inf else upper
            made = goals.verdict(None, experiment, None, ended=ENDED if ended else None)
            out.append((upper, None if made is None else (made.verdict, made.candidate, made.sure)))
    return out


@contextlib.contextmanager
def _reading(look: dict[str, Any], base: str) -> Iterator[list[float]]:
    """While it lasts, `goals.verdict` reads the numbers of one written look, and the line held in the list it yields.
    The text of the grounds and of what was checked is left empty: neither is counted here."""
    each = look["c"]
    line = [ABOVE]
    swap: dict[str, Any] = {
        "line_for": lambda experiment, looks=None: line[0],
        "sure": lambda engine, experiment, name, tasks=None: None if name == base else each[name][0],
        "supported": lambda engine, experiment, name: bool(look["base_ok"] if name == base else each[name][1]),
        "sure_none": lambda engine, experiment: look["none"],
        "fits": lambda engine, experiment, state, names: True,  # a look that ends the experiment passes `ended`
        "order": lambda goal: lambda engine, name: (math.inf if each[name][2] is None else each[name][2], name),
        "_grounds": lambda *args: "",
        "_checked": lambda *args: ((), ()),
    }
    real = {name: getattr(goals, name) for name in swap}
    try:
        for name, value in swap.items():
            setattr(goals, name, value)
        yield line
    finally:
        for name, value in real.items():
            setattr(goals, name, value)


@dataclass
class Counts:
    """The counters of a set of paths under one line rule.

    `decided`: the paths where the goal can be decided. `false_adopt`: adopted a candidate that does not meet the goal.
    `wrong_keep`: kept the base while some candidate meets it. `missed`: some candidate meets it and none of those
    was adopted (kept, undecided, or another one adopted). `found`: adopted one that meets it. `best`: adopted the
    best of them. `regret`: what the best choice the goal allows (the base, or a candidate that meets the goal) is
    worth less what was chosen (the base when nothing is adopted), in the goal's units; a candidate that does not meet
    the goal is worth no more than the base, whatever it saves. `no_verdict_ok`: where the goal reads cost and a
    candidate never states its dollars, the paths that neither adopted that candidate nor kept the base, against
    `undecidable`, the number of such paths. Those paths are counted for that and nothing else: not in `decided`, the
    verdicts (`adopts`, `keeps`, `undecided`), the errors or the regret. Their dollars are the known dollars only,
    counted in `usd_partial`. `stated`: each verdict's stated `sure` with whether it was right."""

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
    usd_partial: int = 0  # paths whose dollars leave out runs with unknown dollars
    stated: list[tuple[str, float, bool]] = field(default_factory=list)

    def add(self, path: Path, got: Outcome) -> None:
        """Count one path."""
        facts, cell = path.facts, path.cell
        self.paths += 1
        self.runs.append(got.runs)
        self.usd.append(got.usd)
        if not facts.decidable:  # the goal reads cost and some candidate never states its dollars
            unknown = [n for n, c in facts.usd.items() if c is None]
            self.undecidable += 1
            self.usd_partial += 1
            given = got.verdict == "keep" or (got.verdict == "adopt" and got.candidate in unknown)
            self.no_verdict_ok += not given
            return  # checked for giving no verdict, and not counted as right or wrong
        self.decided += 1
        self.adopts += got.verdict == "adopt"
        self.keeps += got.verdict == "keep"
        self.undecided += got.verdict == "undecided"
        good = set(facts.meets)
        self.with_good += bool(good)
        right = got.verdict == "adopt" and got.candidate in good
        if got.verdict == "adopt":
            self.false_adopt += not right
            self.found += right
            self.best += got.candidate == facts.best
            self.stated.append(("adopt", got.sure, right))
        elif got.verdict == "keep":
            self.wrong_keep += bool(good)
            self.stated.append(("keep", got.sure, not good))
        self.missed += bool(good) and not right
        allowed = [facts.base, *sorted(good)]
        values = [facts.value[n] for n in allowed if math.isfinite(facts.value.get(n, -math.inf))]
        chosen = got.candidate if got.verdict == "adopt" else facts.base
        worth = facts.value.get(chosen, -math.inf)
        if chosen not in allowed:
            worth = min(worth, facts.value.get(facts.base, -math.inf))
        if values and math.isfinite(worth):
            self.regret.append(max(values) - worth)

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
                "undecidable": self.undecidable, "no_verdict_ok": self.no_verdict_ok, "usd_partial": self.usd_partial,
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
