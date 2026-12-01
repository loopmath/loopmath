"""The parts of the policy that can be exchanged. A strategy proposes the blocks of the search and values them; the
policy asks it, and does the rest: the decisions, the waits, the looks at the verdict and the last runs."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Iterable, Mapping, Protocol

from ..contracts import goals
from ..contracts import state as st
from ..contracts.canon import digest
from ..contracts.experiment import Experiment
from ..contracts.lines import overruled
from .purse import Purse
from .thin import NUMBER

PLAN = {"by": "plan", "p": None, "predicted": None}  # how a run was chosen that no draw chose


@dataclass(frozen=True)
class Block:
    """Runs that are handed out together: one of every arm in every pair. A pair is a task and a repeat of it."""

    arms: tuple[str, ...]
    pairs: tuple[str, ...]

    @property
    def keys(self) -> list[st.Key]:
        """The keys, pair by pair."""
        return [(arm, task_of(pair), pair) for pair in self.pairs for arm in self.arms]

    @property
    def names(self) -> list[str]:
        """The candidate of each run."""
        return list(self.arms) * len(self.pairs)


@dataclass
class Offer:
    """What a strategy hands out next. With no runs, `first` is the block that did not fit."""

    runs: list[dict[str, Any]] = field(default_factory=list)
    first: list[str] = field(default_factory=list)  # the candidates of the next block, for `goals.verdict`
    ended: str | None = None  # why the search is over, when the budget is not the reason
    value: dict[str, Any] | None = None
    owed: bool = False  # a candidate that joined must have these runs before a look at the verdict


class Strategy(Protocol):
    """How the search chooses. Every part reads the state alone, so a question asked twice has one answer."""

    def begun(self, seen: "Seen") -> list[dict[str, Any]]:
        """The missing runs of the blocks that were begun, as far as they fit. They are handed out with no look."""

    def look(self, seen: "Seen") -> goals.Looks | None:
        """The look at the verdict that comes before anything new is handed out, or None when none is due."""

    def end(self, seen: "Seen") -> goals.Looks:
        """The look at the end of the search."""

    def offer(self, seen: "Seen") -> Offer:
        """What to hand out next."""


class Seen:
    """What a strategy sees: the experiment, the engine's belief, the state and what is left of the budget."""

    def __init__(self, experiment: Experiment, engine: Any, state: st.LoopState) -> None:
        self.experiment, self.engine, self.state = experiment, engine, state
        self.purse = Purse(experiment, engine, state)
        self.names, self.base = list(experiment.names), experiment.base
        self.waiting, self.taken = state.waiting(), state.outstanding()

    def key_of(self, name: str) -> str:
        """The engine's key of a candidate."""
        return goals.key_of(self.engine, name)

    def pairs(self, keys: Iterable[st.Key]) -> list[tuple[str, str]]:
        """Some keys as the engine takes them."""
        return [(self.key_of(arm), task) for arm, task, _ in keys]

    @cached_property
    def row(self) -> list[str]:
        """The search tasks in the order the seed gives them."""
        return sorted(self.experiment.tasks, key=lambda task: (digest([self.experiment.seed, task]), task))

    @cached_property
    def closed(self) -> list[st.Key]:
        """The keys of the search that need no more run: filled, failed for good, or taken."""
        names, tasks = set(self.names), set(self.experiment.tasks)
        found = {*self.state.keys, *self.taken}
        return sorted(k for k in found if k[0] in names and k[1] in tasks and self.state.status(k) != "open")

    @cached_property
    def pending(self) -> list[st.Key]:
        """The keys of the search that are planned on as if they were recorded: taken, or not scored yet."""
        tasks = set(self.experiment.tasks)
        found = [*self.taken, *(self.state.runs[r].key for r in self.waiting)]
        return sorted(k for k in found if k[0] in self.names and k[1] in tasks)

    @cached_property
    def handed(self) -> list[tuple[st.Key, Mapping[str, Any]]]:
        """The keys that were handed out and how each was chosen, from the rows and from the takes in force, also when
        their runs are here: a row may not say all that the take does. Their order is no answer's: `begun`, which reads
        them, takes them as a set."""
        out = [(run.key, run.chosen) for ident, run in sorted(self.state.runs.items())
               if run.chosen and st.NOT_ASKED not in self.state.counted[ident].counts]
        gone, held = overruled(self.state.decisions), self.state.takes.runs
        for line in self.state.decisions:
            if line["did"] == "take" and line["id"] not in gone:
                out += [((r["arm"], r["task_id"], r["pair"]), r["chosen"]) for r in line["runs"]
                        if r["id"] in held and isinstance(r.get("chosen"), dict)]
        return out

    @cached_property
    def blocks(self) -> "list[Begun]":
        """The blocks of the search that were begun."""
        return begun(self, self.experiment.tasks)

    @cached_property
    def late(self) -> set[str]:
        """The candidates that joined."""
        return {c.name for c in self.experiment.candidates if c.joined}

    @cached_property
    def deficits(self) -> dict[str, int]:
        """Scores still needed for each verdict, counting pending runs as planned support."""
        need, on = self.experiment.min_runs, [self.key_of(key[0]) for key in self.pending]
        return {n: max(0, need - goals.own_runs(self.engine, n) - on.count(self.key_of(n))) for n in self.names}

    @cached_property
    def lack(self) -> dict[str, int]:
        """The candidates that still need scores and have another try under the ordinary retry limit."""
        return {n: more for n, more in self.deficits.items() if more and self.tries_left(n) > 0}

    def tries_left(self, name: str) -> int:
        """How many new keys this candidate can still try. Closed keys already count outstanding takes."""
        return 2 * self.experiment.min_runs - self.tries(name)

    def tries(self, name: str) -> int:
        """How many keys of the search a candidate has had."""
        return sum(k[0] == name for k in self.closed)

    def on_task(self, names: Iterable[str]) -> dict[str, int]:
        """How many keys of some candidates each search task has had."""
        names, out = set(names), dict.fromkeys(self.experiment.tasks, 0)
        for arm, task, _ in self.closed:
            if arm in names:
                out[task] += 1
        return out

    def least(self, names: Iterable[str]) -> list[str]:
        """The search tasks, those with the fewest runs of some candidates for their weight first."""
        had, at = self.on_task(names), {task: i for i, task in enumerate(self.row)}

        def rank(task: str) -> tuple[float, int]:
            weight = self.experiment.weight(task)
            return ((had[task] + 1) / weight if weight > 0 else float("inf"), at[task])

        return sorted(self.row, key=rank)

    def pair(self, task: str, names: Iterable[str]) -> str:
        """The first repeat of a task in which none of some candidates had a run or a take."""
        names, j = list(names), 1
        while any((n, task, st.block_name(task, j)) in self.state.keys or
                  self.state.status((n, task, st.block_name(task, j))) != "open" for n in names):
            j += 1
        return st.block_name(task, j)

    def hand_out(self, keys: Iterable[st.Key], chosen: Mapping[st.Key, Mapping[str, Any]],
                 purpose: str = "search") -> list[dict[str, Any]]:
        """The runs of some keys."""
        return [st.hand_out(self.experiment, self.state, key, purpose=purpose, chosen=chosen[key]) for key in keys]


def task_of(pair: str) -> str:
    """The task of a block name."""
    return pair.rpartition("#")[0]


@dataclass(frozen=True)
class Begun:
    """A block that was begun, and the look after which it was handed out. Its runs carry both."""

    block: Block
    look: int
    by: str
    p: float | None


def mark(block: Block, look: int, chosen: Mapping[str, Any] = PLAN) -> dict[str, Any]:
    """The `chosen` of a run of a block. It names the whole block, so that a loop that was stopped in the middle of one
    is asked for the rest of it."""
    return {**chosen, "block": {"arms": list(block.arms), "pairs": list(block.pairs), "look": look}}


def begun(seen: Seen, tasks: Iterable[str]) -> list[Begun]:
    """The blocks on some tasks that were begun. Runs of one block and look that say other things of how it was chosen
    are read as the first of them in the order of what they say (`how_chosen`), whatever their order in the log or
    their ids: the same evidence gives the same blocks (plan 02, section 6.3, check 9)."""
    tasks, out = set(tasks), {}
    for key, chosen in seen.handed:
        found = _read(seen, key, chosen, tasks)
        if found is not None:
            at = (found.look, found.block.pairs, found.block.arms)
            out[at] = min(out.get(at, found), found, key=how_chosen)
    return [out[at] for at in sorted(out)]


def how_chosen(found: Begun) -> tuple[str, bool, float, str]:
    """The order of what runs of one block and look say of how it was chosen: by `by`, so a draw comes before a plan
    and keeps its chance for the misfit check, and then by `p`, a number before none. Runs that agree on both give the
    same `Begun`."""
    p = found.p
    number = isinstance(p, (int, float)) and not isinstance(p, bool) and math.isfinite(p)
    return found.by, not number, float(p) if number else 0.0, repr(p)


def _read(seen: Seen, key: st.Key, chosen: Mapping[str, Any], tasks: set[str]) -> Begun | None:
    """The block a run names. None when it names none that could have been handed out with it."""
    said = chosen.get("block")
    if not isinstance(said, dict):
        return None
    arms, pairs, look = said.get("arms"), said.get("pairs"), said.get("look")
    if not (isinstance(arms, list) and isinstance(pairs, list) and type(look) is int and look >= 0):
        return None
    if not all(isinstance(x, str) for x in (*arms, *pairs)) or not set(arms) <= set(seen.names):
        return None
    if any(task_of(p) not in tasks or not NUMBER.fullmatch(p.rpartition("#")[2]) for p in pairs):
        return None
    block = Block(tuple(dict.fromkeys(arms)), tuple(dict.fromkeys(pairs)))
    return Begun(block, look, str(chosen.get("by")), chosen.get("p")) if key in block.keys else None


def missing(seen: Seen, found: Iterable[Begun]) -> list[tuple[st.Key, Begun]]:
    """The open keys of some blocks, as far as they fit, pair by pair: first those with no run yet, then those with one
    run that failed, and so on."""
    out: list[tuple[st.Key, Begun]] = []
    for one in found:
        still = [k for k in one.block.keys if seen.state.status(k) == "open"]
        had = {k: len(seen.state.keys.get(k, ())) for k in still}
        for count in sorted(set(had.values())):
            for pair in one.block.pairs:
                some = [k for k in still if k[2] == pair and had[k] == count]
                if some and seen.purse.fits([*(k[0] for k, _ in out), *(k[0] for k in some)]):
                    out += [(k, one) for k in some]
    return out
