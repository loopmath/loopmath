"""The policy of the thin path: a base and a few named candidates, run in batches of whole blocks.

The blocks of an experiment stand in one fixed row: the tasks in an order shuffled by the seed, and then the same again.
Every four of them are a batch, whatever was handed out at once. A block is complete when no run of it can come any more.
A batch is open while one of its blocks is not complete and its missing runs fit in what is left of the budget, or are
taken. So the batch an experiment is in can be read from its state alone.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any, Iterator

from ..contracts import answers, goals, warnings
from ..contracts import state as st
from ..contracts.canon import digest
from ..contracts.experiment import Experiment

BATCH = 4  # the blocks of a batch

Block = list[st.Key]

warnings.register("held_back_not_run", "`next` does not hand out the last runs on the held back tasks of {experiment} "
                  "yet, and no candidate is adopted without them",
                  "Define the experiment with `held_back_use` `none` to decide on the search tasks.")


class ThinPolicy:
    """Runs every listed candidate in whole blocks, and asks `goals.verdict` after each batch."""

    def next(self, experiment: Experiment, engine: Any, state: st.LoopState) -> dict[str, Any]:
        """What to do next."""
        made = answers.decided(experiment, engine, state)
        if made is not None:
            return made
        warn = []
        if experiment.held_back and experiment.held_back_use == "last":
            warn.append(warnings.make("held_back_not_run", experiment=experiment.id))
        place = _place(experiment, engine, state)
        runs = [st.hand_out(experiment, state, key) for block in place.fit for key in block]
        if runs and place.begun:
            return answers.next_answer(experiment, engine, state, action="run", runs=runs, warn=warn)
        wait = _wait(state)
        if wait is not None:
            return answers.next_answer(experiment, engine, state, action="wait", wait=wait, warn=warn)
        looks = _looks(experiment, engine, state, place)
        ended = None if goals.wants_held_back(engine, experiment, state, looks=looks) is None else \
            "the last runs on the held back tasks are not handed out yet"
        found = goals.verdict(engine, experiment, state, ended=ended, block=[key[0] for key in place.first],
                              looks=looks)
        if found is not None:
            return answers.next_answer(experiment, engine, state, action="stop", stop=found, warn=warn)
        return answers.next_answer(experiment, engine, state, action="run", runs=runs, warn=warn)


@dataclass(frozen=True)
class _Place:
    """Where an experiment is: the first batch that is open. With none, `fit` is empty."""

    nth: int  # the number of the last batch that was begun, from 1
    done: int  # the blocks that are complete, up to here
    begun: bool  # whether a key of the open batch has a run or is taken
    fit: list[Block]  # the missing runs of the open batch, block by block, that fit in what is left
    first: Block  # the missing runs of the first block that fits, or when none does, of the first that is not complete


def _place(experiment: Experiment, engine: Any, state: st.LoopState) -> _Place:
    """A key that failed as often as it is tried counts as there: no run of it comes any more. When the budget closed a
    batch, no new batch is begun. One that was begun already is still completed where that fits."""
    nth, done, short, row = 1, 0, [], _blocks(experiment)
    for n in itertools.count(1):
        batch = [next(row) for _ in range(BATCH)]
        words = {key: state.status(key) for block in batch for key in block}
        begun = any(word != "open" or key in state.keys for key, word in words.items())
        if short and not begun:
            break
        nth = n if begun else nth
        done += sum(all(words[key] in ("filled", "failed") for key in block) for block in batch)
        missing = [keys for keys in ([key for key in block if words[key] == "open"] for block in batch) if keys]
        fit = _fitting(experiment, engine, state, missing)
        if fit or "taken" in words.values():
            return _Place(nth, done, begun, fit, fit[0] if fit else [])
        short = short or (missing[0] if missing else [])
    return _Place(nth, done, False, [], short)


def _fitting(experiment: Experiment, engine: Any, state: st.LoopState, missing: list[Block]) -> list[Block]:
    """The blocks whose missing runs fit together in what is left of the budget. One that does not is passed over."""
    out: list[Block] = []
    for block in missing:
        if goals.fits(engine, experiment, state, [key[0] for keys in (*out, block) for key in keys]):
            out.append(block)
    return out


def _blocks(experiment: Experiment) -> Iterator[Block]:
    """The keys of each block of the row, without end."""
    tasks = sorted(experiment.tasks, key=lambda task: (digest([experiment.seed, task]), task))
    j = 0
    while True:
        j += 1
        for task in tasks:
            yield [(name, task, st.block_name(task, j)) for name in experiment.names]


def _wait(state: st.LoopState) -> dict[str, Any] | None:
    """What the experiment waits for, or None."""
    waiting, taken = state.waiting(), state.outstanding()
    if waiting:
        return {"reason": "runs wait for their score", "blocking": waiting}
    if taken:
        return {"reason": "runs that were taken are not here yet", "blocking": ["/".join(key) for key in taken]}
    return None


def _looks(experiment: Experiment, engine: Any, state: st.LoopState, place: _Place) -> goals.Looks:
    """The number of the batch that was just closed, and the number of batches the budget holds. Both come from the
    state, so a question asked twice is one look."""
    rest, size = goals.left(experiment, state), len(experiment.names)
    more = rest["runs_left"] // size
    price = goals.price_of(engine, experiment, state, experiment.names) if rest["usd_left"] is not None else None
    if price:
        more = min(more, int(rest["usd_left"] / price + 1e-9))
    return goals.Looks(place.nth, max(place.nth, math.ceil((place.done + more) / BATCH)))
