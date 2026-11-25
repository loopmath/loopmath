"""The policy of the thin path: a base and a few named candidates, run in batches of whole blocks.

The blocks of an experiment stand in one fixed row: the tasks in an order shuffled by the seed, and then the same again.
Every four of them are a batch. So the batch an experiment is in can be read from its state alone.
"""

from __future__ import annotations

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
        place = _place(experiment, state)
        runs = _runs(experiment, engine, state, place)
        if runs and place.started:
            return answers.next_answer(experiment, engine, state, action="run", runs=runs, warn=warn)
        wait = _wait(state)
        if wait is not None:
            return answers.next_answer(experiment, engine, state, action="wait", wait=wait, warn=warn)
        looks = _looks(experiment, engine, state, place)
        ended = None if goals.wants_held_back(engine, experiment, state, looks=looks) is None else \
            "the last runs on the held back tasks are not handed out yet"
        found = goals.verdict(engine, experiment, state, ended=ended, block=[key[0] for key in place.missing[0]],
                              looks=looks)
        if found is not None:
            return answers.next_answer(experiment, engine, state, action="stop", stop=found, warn=warn)
        return answers.next_answer(experiment, engine, state, action="run", runs=runs, warn=warn)


@dataclass(frozen=True)
class _Place:
    """Where an experiment is: the first batch that is not all there."""

    done: int  # the blocks that are all there, in this batch and before it
    missing: list[Block]  # the open keys of this batch, block by block
    started: bool  # whether a key of this batch has a run or is taken


def _place(experiment: Experiment, state: st.LoopState) -> _Place:
    """A key that failed as often as it is tried is there too: no run of it comes any more."""
    done, row = 0, _blocks(experiment)
    while True:
        batch = [next(row) for _ in range(BATCH)]
        words = {key: state.status(key) for block in batch for key in block}
        whole = [all(words[key] in ("filled", "failed") for key in block) for block in batch]
        done += sum(whole)
        if not all(whole):
            missing = [[key for key in block if words[key] == "open"] for block in batch]
            return _Place(done, [keys for keys in missing if keys],
                          any(word != "open" or key in state.keys for key, word in words.items()))


def _blocks(experiment: Experiment) -> Iterator[Block]:
    """The keys of each block of the row, without end."""
    tasks = sorted(experiment.tasks, key=lambda task: (digest([experiment.seed, task]), task))
    j = 0
    while True:
        j += 1
        for task in tasks:
            yield [(name, task, st.block_name(task, j)) for name in experiment.names]


def _runs(experiment: Experiment, engine: Any, state: st.LoopState, place: _Place) -> list[dict[str, Any]]:
    """The runs that are missing, as many whole blocks as fit in what is left of the budget."""
    keys: Block = []
    for block in place.missing:
        if not goals.fits(engine, experiment, state, [key[0] for key in [*keys, *block]]):
            break
        keys += block
    return [st.hand_out(experiment, state, key) for key in keys]


def _wait(state: st.LoopState) -> dict[str, Any] | None:
    """What the experiment waits for, or None."""
    waiting, taken = state.waiting(), state.outstanding()
    if waiting:
        return {"reason": "runs wait for their score", "blocking": waiting}
    if taken:
        return {"reason": "runs that were taken are not here yet", "blocking": ["/".join(key) for key in taken]}
    return None


def _looks(experiment: Experiment, engine: Any, state: st.LoopState, place: _Place) -> goals.Looks:
    """The number of the batch that was just completed, and the number of batches the budget holds. Both come from the
    state, so a question asked twice is one look."""
    rest, size = goals.left(experiment, state), len(experiment.names)
    fit = rest["runs_left"] // size
    price = goals.price_of(engine, experiment, state, experiment.names) if rest["usd_left"] is not None else None
    if price:
        fit = min(fit, int(rest["usd_left"] / price + 1e-9))
    nth = max(1, math.ceil(place.done / BATCH))
    return goals.Looks(nth, max(nth, math.ceil((place.done + fit) / BATCH)))
