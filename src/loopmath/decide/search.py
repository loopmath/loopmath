"""The search by value: one block at a time, the one that brings the most for each dollar it is planned to cost.

The blocks it chooses among (`9-decide-n.md`, section 4): one task with the base and the most hopeful candidates, up to
eight of them; one candidate on 8 or 64 tasks; one run. Before that every listed candidate gets its least number of
runs. A look at the verdict is due after four runs of each candidate, as after a batch of the plain strategy.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping

import numpy as np

from ..contracts import goals
from ..contracts import state as st
from ..contracts.canon import digest
from ..contracts.interfaces import NotBuilt
from ..frontier.blocks import CHOSEN_BLOCKS, POLICY_DEFAULTS, choose_flat
from . import joined
from .strategy import PLAN, Begun, Block, Offer, Seen, mark, missing
from .thin import BATCH
from .worth import LAST, Worth

TOP = (8, 4, 2, 1)  # how many candidates run on one task beside the base
TASKS, ALONE = 8, 2  # how many tasks a block with several candidates is valued on, and twice a run of one
EXPLORE = POLICY_DEFAULTS["explore"]  # the share of blocks whose task is drawn at equal chance, for the misfit check


def full(seen: Seen) -> bool:
    """Whether the engine can say what a block would tell."""
    name = seen.names[0]
    try:
        seen.engine.lookahead_block([(seen.key_of(name), seen.row[0])], [seen.key_of(name)])
    except NotBuilt:
        return False
    return True


def dollars(seen: Seen) -> float | None:
    """What a point of the gain is worth, where the experiment says it and the gain is in points."""
    return seen.experiment.usd_per_point if seen.experiment.goal.kind == "best_under_cost" else None


class Prices:
    """What blocks are planned to cost. A candidate with no plan price counts as the mean of those that have one."""

    def __init__(self, seen: Seen) -> None:
        self.seen = seen
        self.each = {name: seen.purse.price([name]) for name in seen.names}
        known = [p for p in self.each.values() if p is not None]
        self.other = math.fsum(known) / len(known) if known else None

    def of(self, names: Iterable[str]) -> float | None:
        """The price of one run of each of some candidates, or None when none can be planned."""
        prices = [self.other if self.each[n] is None else self.each[n] for n in names]
        return None if self.other is None else math.fsum(p for p in prices if p is not None)

    def fits(self, block: Block) -> bool:
        """Whether a block fits in what is left."""
        return self.seen.purse.fits(block.names, self.of(block.names))

    def cheapest(self) -> str:
        """The candidate whose run costs the least."""
        return min(self.seen.names, key=lambda n: math.inf if self.each[n] is None else self.each[n])


def choose(gains: list[float], prices: list[float | None]) -> int | None:
    """The block that brings the most for each dollar. One that costs nothing and brings something comes first. With no
    price at all it is the one that brings the most. None when none brings anything."""
    gain = np.asarray(gains, float)
    cost = np.array([np.nan if p is None else p for p in prices], float)
    if not (gain > 0).any():
        return None
    free = (cost == 0) & (gain > 0)
    if free.any():
        return int(np.where(free, gain, -np.inf).argmax())
    return choose_flat(gain, cost, (np.arange(len(gain)),))[0]


class Search:
    """Chooses by value. It needs an engine that can say what a block would tell."""

    # What was begun, and the looks.

    def begun(self, seen: Seen) -> list[dict[str, Any]]:
        """The rest of the blocks that were begun."""
        found = missing(seen, seen.blocks)
        return seen.hand_out([key for key, _ in found], {key: self._again(seen, key, one) for key, one in found})

    def _again(self, seen: Seen, key: st.Key, one: Begun) -> dict[str, Any]:
        if one.by != "draw":
            return mark(one.block, one.look)
        return mark(one.block, one.look, _drawn(seen, key, one.p))

    def _looks(self, seen: Seen) -> tuple[list[int], int]:
        """The looks that were made, each as the number of keys that were closed at it, and how many are closed now."""
        return sorted({one.look for one in seen.blocks} - {0}), len(seen.closed)

    def look(self, seen: Seen) -> goals.Looks | None:
        """A look is due when four runs of each candidate came after the last one."""
        made, closed = self._looks(seen)
        return self.end(seen) if closed - (made[-1] if made else 0) >= BATCH * len(seen.names) else None

    def end(self, seen: Seen) -> goals.Looks:
        """The look after those that were made, and how many there are when the budget is used up."""
        made, closed = self._looks(seen)
        size, nth = BATCH * len(seen.names), len(made) + 1
        more = closed - (made[-1] if made else 0) + seen.purse.holds(seen.names)
        return goals.Looks(nth, max(nth, len(made) + math.ceil(more / size)))

    # What comes next.

    def offer(self, seen: Seen) -> Offer:
        """The block to hand out next, and what it is worth."""
        worth, prices, usd = Worth(seen), Prices(seen), dollars(seen)
        floor = next((b for b in self._floor(seen) if prices.fits(b)), None)
        wide = [] if floor is not None and usd is None else [b for b in blocks(seen, worth) if prices.fits(b)]
        if floor is None and not wide:
            return Offer(first=[prices.cheapest()])
        block, ended = floor, None
        if usd is not None or floor is None:
            block, ended = self._best(seen, worth, prices, wide, floor, usd)
        if block is None:
            return Offer(first=[prices.cheapest()], ended=ended)
        block, p = self._draw(seen, worth, prices, block, usd)
        look = self._after(seen)
        chosen = {key: mark(block, look, PLAN if p is None else _drawn(seen, key, p)) for key in block.keys}
        value = None
        if usd is not None:
            value = {"usd": usd * worth.gain(seen.pairs(block.keys), LAST), "why": None}
        return Offer(seen.hand_out(block.keys, chosen), block.names, value=value or said_why(seen))

    def _after(self, seen: Seen) -> int:
        """The last look before a block that is handed out now."""
        made, closed = self._looks(seen)
        return closed if self.look(seen) is not None else made[-1] if made else 0

    def _best(self, seen: Seen, worth: Worth, prices: Prices, wide: list[Block], floor: Block | None,
              usd: float | None) -> tuple[Block | None, str | None]:
        """The block to hand out, or why there is none. With dollars, a block must be worth more than its price. A
        candidate that has too few runs comes first while any block is worth it."""
        if usd is None or prices.other is None:
            at = choose([worth.gain(seen.pairs(b.keys)) for b in wide], [prices.of(b.names) for b in wide])
            return floor or wide[at or 0], None
        tried = [floor, *wide] if floor is not None else wide
        gains = [worth.gain(seen.pairs(b.keys)) for b in tried]
        costs = [prices.of(b.names) or 0.0 for b in tried]
        good = [i for i in range(len(tried)) if usd * gains[i] > costs[i]]
        while good:  # the best one is valued again, with more draws
            at = good.pop(0 if floor is not None else choose([gains[i] for i in good], [costs[i] for i in good]) or 0)
            gains[at] = worth.gain(seen.pairs(tried[at].keys), LAST)
            if usd * gains[at] > costs[at]:
                return floor or tried[at], None
        owed = lacking(seen, worth, prices, usd, self.end(seen))
        if owed is not None and prices.fits(owed):
            return owed, None
        return None, not_worth([(usd * g, c) for g, c in zip(gains, costs)])

    def _floor(self, seen: Seen) -> list[Block]:
        """The blocks for candidates that have fewer runs than a verdict needs: on one task with the base, and one that
        joined alone, on the tasks `tasks pick` chooses."""
        late, few = {c.name for c in seen.experiment.candidates if c.joined}, few_runs(seen)
        out, old = [], [n for n in few if n not in late]
        if old:
            most = set(sorted((n for n in old if n != seen.base), key=lambda n: (-few[n], seen.names.index(n)))[:TOP[0]])
            arms = tuple(n for n in seen.names if n == seen.base or n in most)
            out.append(Block(arms, (seen.pair(seen.least(arms)[0], arms),)))
        for name in (n for n in few if n in late):
            out.append(Block((name,), tuple(seen.pair(task, [name]) for task in joined.tasks(seen, name, few[name]))))
        return out

    def _draw(self, seen: Seen, worth: Worth, prices: Prices, block: Block,
              usd: float | None) -> tuple[Block, float | None]:
        """In a share of the answers the task of a block on one task is drawn at equal chance, as today. The run says
        with what chance it got its task. With dollars, only tasks on which the block is worth its price are drawn."""
        if len(block.pairs) != 1:
            return block, None
        rng = np.random.default_rng(int(digest([seen.experiment.seed, "draw", len(seen.closed)])[7:23], 16))
        if rng.random() >= EXPLORE:
            return block, None
        own = block.pairs[0]
        on = [Block(block.arms, (seen.pair(task, block.arms),)) for task in seen.row]
        cost = prices.of(block.names)
        if usd is not None and cost is not None:
            on = [b for b in on if b.pairs[0] == own or usd * worth.gain(seen.pairs(b.keys)) > cost]
        drawn = on[int(rng.integers(len(on)))]
        return drawn, (1 - EXPLORE) * (drawn.pairs[0] == own) + EXPLORE / len(on)


def few_runs(seen: Seen) -> dict[str, int]:
    """The candidates with fewer runs of their own than a verdict needs, and how many they lack. Runs that are planned on
    count. One whose runs keep failing is not waited for."""
    need, on = seen.experiment.min_runs, [seen.key_of(key[0]) for key in seen.pending]
    lack = {n: need - goals.own_runs(seen.engine, n) - on.count(seen.key_of(n)) for n in seen.names}
    return {n: more for n, more in lack.items() if more > 0 and seen.tries(n) < 2 * need}


def lacking(seen: Seen, worth: Worth, prices: Prices, usd: float, looks: goals.Looks) -> Block | None:
    """Runs that a verdict lacks and nothing else: the candidate closest to one is sure enough, and it or the base has too
    few runs. They tell little. What they are worth is what the adoption brings, over the base or over any pick."""
    name, sure = goals.leader(seen.engine, seen.experiment)
    few = {n: more for n, more in few_runs(seen).items() if n in (name, seen.base)}
    if not few or name is None or sure is None or sure < goals.line_for(seen.experiment, looks):
        return None
    old = worth.mean[worth.base] if worth.base is not None else worth.mean.mean()
    rise, price = worth.mean[worth.keys.index(seen.key_of(name))] - old, prices.of(n for n in few for _ in range(few[n]))
    if price is None or usd * rise <= price:
        return None
    return Block(tuple(few), (seen.pair(seen.least(few)[0], few),))


def _drawn(seen: Seen, key: st.Key, p: float | None) -> Mapping[str, Any]:
    """The `chosen` of a run whose task was drawn: the chance of it, and the quality that was predicted."""
    mean, _ = seen.engine.by_task([seen.key_of(key[0])], [key[1]])
    return {"by": "draw", "p": p, "predicted": float(np.asarray(mean)[0, 0])}


def blocks(seen: Seen, worth: Worth) -> list[Block]:
    """The blocks to choose among. The first is the default: the base and the most hopeful candidates on the task that
    had the fewest runs. One run is valued on the tasks where its candidate has the fewest, and on those where all of them
    together have the most: what is known of such a task makes a run there say more."""
    name_of: dict[str, str] = {}
    for name in seen.names:
        name_of.setdefault(seen.key_of(name), name)
    top = [name_of[key] for key in worth.hopeful()][:TOP[0]]
    base = [seen.base] if seen.base is not None else []
    out = []
    for task in seen.least(seen.names)[:TASKS]:
        for k in dict.fromkeys(min(k, len(top)) for k in TOP):
            arms = tuple(n for n in seen.names if n in base or n in top[:k])
            if len(arms) > 1:
                out.append(Block(arms, (seen.pair(task, arms),)))
    had = seen.on_task(seen.names)
    known = sorted(seen.row, key=lambda task: -had[task])[:ALONE]
    for name in (*base, *top):
        tasks = seen.least([name])
        several = [tasks[:n] for n in CHOSEN_BLOCKS if n <= len(tasks)]
        for some in (*([t] for t in dict.fromkeys([*tasks[:ALONE], *known])), *several):
            out.append(Block((name,), tuple(seen.pair(task, [name]) for task in some)))
    return out


# Dollars for a point of quality.


def not_worth(tried: Iterable[tuple[float, float]]) -> str:
    """Why the search is over: no block is worth more than its price."""
    usd, cost = max(tried, key=lambda t: t[0] / t[1] if t[1] else math.inf)
    return f"no block of runs is worth more than its price: the best one is worth {usd:.3g} USD and is planned to cost " \
           f"{cost:.3g} USD"


def said_why(seen: Seen) -> dict[str, Any] | None:
    """Why a block has no worth in dollars, where the experiment gives dollars."""
    if seen.experiment.usd_per_point is None or dollars(seen) is not None:
        return None
    return {"usd": None, "why": "the goal is about what runs cost, and the experiment does not say how many of them "
                                "there will be"}


def of_batch(seen: Seen, keys: list[st.Key], looks: goals.Looks) -> tuple[dict[str, Any] | None, str | None]:
    """What a batch of the plain strategy is worth, and why the search is over when no block is worth its price."""
    usd = dollars(seen)
    if usd is None or not full(seen):
        return said_why(seen), None
    worth, prices = Worth(seen), Prices(seen)
    value, price = usd * worth.gain(seen.pairs(keys), LAST), prices.of(key[0] for key in keys)
    if price is not None:
        fit = [b for b in blocks(seen, worth) if prices.fits(b)]
        tried = [(value, price), *((usd * worth.gain(seen.pairs(b.keys)), prices.of(b.names)) for b in fit)]
        if all(v <= p for v, p in tried) and lacking(seen, worth, prices, usd, looks) is None:
            return None, not_worth(tried)
    return {"usd": value, "why": None}, None
