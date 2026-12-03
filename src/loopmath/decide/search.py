"""The search by value: one block at a time, the one that brings the most for each dollar it is planned to cost.

The blocks it chooses among (`9-decide-n.md`, section 4): one task with the base and the most hopeful candidates, up to
eight of them; one candidate on 8 or 64 tasks; one run. Before that every listed candidate gets its least number of
runs; with dollars for a point, as long as they are worth their price. A look at the verdict is due after four runs of
each candidate, as after a batch of the plain strategy.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from ..contracts import goals
from ..contracts import state as st
from ..contracts.canon import digest
from ..contracts.interfaces import NotBuilt
from ..frontier.blocks import CHOSEN_BLOCKS, POLICY_DEFAULTS, best_scores, choose_flat
from . import joined
from .strategy import PLAN, Begun, Block, Offer, Seen, mark, missing, task_of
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


def choose(gains: list[float], prices: list[float | None], keys: tuple[np.ndarray, ...] | None = None) -> int | None:
    """The block that brings the most for each dollar. One that costs nothing and brings something comes first. With no
    price at all it is the one that brings the most. None when none brings anything."""
    gain = np.asarray(gains, float)
    cost = np.array([np.nan if p is None else p for p in prices], float)
    if not (gain > 0).any():
        return None
    if keys is None:
        keys = (np.arange(len(gain)),)
    free = (cost == 0) & (gain > 0)
    if free.any():
        tied = best_scores(np.where(free, gain, -np.inf))
        return int(min(tied, key=lambda i: tuple(k[i] for k in keys)))
    return choose_flat(gain, cost, keys)[0]


def _tie_ranks(seen: Seen, blocks: list[Block]) -> np.ndarray:
    """Each offer's rank by setting, number of runs, composition, then seeded task order."""
    setting = {name: i for i, name in enumerate(seen.names)}
    task = {name: i for i, name in enumerate(seen.row)}

    def order(block: Block) -> tuple:
        arms = tuple(setting[name] for name in block.arms)
        return (min(arms), len(arms) * len(block.pairs), len(arms), arms,
                tuple(task[task_of(pair)] for pair in block.pairs), block.pairs)

    ordered = sorted(range(len(blocks)), key=lambda i: order(blocks[i]))
    return np.argsort(ordered)  # inverse permutation: rank indexed by the original offer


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

    def offer(self, seen: Seen, failed: Sequence[tuple[float, float]] = ()) -> Offer:
        """The block to hand out next, and what it is worth. `failed`: what is not worth its price, as (worth, price)."""
        worth, prices, usd = Worth(seen), Prices(seen), dollars(seen)
        fit = [b for b in self._floor(seen, prices) if prices.fits(b)]
        late = [b for b in fit if set(b.arms) <= seen.late]
        floor = [*late, *[b for b in fit if b not in late][:1]]
        wide = [] if floor and usd is None else [b for b in blocks(seen, worth) if prices.fits(b)]
        if not floor and not wide:
            return Offer(first=[prices.cheapest()])
        block, ended = self._best(seen, worth, prices, wide, floor, usd, failed)
        value = None
        if block is None and usd is not None:
            block, value = self._finish(seen, worth, usd)
        if block is None:
            return Offer(first=[prices.cheapest()], ended=ended)
        owed = block in late and self._holds_least(seen, block.arms[0])
        block, p = self._draw(seen, worth, prices, block, usd)
        look = self._after(seen)
        chosen = {key: mark(block, look, PLAN if p is None else _drawn(seen, key, p)) for key in block.keys}
        if value is None and usd is not None:
            value = stated(seen, usd * worth.gain(seen.pairs(block.keys), LAST))
        return Offer(seen.hand_out(block.keys, chosen), block.names, value=value or said_why(seen), owed=owed)

    def _after(self, seen: Seen) -> int:
        """The last look before a block that is handed out now."""
        made, closed = self._looks(seen)
        return closed if self.look(seen) is not None else made[-1] if made else 0

    def _best(self, seen: Seen, worth: Worth, prices: Prices, wide: list[Block], floor: list[Block],
              usd: float | None, failed: Sequence[tuple[float, float]]) -> tuple[Block | None, str | None]:
        """The block to hand out, or why there is none. With dollars, a block must be worth more than its price. Those for
        candidates that have too few runs (`floor`) come first, in their order, when they are worth it."""
        if usd is None or prices.other is None:
            if floor:
                return floor[0], None
            at = choose([worth.gain(seen.pairs(b.keys)) for b in wide], [prices.of(b.names) for b in wide],
                        (_tie_ranks(seen, wide),))
            return wide[at or 0], None
        tried = [*floor, *wide]
        gains = [worth.gain(seen.pairs(b.keys)) for b in tried]
        costs = [prices.of(b.names) or 0.0 for b in tried]
        good = [i for i in range(len(tried)) if usd * gains[i] > costs[i]]
        ranks = _tie_ranks(seen, tried)
        while good:  # the best one is valued again, with more draws
            first = good[0] < len(floor)
            at = good.pop(0 if first else choose([gains[i] for i in good], [costs[i] for i in good],
                                                 (ranks[good],)) or 0)
            gains[at] = worth.gain(seen.pairs(tried[at].keys), LAST)
            if usd * gains[at] > costs[at]:
                return tried[at], None
        return None, not_worth([*failed, *((usd * g, c) for g, c in zip(gains, costs))])

    def _finish(self, seen: Seen, worth: Worth, usd: float) -> tuple[Block | None, dict | None]:
        """When learning is no longer worth buying, can the gain pay for all the runs a verdict still needs?"""
        if not seen.lack:
            return None, None
        name, sure = goals.leader(seen.engine, seen.experiment)
        if name is None or sure is None or sure < goals.line_for(seen.experiment, self.end(seen)):
            return None, None
        arms = tuple(n for n in seen.names if n in (name, seen.base) and seen.deficits[n])
        if not arms or any(seen.deficits[n] > seen.tries_left(n) for n in arms):
            return None, None
        if None in seen.engine.plan_price([seen.key_of(n) for n in arms], fallback=False):
            return None, None
        missing = [n for n in arms for _ in range(seen.deficits[n])]
        price = seen.purse.price(missing)
        reference = worth.mean[worth.base] if worth.base is not None else worth.mean.mean()
        benefit = float(usd * (worth.mean[worth.keys.index(seen.key_of(name))] - reference))
        if price is None or benefit <= price or not seen.purse.fits(missing, price):
            return None, None
        block = Block(arms, (seen.pair(seen.least(arms)[0], arms),))
        return block, {"usd": benefit, "why": f"finishing all {len(missing)} missing runs costs {price:.3g} USD "
                                               "at the planned prices and allows a verdict"}

    def _floor(self, seen: Seen, prices: Prices) -> list[Block]:
        """The blocks for candidates that have fewer runs than a verdict needs. One that joined runs alone, on the tasks
        `tasks pick` chooses, and one that the budget can bring to its least number of runs comes first. The others run on
        one task with the base, up to eight of them, or where that does not fit the one that lacks the least. What is kept
        for the last runs leaves what is lacking and no more, so then the base is in it when it lacks runs too."""
        few = seen.lack
        late = sorted((n for n in few if n in seen.late), key=lambda n: not self._holds_least(seen, n))
        out = [Block((name,), tuple(seen.pair(task, [name]) for task in joined.tasks(seen, name, few[name])))
               for name in late]
        old = [n for n in few if n not in seen.late]
        others = sorted((n for n in old if n != seen.base), key=lambda n: -few[n])
        nearest = sorted(others, key=lambda n: (few[n], prices.each[n] or 0.0))
        for some in (others[:TOP[0]], nearest[:1]) if old else ():
            arms = tuple(n for n in seen.names if n in some or n == seen.base and (n in few or not seen.purse.kept_runs))
            out.append(Block(arms, (seen.pair(seen.least(arms)[0], arms),)))
        return out

    def _holds_least(self, seen: Seen, name: str) -> bool:
        """Whether what is left holds all the runs that a candidate lacks."""
        return seen.purse.fits([name] * seen.lack[name])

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
            on = [b for b in on if b.pairs[0] == own or usd * worth.gain(seen.pairs(b.keys), LAST) > cost]
        drawn = on[int(rng.integers(len(on)))]
        return drawn, (1 - EXPLORE) * (drawn.pairs[0] == own) + EXPLORE / len(on)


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
    every = [name_of[key] for key in worth.hopeful()]
    top = every[:TOP[0]]
    base = [seen.base] if seen.base is not None else []
    out = []
    for task in seen.least(seen.names)[:TASKS]:
        for k in dict.fromkeys(min(k, len(top)) for k in TOP):
            arms = tuple(n for n in seen.names if n in base or n in top[:k])
            if len(arms) > 1:
                out.append(Block(arms, (seen.pair(task, arms),)))
    had = seen.on_task(seen.names)
    known = sorted(seen.row, key=lambda task: -had[task])[:ALONE]
    for name in (*base, *every):
        tasks = seen.least([name])
        several = [tasks[:n] for n in CHOSEN_BLOCKS if n <= len(tasks)]
        for some in (*([t] for t in dict.fromkeys([*tasks[:ALONE], *known])), *several):
            out.append(Block((name,), tuple(seen.pair(task, [name]) for task in some)))
    return out


# Dollars for a point of quality.

PRICE = "what a run teaches about a price is not counted"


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
                                f"there will be; {PRICE}"}


def stated(seen: Seen, usd: float) -> dict[str, Any]:
    """What a block is worth, for an answer."""
    return {"usd": usd, "why": PRICE if seen.experiment.goal.cost_cap_usd is not None else None}


def of_batch(seen: Seen, keys: list[st.Key]) -> tuple[dict[str, Any] | None, Offer | None]:
    """What a batch of the plain strategy is worth. When that is not more than its price, what comes in its place: a block
    that is worth its price, or the end of the search."""
    usd = dollars(seen)
    if usd is None or not full(seen):
        return said_why(seen), None
    value, price = usd * Worth(seen).gain(seen.pairs(keys), LAST), Prices(seen).of(key[0] for key in keys)
    if price is not None and value <= price:
        return None, Search().offer(seen, [(value, price)])
    return stated(seen, value), None
