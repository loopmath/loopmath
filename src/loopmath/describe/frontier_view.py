"""The frontier view: the best candidate under each cost."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..contracts import goals
from ..contracts.experiment import Experiment
from ..frontier.pareto import frontier_mask, frontier_mask_batch


def frontier_view(experiment: Experiment, engine: Any) -> dict[str, Any]:
    """Each listed candidate with cost evidence, the cheapest first: whether it is on the frontier of quality and cost,
    and in which share of the belief's draws it is. From its cost on, up to that of the next one on the frontier, it is
    the best there is. Names that share a key are one point. A candidate whose cost is unknown is named apart: it is on
    no frontier, and no cost is put in its place."""
    by_key: dict[str, list[str]] = {}
    for name in experiment.names:
        by_key.setdefault(goals.key_of(engine, name), []).append(name)
    cost = {k: float(engine.c([k])[0]) for k, names in by_key.items() if goals.has_cost(engine, names[0])}
    keys = sorted((k for k, c in cost.items() if math.isfinite(c)), key=lambda k: (cost[k], by_key[k]))
    points: list[dict[str, Any]] = []
    if keys:
        quality = np.asarray(engine.q(keys), float)
        on = frontier_mask([cost[k] for k in keys], quality)
        q, c = engine.draws(keys, goals.DRAWS, np.random.default_rng(goals.SEED))
        share = frontier_mask_batch(c, q).mean(axis=0)
        points = [{"names": by_key[k], "cost_usd": cost[k], "quality": float(quality[i]), "on_frontier": bool(on[i]),
                   "p_frontier": float(share[i])} for i, k in enumerate(keys)]
    return {"points": points, "no_cost": [n for k, names in by_key.items() if k not in keys for n in names]}
