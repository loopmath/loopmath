"""What the candidates' parts are to the frontier model: the settings it was tuned on, and the columns beside them.

The parts named `model` and `effort` are the model and the effort of a setting, whose terms were tuned on benchmarks.
Every other part, and every interaction, is a column of the design, and each column has a term with one spread. Each key
has a term of its own besides, as each setting had: on a grid of models and efforts it is their interaction. So a grid
has the prior of the frontier before the rewrite, to the bit (D19, `tests/engines/test_engines_pin.py`).

Which keys there are and what the columns are comes from the design. A column of the model part, or of an effort that the
prior knows (a word in `LEVELS`), is what the tuned terms are for, and has no term of its own. Every other column is an
ordinary one: one of another part or of another effort, one that stands for more than one part, and one of a design that
does not say what its columns are for (`Design.part_of`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np

from .. import frontier
from ..contracts.canon import canonical
from ..contracts.experiment import Experiment
from ..contracts.interfaces import Design
from ..frontier.cost import FrontierCost, anchors
from ..frontier.model import N_EFFORT, ModelConfig, build_prior, family, step_prior

MODEL, EFFORT = "model", "effort"  # the parts the prior knows, by name
LEVELS = {"low": 0, "medium": 1, "high": 2, "xhigh": 3, "max": 4, "default": 2, "": 2}  # as `frontier.commands.EFFORT`
COST_STEP = 0.4  # as `frontier.commands.COST_STEP`: the log cost of one effort level more
SPREAD = 0.3  # the sd of a column's effect, on the scale of a setting's own term (`ModelConfig.tau_u`) and as large
# Input plus output tariff per million tokens when the benchmark dollars in tb_prior.csv were recorded.
# The gpt-6-1-sol TB 4.0 submission reports run costs but gives no benchmark-time tariff.
PAID_AT = {"claude-fable-5": 60.0, "claude-fable-5-1": 60.0, "claude-opus-4-7": 30.0, "claude-opus-4-8": 30.0,
           "claude-opus-5": 30.0, "claude-opus-5-5": 24.0, "claude-sonnet-5": 12.0, "claude-sonnet-5-5": 12.0,
           "gpt-6-luna": 0.6, "gpt-6-sol": 12.0}


@dataclass(frozen=True)
class Terms:
    """What the model reads of each key, in the order of the keys."""

    models: list[str]
    named: list[bool]  # whether the key's parts name that model. The others have models that no prior knows
    effort: np.ndarray  # (S,), the level
    columns: np.ndarray  # (S, C), those with a term of their own
    unused: list[str]  # the parts that differ and have no term at all
    alone: Sequence[bool] = ()  # whether the key has no parts beside some that have, and so tells them nothing


def text(value: Any) -> str:
    """A part's value as text."""
    return value if isinstance(value, str) else canonical(value)


def filled(design: Design, experiment: Experiment, keys: Sequence[str]) -> dict[str, dict[str, Any]]:
    """The parts of each key. One it does not mention has the base's value (D3); a key with no parts has none."""
    base = design.parts.get(design.keys.get(experiment.base)) or {} if experiment.base is not None else {}
    return {k: {**base, **held} if (held := design.parts.get(k)) else {} for k in keys}


def read(design: Design, experiment: Experiment, keys: Sequence[str]) -> Terms:
    """The terms of the keys of a design.

    With columns, the keys whose parts name no model have one model together, which no prior knows: their columns say how
    they differ. A base with no parts is one of them, since the parts of the others differ from its own, and its row is
    theirs to be set against. Without columns each has a model of its own, and so does every key with no parts, which
    nothing but its name tells from another. Where some have parts, one with none is on its own (`alone`), also the
    base."""
    parts = filled(design, experiment, keys)
    some = any(parts.values())
    base = design.keys.get(experiment.base) if experiment.base is not None else None
    described = [bool(parts[k]) or (some and k == base) for k in keys]
    taken = {text(p[MODEL]) for p in parts.values() if MODEL in p}
    models, shared = [], None
    for i, k in enumerate(keys):
        own = f"candidate {i:03d}"  # no name of the user: it might be a model the prior knows
        while own in taken:
            own += "'"
        if design.columns and described[i]:
            shared = own = shared or own
        models.append(text(parts[k][MODEL]) if MODEL in parts[k] else own)

    words = [_word(p) for p in parts.values()]
    tuned = any(MODEL in p or w is not None for p, w in zip(parts.values(), words))
    usual = LEVELS[""] if tuned else N_EFFORT - 1
    effort = np.array([usual if w is None else LEVELS[w] for w in words], int)

    rows = np.array([tuple(design.rows.get(k) or (0.0,) * len(design.columns)) for k in keys], float)
    rows = rows.reshape(len(keys), len(design.columns))
    tuned_column = [(part := design.part_of(j)) is not None and is_tuned(*part) for j in range(len(design.columns))]
    own = rows.any(0) & ~np.array(tuned_column, bool)
    return Terms(models, [MODEL in p for p in parts.values()], effort, rows[:, own],
                 [] if design.columns else _unused([p for p, is_one in zip(parts.values(), described) if is_one]),
                 [some and not parts[k] for k in keys])


def is_tuned(part: str, value: Any) -> bool:
    """Whether the prior has a term of its own for a part's value."""
    return part == MODEL or (part == EFFORT and _known(value))


def _known(value: Any) -> bool:
    return isinstance(value, str) and value in LEVELS


def _word(parts: Mapping[str, Any]) -> str | None:
    """The effort that parts name, when the prior knows it."""
    return parts.get(EFFORT) if _known(parts.get(EFFORT)) else None


def _unused(held: Sequence[Mapping[str, Any]]) -> list[str]:
    """The parts in which candidates differ, beside models and efforts the prior knows."""
    def differ(part: str) -> bool:
        return len({canonical(p[part]) if part in p else None for p in held}) > 1

    tuned = {MODEL} if any(EFFORT in p and _word(p) is None for p in held) else {MODEL, EFFORT}
    return [part for part in dict.fromkeys(name for p in held for name in p) if part not in tuned and differ(part)]


def prior(terms: Terms) -> dict[str, Any]:
    """The tuned prior of the keys."""
    pool = SimpleNamespace(S=len(terms.models), model=terms.models, fam=[family(m) for m in terms.models],
                           effort=terms.effort)
    out = build_prior(pool, _benchmarks(), ModelConfig(effort_prior="learned"), parts=_kernel(terms))
    return _apart(out, terms.alone)


def _apart(out: dict[str, Any], alone: Sequence[bool]) -> dict[str, Any]:
    """The prior with no covariance of the quality of a key with no parts with that of any other key, where some keys
    have parts. Nothing but its name tells such a key from another, so what one shows says nothing of the next. A design
    whose keys all have no parts has the prior that the frontier had before parts (D19): its names share a level."""
    if not any(alone):
        return out
    keep = ~np.array(alone)
    mask = np.outer(keep, keep) | np.eye(len(keep), dtype=bool)
    st = out["steps"]["q"]
    for name in ("base", "mats", "model_mats"):
        held = st[name]
        st[name] = held * mask if name == "base" else type(held)(m * mask for m in held)
    out["m0"], out["S0"] = step_prior(st, st["spread0"])
    return out


def _kernel(terms: Terms) -> np.ndarray | None:
    return SPREAD ** 2 * terms.columns @ terms.columns.T if terms.columns.size else None


def _benchmarks() -> Any:
    import pandas as pd

    return pd.read_csv(Path(frontier.__file__).with_name("tb_prior.csv"), dtype={"bench": str},
                       float_precision="round_trip")


# Effects.


def own_steps(terms: Terms, prior: Mapping[str, Any], fitted: np.ndarray | None) -> dict[str, float]:
    """How many times as large as usual the effort steps of a model are fitted to be, by model, where that is fitted."""
    models = sorted(set(terms.models))
    return {} if fitted is None else {models[m]: float(r) for m, r in zip(prior["steps"]["q"]["ladder"], fitted[3:])}


def gap(models: Sequence[str], levels: Sequence[int], fitted: np.ndarray | None, own: Mapping[str, float]) -> float:
    """The prior variance of how far apart two settings are in ability, less that of their own terms, on the scale of a
    setting's own term: of two models at one effort, or of two efforts of one model. `fitted` has the spreads of the
    effort steps, when they were refitted, and `own` what they are for a model (`own_steps`)."""
    pool = SimpleNamespace(S=2, model=list(models), fam=[family(m) for m in models], effort=np.array(levels, int))
    cfg = ModelConfig(effort_prior="learned")
    steps = build_prior(pool, _benchmarks(), cfg)["steps"]["q"]
    spread = steps["spread0"] if fitted is None else np.concatenate([fitted[:3], np.ones(len(steps["ladder"]))])
    S0 = step_prior(steps, spread)[1]
    for model, times in own.items():
        down = np.where(np.array(models) == model, steps["xs"], 0.0)
        S0 = S0 + spread[2] ** 2 * (times ** 2 - 1) * np.outer(down, down)
    return max(float(S0[0, 0] + S0[1, 1] - 2 * S0[0, 1]) - 2 * cfg.tau_u ** 2, 0.0)


# Cost.


def model_prices(terms: Terms, table: Any) -> tuple[np.ndarray, np.ndarray]:
    """What a run of each key costs by its model, and whether a benchmark measured it. NaN for a key whose parts name no
    model, one that no benchmark and no price is known of, and with no price table. 0 for a model that is free.

    The formula is that of `frontier.commands.frontier_cost`, with three differences. The dollars of the benchmarks go
    with the prices of their day, so they are taken at those of the table. A model with a price, whose benchmark's day
    is not known (`PAID_AT`), is taken at its price and not at that benchmark, and does not say what others cost for
    each dollar of price. And a model with a price alone, where none of the others has a benchmark, is taken at what the
    benchmarks cost for each dollar of price; today's has 1 dollar there."""
    size = len(terms.models)
    tb, price, free = np.full(size, np.nan), np.full(size, np.nan), np.zeros(size, bool)
    if table is None:
        return tb, np.zeros(size, bool)
    source = _benchmarks()
    source = source[source.cost > 0]
    for i, (model, effort) in enumerate(zip(terms.models, terms.effort)):
        if not terms.named[i]:
            continue
        rate = table.rate(model)
        paid = None if rate is None else rate["input"] + rate["output"]
        tb[i] = _measured(source, model, effort)
        if paid is not None:
            free[i] = paid == 0
            price[i] = paid * np.exp(COST_STEP * (effort - 4))
            tb[i] = tb[i] * paid / PAID_AT[model] if model in PAID_AT else np.nan
    known, good = np.isfinite(tb) & (tb > 0), np.isfinite(price) & (price > 0)
    level = None if np.any(known & good) else _usual_level(source)
    out = np.where(known | good, anchors(tb, price, level=level), np.nan)
    return np.where(free, 0.0, out), known


def _measured(source: Any, model: str, effort: int) -> float:
    """The dollars of a run of a model on the newest benchmark with it, moved to an effort. NaN with none."""
    rows = source[source.model == model]
    if not len(rows):
        return np.nan
    bench = rows.bench.astype(float)
    rows = rows[bench == bench.max()]
    efforts = np.array([LEVELS.get(str(x), 4) for x in rows.effort])
    return np.exp(np.mean(np.log(rows.cost) + COST_STEP * (effort - efforts)))


def _usual_level(source: Any) -> float:
    """The dollars of a run for each dollar of price, in the benchmarks."""
    return float(np.exp(np.mean([np.log(_measured(source, m, 4) / paid) for m, paid in sorted(PAID_AT.items())])))


def cost_head(terms: Terms, anchor: np.ndarray, measured: np.ndarray, stated: Mapping[int, float]) -> FrontierCost:
    """Today's cost head (`frontier.commands.frontier_cost`) around what a run of each key is expected to cost, with a
    component for the columns. `stated` has the variance of the log of a key's cost where a prior states it. Such a key
    has that variance alone, which no fit of the widths moves."""
    model = np.array(terms.models)
    same = (model[:, None] == model[None, :]).astype(float)
    sd = np.where(measured, .6, 1.2)
    steps = (terms.effort[:, None] >= np.arange(1, 5)).astype(float)
    size = len(model)
    components = {"level": np.full((size, size), .25), "transfer": same * np.outer(sd, sd),
                  "setting": np.eye(size) * .09, "steps": steps @ steps.T * .04}
    kernel = _kernel(terms)
    if kernel is not None:
        components["parts"] = kernel
    if not stated:
        return FrontierCost(anchor, components=components)
    at = np.isin(np.arange(size), list(stated))
    for held in components.values():
        held[at, :] = held[:, at] = 0.0
    return FrontierCost(anchor, components=components, fixed=np.diag([stated.get(i, 0.0) for i in range(size)]))
