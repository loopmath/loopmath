"""What the tests of the engine share: price tables, and designs with columns."""

from dataclasses import replace
from itertools import combinations

from loopmath.contracts import builders
from loopmath.contracts import prices as price_tables
from loopmath.contracts.testing import EngineThinContract

# The rates of the packaged table at e8fdd45, input and output, for three models: one with a benchmark and a price, one
# with a price alone, and one with both. A test that names them does not move with the packaged table.
RATES = {"claude-opus-4-7": (5.0, 25.0), "claude-haiku-5-5": (0.1, 0.5), "gpt-6-sol": (2.0, 10.0)}


def price_table(folder, rates=None, times=1.0):
    """A price table of some models, every rate so many times as high."""
    lines = ['as_of = "2026-11-24"']
    for model, (into, out) in (RATES if rates is None else rates).items():
        lines += [f'["{model}"]', f"input = {into * times}", "cache_read = 0.0", "cache_write = 0.0",
                  f"output = {out * times}"]
    path = folder / f"prices-{len(list(folder.iterdir()))}.toml"
    path.write_text("\n".join(lines) + "\n")
    return price_tables.load(path)


def with_columns(design, base, parts):
    """A design with a column for each value that differs from the base's, and one for each pair of them that more than
    one key has, as the designer of `experiment` makes them. `parts`, by key, name every part."""
    marks, terms = {}, {}
    for name in parts[base]:
        for value in dict.fromkeys(p[name] for p in parts.values()):
            if value != parts[base][name]:
                marks[f"{name}={value}"] = frozenset(k for k, p in parts.items() if p[name] == value)
                terms[f"{name}={value}"] = ({name: value},)
    for (one, a), (two, b) in combinations(list(marks.items()), 2):
        if len(a & b) > 1 and len(a & b) < min(len(a), len(b)):
            marks[f"{one} & {two}"], terms[f"{one} & {two}"] = a & b, terms[one] + terms[two]
    return replace(design, parts=parts, columns=tuple(marks), terms=tuple(terms.values()), known_spread=tuple(
        p for p in ("model", "effort") if p in parts[base]),
        rows={k: tuple(float(k in held) for held in marks.values()) for k in dict.fromkeys(design.keys.values())})


def planted(arms, tasks, **plan):
    """An experiment with these arms, its design, and its rows."""
    return EngineThinContract().setup_one(builders.Truth(arms, tasks), **plan)


def full(experiment, design, statements=(), prices=None):
    """The engine after `refit`, as a factory."""
    from loopmath.engines.frontier import FrontierEngine

    engine = FrontierEngine(experiment, design, statements, prices)
    engine.refit()
    return engine
