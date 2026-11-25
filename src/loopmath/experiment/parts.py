"""The designer of candidates with parts: which names share a key, and which columns a model fits for their parts.

A column is named after what it marks, so that a reader can tell columns apart:

| Column | Name |
|---|---|
| a part with a value | `model=m2` |
| parts that always change together, fitted as one term | `prompt=v2 + tools=web` |
| a part with a value, and another one | `model=m2 & prompt=v2` |

Text that could be read as something else is written as JSON. A long value is cut, and ends with a few characters of its
digest. A row holds 1 in the columns whose parts its key has, and 0 in the others.
"""

from __future__ import annotations

import copy
import json
import math
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Iterator, Mapping, Sequence

from ..contracts import warnings
from ..contracts.canon import canonical, short
from ..contracts.experiment import Candidate, Experiment
from ..contracts.interfaces import Design

KNOWN = ("model", "effort")  # the parts with a known prior spread, by the names the contracts read them by
NEARLY = 0.95  # the correlation above which two parts nearly always change together
CUT = 60  # how long the text of a value may be
TOGETHER = "they always change together"
SAME = "they mark the same candidates"

Told = dict[str, Any]  # a warning, or what was merged and why

warnings.register("parts_nearly_together", "parts {names} nearly always change together, so their effects are hard to "
                  "tell apart", "Run a candidate in which only one of them changes.")


@dataclass(frozen=True)
class _Value:
    """A part with a value that differs from the base's. `mask` has a bit for each key that has it."""

    part: str
    label: str
    mask: int


@dataclass(frozen=True)
class _Term:
    """What is fitted as one column: one value, or several that always change together."""

    values: tuple[_Value, ...]

    @property
    def mask(self) -> int:
        return self.values[0].mask

    @property
    def name(self) -> str:
        return " + ".join(v.label for v in self.values)

    @property
    def parts(self) -> set[str]:
        return {v.part for v in self.values}


class PartsDesigner:
    """Names with identical parts share a key. A part a candidate does not mention has the base's value. A candidate
    with no parts, and an arm the experiment does not list, have a key of their own and are in no column."""

    def design(self, experiment: Experiment, observed: Sequence[str]) -> Design:
        """The design of an experiment whose runs name the observed arms."""
        base = None if experiment.base is None else experiment.candidate(experiment.base)
        resolved = {c.name: _resolved(c, base) for c in experiment.candidates}
        pools = _pools(experiment, resolved)
        keys = {n: key for key, names in pools.items() for n in names}
        keys = {n: keys[n] for n in experiment.names}
        keys.update({n: n for n in sorted(set(observed) - set(experiment.names))})
        parts = {key: resolved[names[0]] for key, names in pools.items()}

        # The base is compared with the others even when it states no part: its value of each is another one then.
        described = [k for k in pools if parts[k] or (base is not None and k == keys[base.name])]
        values = _values([parts[k] for k in described], None if base is None else parts[keys[base.name]])
        known = [p for p in dict.fromkeys(p for k in described for p in parts[k]) if p in _known(experiment)]
        terms, merged, overlap = _guard(values, known)
        crossed, same = _crossed(terms)
        columns = [(t.name, t.mask) for t in terms] + crossed
        marks = {k: [float(bool(mask >> i & 1)) for _, mask in columns] for i, k in enumerate(described)}
        pooled = [warnings.make("identical_parts", names=_and(names)) for names in pools.values() if len(names) > 1]
        return Design(
            keys=keys, listed=tuple(pools), parts=parts, columns=tuple(name for name, _ in columns),
            rows={k: tuple(marks.get(k) or [0.0] * len(columns)) for k in dict.fromkeys(keys.values())},
            merged=(*merged, *same), known_spread=tuple(known), cost_hints=_hints(experiment, keys),
            warnings=(*pooled, *overlap, *_nearly(terms, len(described))))


# Names and keys.


def _resolved(candidate: Candidate, base: Candidate | None) -> dict[str, Any]:
    """The parts of a candidate by name, with the base's value of each it does not mention. None when it states none."""
    if not candidate.parts:
        return {}
    return copy.deepcopy(dict(sorted({**(base.parts if base is not None else {}), **candidate.parts}.items())))


def _pools(experiment: Experiment, resolved: Mapping[str, Mapping[str, Any]]) -> dict[str, list[str]]:
    """The names that share a key, by that key: the first of them in the experiment's order, or the base."""
    pools: dict[str, list[str]] = {}
    for name in experiment.names:
        pools.setdefault(_text(resolved[name]) if resolved[name] else f"no parts: {name}", []).append(name)
    return {experiment.base if experiment.base in names else names[0]: names for names in pools.values()}


def _hints(experiment: Experiment, keys: Mapping[str, str]) -> dict[str, float]:
    """The cost hint of each key: the first that one of its names states."""
    out: dict[str, float] = {}
    for c in experiment.candidates:
        if c.cost_hint_usd is not None:
            out.setdefault(keys[c.name], c.cost_hint_usd)
    return out


def _known(experiment: Experiment) -> set[str]:
    """The parts whose spread a prior knows: a model, an effort, and any for which a spread is stated. The input has no
    member for one yet, so what is read is a stated prior on the quality of a part."""
    stated = (p.get("statement") or {} for p in experiment.priors if p.get("event") == "prior")
    return {*KNOWN, *(s["part"] for s in stated if s.get("about") == "quality" and s.get("part") is not None)}


# The columns.


def _values(parts: Sequence[Mapping[str, Any]], base: Mapping[str, Any] | None) -> list[_Value]:
    """Each value of a part that differs from the base's, with the keys that have it, in the order they are first met.
    With no base, each value that not all of them have."""
    met: dict[str, dict[str, tuple[Any, int]]] = {}
    for i, held in enumerate(parts):
        for part, value in held.items():
            first, mask = met.setdefault(part, {}).get(_text(value), (value, 0))
            met[part][_text(value)] = (first, mask | 1 << i)
    everyone = (1 << len(parts)) - 1
    out = []
    for part, several in met.items():
        for text, (value, mask) in several.items():
            of_base = base is not None and part in base and _text(base[part]) == text
            if not of_base and mask != everyone:
                out.append(_Value(part, f"{_shown(part)}={_shown(value)}", mask))
    return out


def _guard(values: Sequence[_Value], known: Sequence[str]) -> tuple[list[_Term], list[Told], list[Told]]:
    """The overlap guard: the terms that are fitted, what was merged, and the warnings. No run can tell apart two values
    of different parts that the same keys have. Those of parts with a known prior spread stay apart, and the priors
    split them. Each of the others goes into one term with the first."""
    same: dict[int, list[_Value]] = {}
    for value in values:
        same.setdefault(value.mask, []).append(value)
    terms: list[_Term] = []
    merged, split = [], []
    for several in same.values():
        sure, other = [v for v in several if v.part in known], [v for v in several if v.part not in known]
        one = (*sure[:1], *other)
        terms += [_Term(one), *(_Term((v,)) for v in sure[1:])]
        if len(one) > 1:
            merged.append(one)
        if len(sure) > 1:
            split.append(tuple(sure))
    said = [warnings.make(code, names=names)
            for code, groups in (("parts_merged", merged), ("parts_split_by_prior", split))
            for names in _named(groups, values)]
    return terms, [{"parts": [v.label for v in one], "why": TOGETHER} for one in merged], said


def _named(groups: Sequence[Sequence[_Value]], values: Sequence[_Value]) -> Iterator[str]:
    """Groups of values that always change together, in words. Parts of which every value is in such a group are named
    once, without their values."""
    count = Counter(v.part for v in values)
    by: dict[tuple[str, ...], list[Sequence[_Value]]] = {}
    for group in groups:
        by.setdefault(tuple(v.part for v in group), []).append(group)
    for parts, several in by.items():
        if all(count[p] == len(several) for p in parts):
            yield _and([_shown(p) for p in parts])
        else:
            yield from (_and([v.label for v in group]) for group in several)


def _crossed(terms: Sequence[_Term]) -> tuple[list[tuple[str, int]], list[Told]]:
    """The interactions, and what became one: a column for each pair of terms that some keys have both of. One that
    marks a single key is left out, since that key's own term is that interaction. One that marks what another column
    marks is that column."""
    first = {t.mask: t.name for t in reversed(terms)}
    out: list[tuple[str, int]] = []
    same: dict[int, list[str]] = {}
    for one, two in combinations([t for t in terms if t.mask.bit_count() > 1], 2):
        mask = one.mask & two.mask
        if mask.bit_count() < 2:
            continue
        name = f"{one.name} & {two.name}"
        if mask in first:
            same.setdefault(mask, []).append(name)
        else:
            first[mask] = name
            out.append((name, mask))
    return out, [{"parts": [first[mask], *names], "why": SAME} for mask, names in same.items()]


def _nearly(terms: Sequence[_Term], size: int) -> list[Told]:
    """The warnings about terms that nearly always change together. They are fitted as they are."""
    out = []
    for one, two in combinations(terms, 2):
        if one.mask != two.mask and not one.parts & two.parts and _correlation(one.mask, two.mask, size) > NEARLY:
            out.append(warnings.make("parts_nearly_together", names=_and([one.name, two.name])))
    return out


def _correlation(one: int, two: int, size: int) -> float:
    """The correlation of two columns over the keys. Some key has each, and some key does not."""
    a, b, both = one.bit_count(), two.bit_count(), (one & two).bit_count()
    return (size * both - a * b) / math.sqrt(a * (size - a) * b * (size - b))


# Words.


def _text(value: Any) -> str:
    """A value as text: the same for values that are the same JSON, such as 1 and 1.0."""
    return canonical(_whole(value))


def _whole(value: Any) -> Any:
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, Mapping):
        return {k: _whole(v) for k, v in value.items()}
    return [_whole(v) for v in value] if isinstance(value, (list, tuple)) else value


def _shown(value: Any) -> str:
    """A part or a value in the name of a column, so that two that differ have two names."""
    text = value if isinstance(value, str) and _plain(value) else _text(value)
    return text if len(text) <= CUT else f"{text[:CUT - 12]}...{short('', text, 8)}"


def _plain(text: str) -> bool:
    """Whether a text can stand in a name as it is: nobody can take it for a number, or for more than one value."""
    if not text.isprintable() or text != text.strip() or any(c in text for c in '"=&+'):
        return False
    try:
        json.loads(text)
    except ValueError:
        return True
    except RecursionError:  # many brackets
        pass
    return False


def _and(names: Sequence[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"
