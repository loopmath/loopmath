"""The designer of candidates with parts: which names share a key, and which columns a model fits for their parts.

A column is named after what it marks, so that a reader can tell columns apart:

| Column | Name |
|---|---|
| a part with a value | `model=m2` |
| parts that always change together, fitted as one term | `prompt=v2 + tools=web` |
| the same, where the candidates without the one have the other | `prompt=v2 + not tools=web` |
| a part with a value, and another one | `model=m2 & prompt=v2` |

Text that could be read as something else is written as JSON. A long value is cut, and ends with 16 characters of its
digest, more than an id of the log has. So is a value that looks like one that was cut. A row holds 1 in the columns
whose parts its key has, and 0 in the others; with `not`, whose first part it has. Each side of such a contrast has
interactions of its own.
"""

from __future__ import annotations

import copy
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Iterator, Mapping, Sequence

from ..contracts import warnings
from ..contracts.canon import canonical, short
from ..contracts.experiment import Candidate, Experiment
from ..contracts.interfaces import Design
from ..contracts.values import is_name

MODEL, EFFORT_PART = "model", "effort"  # the parts with a known prior spread, by the names the contracts read them by
# The efforts the engine reads and their levels, as `frontier.commands.EFFORT` has them. A test holds the two together.
EFFORT = {"low": 0, "medium": 1, "high": 2, "xhigh": 3, "max": 4, "default": 2, "": 2}
NEARLY = 0.95  # the correlation above which two parts nearly always change together
CUT, DIGEST = 60, 16  # how long the text of a value may be, and how much of its digest a cut one ends with
LOOKS_CUT = re.compile(rf".{{{CUT - DIGEST - 3}}}\.\.\.[0-9a-f]{{{DIGEST}}}", re.DOTALL)
TOGETHER = "they always change together"
SAME = "they mark the same candidates"

Told = dict[str, Any]  # a warning, or what was merged and why
Column = tuple[str, int, tuple[dict[str, Any], ...]]  # its name, the keys it marks, and the terms it is the product of

warnings.register("parts_nearly_together", "parts {names} nearly always change together, so their effects are hard to "
                  "tell apart", "Run a candidate in which only one of them changes.")


@dataclass(frozen=True)
class _Value:
    """A part with a value that differs from the base's, as a candidate states it. `mask` has a bit for each key that
    has it. `known` when a prior knows how it differs from the others."""

    part: str
    value: Any
    label: str
    mask: int
    known: bool


@dataclass(frozen=True)
class _Term:
    """What is fitted as one column: one value, or several that always change together. It marks the keys that have the
    first; a value that the others have has `not` before it."""

    values: tuple[_Value, ...]

    @property
    def mask(self) -> int:
        return self.values[0].mask

    @property
    def labels(self) -> list[str]:
        return [v.label if v.mask == self.mask else f"not {v.label}" for v in self.values]

    @property
    def name(self) -> str:
        return " + ".join(self.labels)

    @property
    def parts(self) -> set[str]:
        return {v.part for v in self.values}

    @property
    def sides(self) -> list[_Term]:
        """The values that the same keys have, for each side of a contrast. One for a term that is none."""
        return [_Term(tuple(v for v in self.values if v.mask == mask))
                for mask in dict.fromkeys(v.mask for v in self.values)]

    @property
    def said(self) -> dict[str, Any]:
        """The parts and values that a key of this term has. A value with `not` is in the design's `merged` alone."""
        return copy.deepcopy({v.part: v.value for v in self.values if v.mask == self.mask})


class PartsDesigner:
    """Names with identical parts share a key. A part a candidate does not mention has the base's value. A candidate
    with no parts, and an arm the experiment does not list, have a key of their own and are in no column."""

    def design(self, experiment: Experiment, observed: Sequence[str]) -> Design:
        """The design of an experiment whose runs name the observed arms."""
        base = None if experiment.base is None else experiment.candidate(experiment.base)
        full = {c.name: resolved(c.parts, base) for c in experiment.candidates}
        pools = _pools(experiment, full)
        keys = {n: key for key, names in pools.items() for n in names}
        keys = {n: keys[n] for n in experiment.names}
        keys.update({n: n for n in sorted(set(observed) - set(experiment.names))})
        parts = {key: full[names[0]] for key, names in pools.items()}

        # The base is compared with the others even when it states no part: its value of each is another one then.
        described = [k for k in pools if parts[k] or (base is not None and k == keys[base.name])]
        stated = _stated(experiment)
        values = _values([parts[k] for k in described], None if base is None else parts[keys[base.name]], stated)
        known = [p for p in dict.fromkeys(p for k in described for p in parts[k])
                 if any(_is_known(p, parts[k][p], stated) for k in described if p in parts[k])]
        # A listed key with no parts has a bit too, which no value has. It is on no side of a contrast.
        terms, merged, overlap = _guard(values, (1 << len(pools)) - 1)
        crossed, same = _crossed(terms)
        columns = [(t.name, t.mask, (t.said,)) for t in terms] + crossed
        marks = {k: [float(bool(mask >> i & 1)) for _, mask, _ in columns] for i, k in enumerate(described)}
        pooled = [warnings.make("identical_parts", names=_and(names)) for names in pools.values() if len(names) > 1]
        return Design(
            keys=keys, listed=tuple(pools), parts=parts, columns=tuple(name for name, _, _ in columns),
            rows={k: tuple(marks.get(k) or [0.0] * len(columns)) for k in dict.fromkeys(keys.values())},
            terms=tuple(said for _, _, said in columns),
            merged=(*merged, *same), known_spread=tuple(known), cost_hints=_hints(experiment, keys),
            warnings=(*pooled, *overlap, *_nearly(terms, len(described))))


# Names and keys.


def resolved(parts: Mapping[str, Any], base: Candidate | None) -> dict[str, Any]:
    """The parts of a candidate by name, with the base's value of each it does not mention. None when it states none."""
    if not parts:
        return {}
    return copy.deepcopy(dict(sorted({**(base.parts if base is not None else {}), **parts}.items())))


def _pools(experiment: Experiment, full: Mapping[str, Mapping[str, Any]]) -> dict[str, list[str]]:
    """The names that share a key, by that key: the first of them in the experiment's order, or the base."""
    pools: dict[str, list[str]] = {}
    for name in experiment.names:
        pools.setdefault(_text(full[name]) if full[name] else f"no parts: {name}", []).append(name)
    return {experiment.base if experiment.base in names else names[0]: names for names in pools.values()}


def _hints(experiment: Experiment, keys: Mapping[str, str]) -> dict[str, float]:
    """The cost hint of each key: the first that one of its names states."""
    out: dict[str, float] = {}
    for c in experiment.candidates:
        if c.cost_hint_usd is not None:
            out.setdefault(keys[c.name], c.cost_hint_usd)
    return out


def _stated(experiment: Experiment) -> set[str]:
    """The parts for which a spread is stated: by a prior on the quality of a part, since the input has no member for
    one yet. The log takes a part that is no name beside a candidate, so each is looked at here."""
    said = (p.get("statement") or {} for p in experiment.priors if p.get("event") == "prior")
    return {s["part"] for s in said if s.get("about") == "quality" and is_name(s.get("part"))}


def _is_known(part: str, value: Any, stated: set[str]) -> bool:
    """Whether a prior knows the spread of a part with a value: a model, an effort the engine reads, and any part that
    a spread is stated for. An effort of another kind, such as a number, is none to the engine."""
    return part in stated or part == MODEL or (part == EFFORT_PART and isinstance(value, str) and value in EFFORT)


def _is_told(part: str, value: Any, stated: set[str], others: Sequence[Mapping[str, Any]]) -> bool:
    """Whether a prior knows how a part with a value differs from the parts of others. Two efforts of one level, such as
    `default` and `high`, do not differ to it."""
    if part != EFFORT_PART or part in stated or not _is_known(part, value, stated):
        return _is_known(part, value, stated)
    return any(_level(held) != EFFORT[value] for held in others)


def _level(held: Mapping[str, Any]) -> int:
    """The level of effort of some parts. The engine takes none, and one it does not read, for the usual one."""
    value = held.get(EFFORT_PART, "")
    return EFFORT[value if isinstance(value, str) and value in EFFORT else ""]


# The columns.


def _values(parts: Sequence[Mapping[str, Any]], base: Mapping[str, Any] | None, stated: set[str]) -> list[_Value]:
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
                others = [base] if base is not None else [h for i, h in enumerate(parts) if not mask >> i & 1]
                out.append(_Value(part, value, f"{_shown(part)}={_shown(value)}", mask,
                                  _is_told(part, value, stated, others)))
    return out


def _guard(values: Sequence[_Value], everyone: int) -> tuple[list[_Term], list[Told], list[Told]]:
    """The overlap guard: the terms that are fitted, what was merged, and the warnings. No run can tell apart two values
    of different parts that the same keys have, or that split the keys between them. Those with a known prior spread
    stay apart, and the priors split them. Each of the others goes into one term with the first, and with one of another
    part where there is one."""
    terms: list[_Term] = []
    merged, split = [], []
    for several in _groups(values, everyone):
        for held in _sides(several):
            sure, other = [v for v in held if v.known], [v for v in held if not v.known]
            sure.sort(key=lambda v: v.part in {o.part for o in other})
            one = _Term((*sure[:1], *other))
            terms += [one, *(_Term((v,)) for v in sure[1:])]
            if len(one.values) > 1:
                merged.append(one)
        sure = [v for v in several if v.known]
        if len({v.part for v in sure}) > 1:
            split.append(_Term(tuple(sure)))
    said = [warnings.make(code, names=names)
            for code, groups in (("parts_merged", merged), ("parts_split_by_prior", split))
            for names in _named(groups, values)]
    return terms, [{"parts": one.labels, "why": TOGETHER} for one in merged], said


def _groups(values: Sequence[_Value], everyone: int) -> list[list[_Value]]:
    """The values that always change together. With no base, the values that all the other keys have are the other side
    of the same contrast, when each side has a part that the other has not. Two values of one part are no contrast of
    two parts: they say how the values of it differ."""
    same: dict[int, list[_Value]] = {}
    for value in values:
        same.setdefault(value.mask, []).append(value)
    out: list[list[_Value]] = []
    done: set[int] = set()
    for mask, several in same.items():
        if mask in done:
            continue
        others = same.get(everyone ^ mask, [])
        here, there = {v.part for v in several}, {v.part for v in others}
        if here - there and there - here:
            done.add(everyone ^ mask)
            several = several + others
        out.append(several)
    return out


def _sides(several: Sequence[_Value]) -> list[Sequence[_Value]]:
    """The values of a group that go into terms together: all of them, or those of each side of a contrast. Each side
    has terms of its own when both have a known value, and the parts with no known spread of one are on the other too.
    Where each side has such a part that the other has not, one term must hold both."""
    sides = _Term(tuple(several)).sides
    open_ = [{v.part for v in side.values if not v.known} for side in sides]
    apart = len(sides) == 2 and all(open_) and (open_[0] <= open_[1] or open_[1] <= open_[0])
    if apart and all(any(v.known for v in side.values) for side in sides):
        return [side.values for side in sides]
    return [several]


def _named(groups: Sequence[_Term], values: Sequence[_Value]) -> Iterator[str]:
    """Groups of values that always change together, in words. Parts of which every value is in such a group are named
    once, without their values."""
    count = Counter(v.part for v in values)
    by: dict[tuple[str, ...], list[_Term]] = {}
    for group in groups:
        by.setdefault(tuple(dict.fromkeys(v.part for v in group.values)), []).append(group)
    for parts, several in by.items():
        held = Counter(v.part for group in several for v in group.values)
        if all(count[p] == held[p] for p in parts):
            yield _and([_shown(p) for p in parts])
        else:
            yield from (_and(group.labels) for group in several)


def _crossed(terms: Sequence[_Term]) -> tuple[list[Column], list[Told]]:
    """The interactions, and what became one: a column for each pair of terms, or of sides of them, that some keys have
    both of. One that marks a single key is left out, since that key's own term is that interaction. One that marks what
    another column marks, or the other side of it, is that."""
    sides = [side for term in terms for side in term.sides]
    first = {t.mask: t.name for t in (*reversed(sides), *reversed(terms))}
    out: list[Column] = []
    same: dict[int, list[str]] = {}
    for one, two in combinations([s for s in sides if s.mask.bit_count() > 1], 2):
        mask = one.mask & two.mask
        if mask.bit_count() < 2:
            continue
        name = f"{one.name} & {two.name}"
        if mask in first:
            same.setdefault(mask, []).append(name)
        else:
            first[mask] = name
            out.append((name, mask, (one.said, two.said)))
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
    if len(text) <= CUT and not LOOKS_CUT.fullmatch(text):
        return text
    return f"{text[:CUT - DIGEST - 3]}...{short('', text, DIGEST)}"


def _plain(text: str) -> bool:
    """Whether a text can stand in a name as it is: nobody can take it for a number, or for more than one value."""
    if not text.isprintable() or text != text.strip() or text.startswith("not ") or any(c in text for c in '"=&+'):
        return False
    try:
        json.loads(text)
    except ValueError:
        return True
    except RecursionError:  # many brackets
        pass
    return False


def _and(names: Sequence[str]) -> str:
    return f"{', '.join(names[:-1])} and {names[-1]}"
