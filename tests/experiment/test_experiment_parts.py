"""The designer of candidates with parts: the keys, the columns, and each guard with its message."""

import copy
import itertools
import random

import pytest

from loopmath.contracts import pipeline, testing
from loopmath.contracts import experiment as experiments
from loopmath.contracts.builders import START
from loopmath.contracts.values import same_json
from loopmath.contracts.warnings import codes
from loopmath.experiment import PartsDesigner, PlainDesigner
from loopmath.experiment.parts import EFFORT
from loopmath.frontier import commands as frontier_commands


class TestPartsDesigner(testing.DesignerContract):
    def make(self):
        return PartsDesigner()


def a_line(event, ident, **more):
    return {"schema": "loopmath.log/0.1", "kind": "experiment", "event": event, "experiment": "exp-1", "id": ident,
            "at": START, **more}


def design_of(base=None, observed=(), priors=(), joined=(), **candidates):
    """The design of candidates given by their parts. `base` are the parts of a base named `old`."""
    given = [] if base is None else [{"name": "old", "base": True, "parts": base}]
    given += [{"name": name, "parts": parts} for name, parts in candidates.items()]
    lines = [a_line("candidate", f"e-c{i}", candidate=held) for i, held in enumerate(joined)]
    lines += [a_line("prior", f"e-p{i}", statement=held) for i, held in enumerate(priors)]
    found = experiments.read(experiments.from_input(testing.an_input(candidates=given)), lines)
    before = copy.deepcopy(found)
    design = PartsDesigner().design(found, observed)
    assert found == before, "an experiment is not changed"
    assert design == PartsDesigner().design(found, list(reversed(observed)))
    assert set(design.rows) == set(design.keys.values())
    assert all(len(row) == len(design.columns) and set(row) <= {0.0, 1.0} for row in design.rows.values())
    assert len(set(design.columns)) == len(design.columns)
    return design


def marks(design):
    """The keys that each column marks."""
    return {name: {k for k, row in design.rows.items() if row[i]} for i, name in enumerate(design.columns)}


def said(design, code=None):
    return [w["text"] if code is None else w["names"] for w in design.warnings if code in (None, w["code"])]


# The keys.


def test_a_part_that_is_not_mentioned_has_the_value_of_the_base():
    design = design_of({"model": "m1", "prompt": "a"}, one={"prompt": "b"}, two={"model": "m1", "prompt": "b"},
                       three={"tools": ["x"]})
    assert design.parts == {"old": {"model": "m1", "prompt": "a"}, "one": {"model": "m1", "prompt": "b"},
                            "three": {"model": "m1", "prompt": "a", "tools": ["x"]}}
    assert design.key_of("two") == "one" and design.names_of("one") == ("one", "two")
    assert marks(design) == {"prompt=b": {"one"}, 'tools=["x"]': {"three"}}


def test_names_with_identical_parts_share_a_key_and_the_warning_names_them():
    design = design_of({"m": 1}, one={"m": 2}, two={"m": 2.0}, three={"m": 2}, other={"m": True}, text={"m": "2"})
    assert design.listed == ("old", "one", "other", "text")
    assert said(design) == ["candidates one, two and three have the same parts, so their runs are pooled"]
    assert design.columns == ("m=2", "m=true", 'm="2"')


@pytest.mark.parametrize("parts", [{"m": 1}, {"m": 1, "n": {"b": [1, 2], "a": None}},
                                   {"n": {"a": None, "b": [1, 2.0]}}])
def test_a_candidate_with_the_parts_of_the_base_is_pooled_with_it(parts):
    design = design_of({"m": 1, "n": {"a": None, "b": [1, 2]}}, same=parts)
    assert design.keys == {"old": "old", "same": "old"} and design.listed == ("old",)
    assert design.columns == () and said(design, "identical_parts") == ["old and same"]


def test_the_key_of_the_base_is_its_name_wherever_it_is_listed():
    found = testing.an_experiment(candidates=[{"name": "same", "parts": {"m": 1}}, {"name": "x", "parts": {"m": 2}},
                                              {"name": "old", "base": True, "parts": {"m": 1}}])
    design = PartsDesigner().design(found, [])
    assert design.keys == {"same": "old", "x": "x", "old": "old"} and design.listed == ("old", "x")
    assert list(design.keys) == ["same", "x", "old"], "the names stay in their order"


def test_candidates_with_no_parts_have_keys_of_their_own_and_are_in_no_column():
    design = design_of({"m": 1}, box={}, crate={}, one={"m": 2})
    assert design.keys == {n: n for n in ("old", "box", "crate", "one")} and said(design) == []
    assert design.parts["box"] == {} and design.rows["box"] == design.rows["crate"] == (0.0,)


def test_an_observed_arm_that_is_not_listed_is_not_eligible():
    design = design_of({"m": 1}, ["stray", "one", "stray", "adrift"], one={"m": 2})
    assert design.keys == {n: n for n in ("old", "one", "adrift", "stray")} and design.listed == ("old", "one")
    assert design.rows["stray"] == design.rows["adrift"] == (0.0,) and "stray" not in design.parts


def test_a_candidate_that_joins_is_in_the_design():
    late = {"name": "late", "parts": {"m": 3}, "cost_hint_usd": 0.5}
    design = design_of({"m": 1}, joined=[late, {"name": "twin", "parts": {"m": 2}}], one={"m": 2})
    assert design.listed == ("old", "one", "late") and design.key_of("twin") == "one"
    assert marks(design) == {"m=2": {"one"}, "m=3": {"late"}} and design.cost_hints == {"late": 0.5}


def test_the_cost_hint_of_a_key_is_the_first_that_is_stated():
    found = testing.an_experiment(candidates=[
        {"name": "old", "base": True, "parts": {"m": 1}}, {"name": "a", "parts": {"m": 2}},
        {"name": "b", "parts": {"m": 2}, "cost_hint_usd": 0}, {"name": "c", "parts": {"m": 2}, "cost_hint_usd": 3}])
    assert PartsDesigner().design(found, []).cost_hints == {"a": 0}


def test_a_design_is_not_tied_to_its_experiment():
    found = testing.an_experiment(candidates=[{"name": "old", "base": True, "parts": {"tools": ["a", {"b": 1}]}},
                                              {"name": "new", "parts": {"m": [1]}}])
    before = copy.deepcopy(found)
    design = PartsDesigner().design(found, [])
    design.parts["new"]["tools"].append("c")
    design.parts["old"]["tools"][1]["b"] = 2
    design.parts["new"]["m"].append(2)
    assert found == before


# The columns.


def grid(models=("m0", "m1", "m2"), efforts=("low", "high"), **more):
    return {f"{m}-{e}": {"model": m, "effort": e, **more} for m, e in itertools.product(models, efforts)}


@pytest.mark.parametrize("base", [True, False])
def test_the_pin_a_plain_grid_of_models_and_efforts_has_main_effects_only(base):
    """The guard changes nothing on it and warns of nothing, so an engine's own tuned terms are all there is."""
    cells = grid(("m0", "m1", "m2", "m3"), ("low", "medium", "high"))
    design = design_of(cells.pop("m0-low"), **cells) if base else design_of(**cells)
    models, efforts = ["m1", "m2", "m3"], ["medium", "high"]
    if not base:
        models, efforts = ["m0", *models], ["low", *efforts]
    assert set(design.columns) == {*(f"model={m}" for m in models), *(f"effort={e}" for e in efforts)}
    for m in models:
        assert marks(design)[f"model={m}"] == {k for k, held in design.parts.items() if held["model"] == m}
    assert design.warnings == () and design.merged == () and design.known_spread == ("effort", "model")
    assert design.listed == tuple(design.parts) and len(design.listed) == 12


def test_three_parts_with_more_columns_than_candidates_keep_their_interactions():
    """Two of every three combinations of the values, so each pair of values is in two candidates."""
    cells = {f"c{i}{j}{k}": {"prompt": i, "tools": j, "check": k} for i, j, k in itertools.product((1, 2, 3), repeat=3)
             if (i + j + k) % 3}
    design = design_of({"prompt": 0, "tools": 0, "check": 0}, **cells)
    crossed = [c for c in design.columns if " & " in c]
    assert len(design.listed) == 19 and len(design.columns) == 36 and len(crossed) == 27
    for column in crossed:
        both = {part: int(value) for part, value in (side.split("=") for side in column.split(" & "))}
        assert marks(design)[column] == {k for k, held in design.parts.items() if both.items() <= held.items()}
        assert len(marks(design)[column]) == 2
    assert design.warnings == () and design.merged == ()


def test_an_interaction_that_marks_one_key_is_not_added():
    cells = {"a": {"m": 2}, "b": {"n": 2}, "both": {"m": 2, "n": 2}}
    assert design_of({"m": 1, "n": 1}, **cells).columns == ("m=2", "n=2")
    more = design_of({"m": 1, "n": 1, "o": 1}, **cells, third={"m": 2, "n": 2, "o": 2})
    assert marks(more)["m=2 & n=2"] == {"both", "third"} and more.columns == ("m=2", "n=2", "o=2", "m=2 & n=2")


def test_a_main_effect_that_marks_one_key_is_kept():
    assert marks(design_of({"m": 1}, one={"m": 2})) == {"m=2": {"one"}}


def test_a_key_is_one_key_whatever_its_names():
    """Two names that are pooled are one key, so an interaction that both have marks a single key."""
    design = design_of({"m": 1, "n": 1}, a={"m": 2}, b={"n": 2}, both={"m": 2, "n": 2}, twin={"m": 2, "n": 2})
    assert design.columns == ("m=2", "n=2") and design.listed == ("old", "a", "b", "both")


def test_columns_that_are_identical_become_one_and_the_design_says_which():
    """Every candidate with the tools has the new prompt, so the two together mark what the tools mark."""
    design = design_of({"p": 1, "t": 1, "o": 1}, a={"p": 2}, b={"p": 2, "t": 2}, c={"p": 2, "t": 2, "o": 2},
                       d={"o": 2}, e={"p": 2, "o": 2})
    assert marks(design) == {"p=2": {"a", "b", "c", "e"}, "t=2": {"b", "c"}, "o=2": {"c", "d", "e"},
                             "o=2 & p=2": {"c", "e"}}
    assert design.merged == ({"parts": ["t=2", "p=2 & t=2"], "why": "they mark the same candidates"},)
    assert design.warnings == ()


def test_interactions_that_are_identical_to_each_other_become_one():
    design = design_of({"p": 1, "t": 1, "o": 1}, a={"p": 2}, b={"t": 2}, c={"o": 2}, d={"p": 2, "t": 2, "o": 2, "x": 1},
                       e={"p": 2, "t": 2, "o": 2})
    assert [c for c in design.columns if "&" in c] == ["o=2 & p=2"]
    assert design.merged == ({"parts": ["o=2 & p=2", "o=2 & t=2", "p=2 & t=2"],
                              "why": "they mark the same candidates"},)


def test_with_no_base_each_value_that_varies_has_a_column():
    design = design_of(one={"m": 1, "same": "s"}, two={"m": 2, "same": "s"}, three={"m": 2, "same": "s", "n": 1},
                       box={})
    assert marks(design) == {"m=1": {"one"}, "m=2": {"two", "three"}, "n=1": {"three"}}
    assert design_of(only={"m": 1}, box={}).columns == ()


def test_a_base_with_no_parts_has_another_value_of_each_part():
    design = design_of({}, one={"m": 1}, two={"m": 1, "n": 1})
    assert marks(design) == {"m=1": {"one", "two"}, "n=1": {"two"}} and design.parts["old"] == {}
    assert design.rows["old"] == (0.0, 0.0)


def test_a_part_that_a_candidate_leaves_open_is_not_the_value_null():
    assert marks(design_of({"m": 1}, one={"n": None}, two={"m": 2})) == {"n=null": {"one"}, "m=2": {"two"}}


def test_the_names_of_columns_cannot_be_taken_for_each_other():
    texts = ["a", "a ", "a=b", "a & b", "a + b", '"a"', "1", "true", "", "\n", "x" * 70, "x" * 69 + "y", "é", "{}",
             "[" * 10 ** 5]
    values = [*texts, 1, 1.5, True, False, None, [], {}, ["a"], {"a": 1}, {"a": 1.5}, 10 ** 25]
    design = design_of({"p": "base", "p=a": "base"}, **{f"c{i}": {"p": v} for i, v in enumerate(values)},
                       **{f"d{i}": {"p=a": v} for i, v in enumerate(values)})
    assert len(design.columns) == 2 * len(values) and not any(len(c) > 130 or "\n" in c for c in design.columns)
    assert {"p=a", 'p="a=b"', 'p="1"', "p=1", "p=é", 'p=["a"]', '"p=a"=a'} <= set(design.columns)


def test_a_long_value_and_its_abbreviation_are_two_columns():
    """What a long value is shown as is a value that somebody may have, and the columns must not be one."""
    values = ["x" * 72, "y" * 60, "x" * 80 + "z", ["x" * 72], {"a": "x" * 72}, "[" + "1," * 40 + "1]",
              [1] * 60, "é" * 72, "not " + "x" * 72]
    for _ in range(3):
        values += [name.removeprefix("p=") for name in design_of({"p": "base"}, **{
            f"c{i}": {"p": v} for i, v in enumerate(values)}).columns if name.removeprefix("p=") not in values]
    design = design_of({"p": "base"}, **{f"c{i}": {"p": v} for i, v in enumerate(values)})
    assert len(design.columns) == len(values) and len({tuple(r) for r in design.rows.values()}) == len(values) + 1
    assert all(len(c) < 70 for c in design.columns)


def test_a_part_with_a_long_name_and_its_abbreviation_are_two():
    long = "x" * 72
    short = design_of({long: 1}, new={long: 2}).columns[0].removesuffix("=2")
    design = design_of({long: 1, short: 1}, new={long: 2}, other={short: 2}, both={long: 2, short: 2})
    assert len(design.columns) == 2 and len(set(design.columns)) == 2


def test_the_terms_of_every_kind_of_column():
    design = design_of({"model": "m1", "prompt": "a", "tools": "x", "n": 1}, a={"model": "m2", "n": 2.0},
                       b={"model": "m2", "prompt": "b", "tools": "y", "n": 2},
                       c={"prompt": "b", "tools": "y", "n": 2.0}, d={"model": "m2", "prompt": "b", "tools": "y"},
                       e={"model": "m2", "prompt": "b", "tools": "y", "n": 3})
    at = dict(zip(design.columns, design.terms))
    assert at["prompt=b + tools=y"] == ({"prompt": "b", "tools": "y"},) and at["model=m2"] == ({"model": "m2"},)
    assert at["model=m2 & prompt=b + tools=y"] == ({"model": "m2"}, {"prompt": "b", "tools": "y"})
    assert at["n=2"] == ({"n": 2.0},), "the value as a candidate states it"
    ask = {c: design.part_of(i) for i, c in enumerate(design.columns)}
    assert ask["model=m2"] == ("model", "m2") and ask["prompt=b + tools=y"] is None
    assert ask["model=m2 & prompt=b + tools=y"] is None


def test_the_first_thing_a_column_stands_for_is_its_term_and_the_rest_is_in_merged():
    """Of two parts that the candidates split between them, the column says the one that its keys have."""
    design = design_of(one={"p": True}, two={"q": True, "x": 1}, three={"p": True, "x": 1}, four={"q": True})
    (column,) = [c for c in design.columns if " + " in c]
    i = design.columns.index(column)
    assert design.terms[i] == ({"p": True},) and design.part_of(i) == ("p", True)
    assert design.merged[0]["parts"] == ["p=true", "not q=true"]


def test_terms_hold_for_any_candidates():
    """The rule of the contract, on the random candidates of the test below."""
    for seed in range(120):
        base, cells = drawn(seed)
        design = design_of(base, ["stray"], **cells)
        assert len(design.terms) == len(design.columns)
        for j, terms in enumerate(design.terms):
            said = [(p, v) for term in terms for p, v in term.items()]
            assert len({p for p, _ in said}) == len(said) and all(terms) and all(t for t in terms)
            for key, row in design.rows.items():
                held = design.parts.get(key) or {}
                assert row[j] == float(all(p in held and same_json(held[p], v) for p, v in said))


def test_what_a_design_says_is_not_tied_to_its_parts():
    design = design_of({"tools": ["a"]}, new={"tools": ["b", {"c": 1}]})
    design.parts["new"]["tools"].append("d")
    assert design.terms == (({"tools": ["b", {"c": 1}]},),)


# The overlap guard.


def test_parts_that_always_change_together_are_merged():
    design = design_of({"prompt": "v1", "tools": "none"}, new={"prompt": "v2", "tools": "web"}, other={"check": "on"})
    assert marks(design) == {"prompt=v2 + tools=web": {"new"}, "check=on": {"other"}}
    assert design.merged == ({"parts": ["prompt=v2", "tools=web"], "why": "they always change together"},)
    assert said(design) == ["parts prompt and tools always change together, so they are fitted as one term"]
    assert design.warnings[0]["hint"] == "Run a candidate in which only one of them changes."


def test_parts_with_several_values_that_always_change_together_are_named_once():
    design = design_of({"p": 1, "t": 1}, a={"p": 2, "t": 2}, b={"p": 3, "t": 3}, c={"p": 4, "t": 4})
    assert design.columns == ("p=2 + t=2", "p=3 + t=3", "p=4 + t=4")
    assert said(design, "parts_merged") == ["p and t"] and len(design.merged) == 3


def test_where_only_some_values_change_together_those_are_named():
    design = design_of({"p": 1, "t": 1}, a={"p": 2, "t": 2}, b={"p": 3})
    assert marks(design) == {"p=2 + t=2": {"a"}, "p=3": {"b"}}
    assert said(design, "parts_merged") == ["p=2 and t=2"]


def test_two_parts_with_a_known_spread_are_both_kept():
    design = design_of({"model": "m1", "effort": "low"}, new={"model": "m2", "effort": "high"})
    assert marks(design) == {"model=m2": {"new"}, "effort=high": {"new"}} and design.merged == ()
    assert said(design) == ["parts effort and model always change together and are told apart only by their priors"]
    assert design.known_spread == ("effort", "model")


def test_one_part_with_a_known_spread_and_one_without_are_merged():
    design = design_of({"agent": "a", "model": "m1"}, new={"agent": "b", "model": "m2"})
    assert design.columns == ("model=m2 + agent=b",), "the part with the known spread comes first"
    assert said(design, "parts_merged") == ["model and agent"] and said(design, "parts_split_by_prior") == []


def test_three_parts_of_which_two_have_a_known_spread():
    design = design_of({"model": "m1", "prompt": "a", "effort": "low"},
                       new={"model": "m2", "prompt": "b", "effort": "high"})
    assert design.columns == ("effort=high + prompt=b", "model=m2")
    assert said(design, "parts_merged") == ["effort and prompt"]
    assert said(design, "parts_split_by_prior") == ["effort and model"]


def test_three_parts_that_always_change_together():
    design = design_of({"a": 1, "b": 1, "c": 1}, new={"a": 2, "b": 2, "c": 2}, more={"d": 2})
    assert design.columns == ("a=2 + b=2 + c=2", "d=2") and said(design, "parts_merged") == ["a, b and c"]


STATED = {"about": "quality", "part": "prompt", "value": 0, "sd": 0.05}


@pytest.mark.parametrize("more, known", [
    ([STATED], True), ([{**STATED, "part": "other"}], False), ([{**STATED, "about": "cost"}], False),
    ([{"about": "quality", "candidate": "new", "value": 0, "sd": 0.05}], False), ([], False)])
def test_a_part_for_which_a_spread_is_stated_has_a_known_spread(more, known):
    design = design_of({"model": "m1", "prompt": "a"}, priors=more, new={"model": "m2", "prompt": "b"})
    assert design.known_spread == (("model", "prompt") if known else ("model",))
    assert said(design, "parts_split_by_prior") == (["model and prompt"] if known else [])
    assert said(design, "parts_merged") == ([] if known else ["model and prompt"])
    assert design.columns == (("model=m2", "prompt=b") if known else ("model=m2 + prompt=b",))


def test_a_stated_spread_that_is_removed_is_not_known():
    doc = experiments.from_input(testing.an_input(candidates=[{"name": "old", "base": True},
                                                              {"name": "x", "parts": {"prompt": 1}}]))
    stated, gone = a_line("prior", "e-1", statement=STATED), a_line("prior_remove", "e-2", target="e-1")
    for lines, known in (([stated], ("prompt",)), ([stated, gone], ())):
        assert PartsDesigner().design(experiments.read(doc, lines), []).known_spread == known


@pytest.mark.parametrize("bad", [[], {}, True, 3, ["prompt"], "", "a\nb", "x" * 300, None])
def test_a_stated_part_that_is_no_name_is_left_alone(bad):
    """The log takes a prior that names a candidate and a part of another kind, so the part is not checked there."""
    held = {"about": "quality", "candidate": "new", "part": bad, "value": 0, "sd": 0.1}
    design = design_of({"model": "m1", "prompt": "a"}, priors=[held], new={"model": "m2", "prompt": "b"})
    assert design.known_spread == ("model",) and said(design, "parts_merged") == ["model and prompt"]


def test_a_stated_part_that_is_no_name_leaves_show_and_next_working(shell):
    shell.define(testing.an_input())
    held = {"about": "quality", "candidate": "new", "part": [], "value": 0, "sd": 0.1}
    assert shell.app.log.append([a_line("prior", "e-p0", statement=held)]).ok
    shell.json("experiment", "show", "exp-1")
    shell.json("next", "--experiment", "exp-1")


@pytest.mark.parametrize("one, two, known", [
    ("low", "high", True), ("medium", "default", True), ("", "max", True), (False, True, False), (0, 1, False),
    ("low", "turbo", False), ("turbo", "low", True), (None, "low", True), (["low"], ["high"], False),
    ("low", None, False), ("LOW", "HIGH", False)])
def test_an_effort_is_known_to_the_prior_when_the_engine_reads_its_value(one, two, known):
    """A value that is not one of the engine's table is no level of effort there, whatever it looks like."""
    design = design_of({"model": "m1", "effort": one}, new={"model": "m2", "effort": two})
    if known:
        assert len(design.columns) == 2 and said(design, "parts_split_by_prior") == ["effort and model"]
        assert design.merged == () and design.known_spread == ("effort", "model")
    else:
        assert len(design.columns) == 1 and said(design, "parts_merged") == ["model and effort"]
        assert design.merged[0]["why"] == "they always change together" and said(design, "parts_split_by_prior") == []
        assert ("effort" in design.known_spread) == (isinstance(one, str) and one in EFFORT), "a level that is read"


def test_efforts_the_engine_reads_and_one_it_does_not():
    design = design_of({"model": "m1", "effort": "low"}, a={"effort": "high"}, b={"model": "m2", "effort": "turbo"})
    assert marks(design) == {"effort=high": {"a"}, "model=m2 + effort=turbo": {"b"}}
    assert design.known_spread == ("effort", "model")


def test_two_parts_that_are_never_both_are_one_contrast():
    """Without a base, a column for `p=true` and one for `q=true` in the others are one contrast told twice."""
    a, b = ({"batch": i, part: True} for i, part in ((1, "p"), (1, "q")))
    c, d = ({"batch": i, part: True} for i, part in ((2, "p"), (2, "q")))
    design = design_of(one=a, two=b, three=c, four=d)
    contrast, = (n for n in design.columns if "p" in n or "q" in n)
    assert contrast == "p=true + not q=true" and marks(design)[contrast] == {"one", "three"}
    assert design.merged == ({"parts": ["p=true", "not q=true"], "why": "they always change together"},)
    assert said(design, "parts_merged") == ["p and q"]


def test_two_parts_that_are_never_both_and_have_a_known_spread_stay_apart():
    design = design_of(priors=[STATED], a={"model": "m", "x": 1}, b={"prompt": "v", "x": 1}, c={"model": "m", "x": 2},
                       d={"prompt": "v", "x": 2})
    assert {"model=m", "prompt=v"} <= set(design.columns) and design.merged == ()
    assert said(design, "parts_split_by_prior") == ["model and prompt"]


def test_the_two_values_of_one_part_are_no_contrast_of_two_parts():
    assert set(design_of(one={"p": 1}, two={"p": 2}).columns) == {"p=1", "p=2"}
    design = design_of(one={"p": 1}, two={"p": 2, "q": 1})
    assert design.columns == ("p=1", "p=2 + q=1") and said(design, "parts_merged") == ["p=2 and q=1"]


def test_a_listed_candidate_with_no_parts_keeps_two_parts_apart():
    """It has neither of them, so from one of the others only one of them changes."""
    apart = design_of(one={"p": True}, two={"q": True}, three={})
    assert marks(apart) == {"p=true": {"one"}, "q=true": {"two"}} and apart.merged == ()
    assert said(apart) == []
    assert design_of(one={"p": True}, two={"q": True}).columns == ("p=true + not q=true",), "all listed have one"


def test_a_base_with_no_parts_keeps_two_parts_apart():
    assert design_of({}, one={"p": True}, two={"q": True}).columns == ("p=true", "q=true")


def test_the_order_of_the_candidates_does_not_decide_which_interactions_there_are():
    cells = {f"{part}{x}{b}": {part: True, "x": x, "batch": b} for part in "pq" for x in (1, 2) for b in (1, 2)}
    one, two = design_of(**cells), design_of(**dict(reversed(cells.items())))
    crossed = [{frozenset(m) for c, m in marks(d).items() if " & " in c} for d in (one, two)]
    assert crossed[0] == crossed[1] and len(one.columns) == len(two.columns)
    assert crossed[0] >= {frozenset(m) for m in ({"p11", "p12"}, {"q11", "q12"}, {"p21", "p22"}, {"q12", "q22"})}
    assert len(crossed[0]) == 12 and all(len(set(map(frozenset, marks(d).values()))) == len(d.columns)
                                         for d in (one, two))
    names = marks(one)
    assert names["p=true & x=1"] == {"p11", "p12"} and names["q=true & x=1"] == {"q11", "q12"}
    at = dict(zip(one.columns, one.terms))
    assert at["q=true & x=1"] == ({"q": True}, {"x": 1}) and at["p=true & x=1"] == ({"p": True}, {"x": 1})


def test_an_interaction_that_marks_the_other_side_of_a_contrast_is_that_contrast():
    """`x=1` is on every candidate with q, so `q` and `x=1` together mark what `q` marks."""
    design = design_of(one={"p": 1, "x": 1}, two={"p": 1, "x": 2}, three={"q": 1, "x": 1},
                       four={"q": 1, "x": 1, "y": 1})
    assert "p=1 + not q=1" in design.columns and not any(c == "q=1 & x=1" for c in design.columns)
    assert {"parts": ["q=1", "q=1 & x=1"], "why": "they mark the same candidates"} in design.merged


@pytest.mark.parametrize("one, two, known", [
    ("default", "", False), ("high", "default", False), ("", "high", False), ("medium", "default", True),
    ("medium", "high", True), ("low", "high", True), ("default", "low", True),
    ("turbo", "default", False), ("turbo", "medium", True), (None, "high", False), (None, "low", True)])
def test_efforts_of_one_level_are_not_split_by_the_prior(one, two, known):
    """What the prior knows of a difference is that of the levels, and two spellings of one level differ by none."""
    held = {"model": "m1"} if one is None else {"model": "m1", "effort": one}
    design = design_of(held, new={"model": "m2", "effort": two})
    if known:
        both = "effort and model" if one is not None else "model and effort"
        assert said(design, "parts_split_by_prior") == [both] and len(design.columns) == 2
    else:
        assert said(design, "parts_split_by_prior") == [] and len(design.columns) == 1
        assert said(design, "parts_merged") == ["model and effort"]
        assert design.merged[0]["why"] == "they always change together"


def test_the_levels_of_efforts_with_no_base_are_those_of_the_other_keys():
    kept = design_of(a={"model": "m1", "effort": "low"}, b={"model": "m2", "effort": "high"})
    assert said(kept, "parts_split_by_prior") == ["effort and model"]
    same = design_of(a={"model": "m1", "effort": "high"}, b={"model": "m2", "effort": "default"})
    assert said(same, "parts_split_by_prior") == [] and said(same, "parts_merged") == ["model and effort"]


def test_the_level_of_an_effort_is_compared_with_that_of_the_base():
    """The column of an effort says how it differs from the base's, whatever the others have."""
    design = design_of({"model": "m1", "effort": "default"}, a={"model": "m2", "effort": "high"}, b={"effort": "low"})
    assert design.columns == ("model=m2 + effort=high", "effort=low")
    assert said(design, "parts_split_by_prior") == []
    assert said(design, "parts_merged") == ["model=m2 and effort=high"]


def test_an_effort_whose_spread_is_stated_is_known_at_any_level():
    prior = {"about": "quality", "part": "effort", "candidate": "new", "value": 0, "sd": 0.1}
    design = design_of({"model": "m1", "effort": "default"}, new={"model": "m2", "effort": "high"}, priors=[prior])
    assert said(design, "parts_split_by_prior") == ["effort and model"] and len(design.columns) == 2


def test_the_levels_of_an_effort_are_those_of_the_engine():
    assert EFFORT == frontier_commands.EFFORT


def test_a_shared_part_does_not_hide_an_overlap_of_two_known_parts():
    cells = {f"a{i}": {"model": "m", "setting": "left", "batch": i} for i in (1, 2)}
    cells |= {f"b{i}": {"effort": "low", "setting": "right", "batch": i} for i in (1, 2)}
    design = design_of(**cells)
    assert said(design, "parts_split_by_prior") == ["model and effort"]
    assert said(design, "parts_merged") == ["model=m and setting=left", "effort=low and setting=right"]
    assert {c for c in design.columns if " & " not in c} == {
        "model=m + setting=left", "effort=low + setting=right", "batch=1", "batch=2"}
    other = design_of(**dict(reversed(cells.items())))
    assert said(other, "parts_split_by_prior") == ["effort and model"]
    assert {c for c in other.columns if " & " not in c} == {c for c in design.columns if " & " not in c}


def test_a_shared_part_stays_on_both_sides_beside_more_parts():
    """Each side has a known part that holds its value of `s`. An unknown part on one side only goes with its side."""
    cells = {"one": {"model": "m", "s": "left"}, "two": {"effort": "low", "s": "right", "q": 1}}
    cells |= {k + "x": {**v, "x": 1} for k, v in cells.items()}
    for several in (cells, dict(reversed(cells.items()))):
        design = design_of(**several)
        assert {frozenset(c.split(" + ")) for c in design.columns if " & " not in c and "x" not in c} == {
            frozenset(("model=m", "s=left")), frozenset(("effort=low", "s=right", "q=1"))}
        assert len(said(design, "parts_split_by_prior")) == 1


def test_unknown_parts_on_two_sides_are_one_contrast_whatever_is_known():
    """`p` and `q` are each on one side, and no prior knows them, so one term holds both."""
    cells = {"one": {"model": "m", "p": 1, "s": "left"}, "two": {"effort": "low", "q": 1, "s": "right"}}
    cells |= {k + "x": {**v, "x": 1} for k, v in cells.items()}
    design = design_of(**cells)
    assert [c for c in design.columns if "p=1" in c] == ["model=m + p=1 + s=left + not s=right + not q=1"]
    assert "effort=low" in design.columns and said(design, "parts_split_by_prior") == ["model and effort"]


def test_a_shared_part_is_in_one_contrast_when_one_side_has_no_known_part():
    cells = {"one": {"model": "m", "s": "left"}, "two": {"q": 1, "s": "right"}}
    cells |= {k + "x": {**v, "x": 1} for k, v in cells.items()}
    design = design_of(**cells)
    assert design.columns == ("model=m + s=left + not s=right + not q=1", "x=1")
    assert said(design, "parts_split_by_prior") == []


def test_a_shared_part_does_not_hide_an_overlap_of_two_unknown_parts():
    design = design_of(one={"p": 1, "s": "left"}, two={"q": 1, "s": "right"}, three={"p": 1, "s": "left", "x": 1},
                       four={"q": 1, "s": "right", "x": 1})
    assert design.columns == ("p=1 + s=left + not s=right + not q=1", "x=1")
    assert said(design, "parts_merged") == ["p, s and q"]


def test_the_two_values_of_a_known_part_are_not_split_by_the_prior():
    """They are one part, so there is nothing to tell apart, whatever else is on the two sides."""
    cells = {"one": {"model": "m1", "p": 1}, "two": {"model": "m2", "q": 1}}
    cells |= {k + "x": {**v, "x": 1} for k, v in cells.items()}
    design = design_of(**cells)
    assert said(design, "parts_split_by_prior") == []
    assert said(design, "parts_merged") == ["model=m1, p=1 and not q=1"]
    assert design.columns[:2] == ("model=m1 + p=1 + not q=1", "model=m2")


def test_parts_that_both_sides_have_are_values_of_those_parts():
    """Both parts are on both sides, so the two terms say how their values differ, as for one part."""
    design = design_of(one={"a": 1, "b": 1}, two={"a": 2, "b": 2}, three={"a": 1, "b": 1, "x": 1},
                       four={"a": 2, "b": 2, "x": 1})
    assert design.columns[:2] == ("a=1 + b=1", "a=2 + b=2") and said(design, "parts_merged") == ["a and b"]


def test_a_value_the_prior_does_not_read_goes_with_another_part():
    """An effort of another kind is not merged with an effort, which is the same part."""
    cells = {"one": {"model": "m", "effort": "low"}, "two": {"effort": 3, "q": 1}}
    cells |= {k + "x": {**v, "x": 1} for k, v in cells.items()}
    design = design_of(**cells, priors=[{"about": "quality", "part": "q", "candidate": "two", "value": 0, "sd": 0.1}])
    assert {c for c in design.columns if " & " not in c and "x" not in c} == {
        "model=m + not effort=3", "effort=low", "q=1"}
    assert said(design, "parts_split_by_prior") == ["effort=low, model=m and not q=1"]


def test_three_parts_of_which_two_are_never_with_the_third():
    design = design_of(one={"p": 1, "r": 1}, two={"q": 1}, three={"p": 1, "r": 1, "x": 1}, four={"q": 1, "x": 1})
    assert design.columns == ("p=1 + r=1 + not q=1", "x=1") and said(design, "parts_merged") == ["p, r and q"]
    assert marks(design) == {"p=1 + r=1 + not q=1": {"one", "three"}, "x=1": {"three", "four"}}


def test_a_contrast_is_told_from_a_part_whose_name_looks_like_one():
    design = design_of(one={"p": 1, "not q": 1}, two={"q": 1}, three={"p": 1, "not q": 1}, four={"q": 1})
    assert design.columns == ('"not q"=1 + p=1 + not q=1',)


def test_an_interaction_of_parts_that_were_merged_is_one_column():
    design = design_of({"p": 1, "t": 1, "m": 1}, a={"p": 2, "t": 2}, b={"p": 2, "t": 2, "m": 2}, c={"m": 2},
                       d={"p": 2, "t": 2, "m": 2, "x": 1})
    assert [c for c in design.columns if "&" in c] == ["m=2 & p=2 + t=2"]
    assert design.merged == ({"parts": ["p=2", "t=2"], "why": "they always change together"},)


def test_a_candidate_that_joins_can_end_an_overlap():
    late = {"name": "late", "parts": {"p": 2}}
    overlap = design_of({"p": 1, "t": 1}, new={"p": 2, "t": 2})
    ended = design_of({"p": 1, "t": 1}, joined=[late], new={"p": 2, "t": 2})
    assert said(overlap, "parts_merged") == ["p and t"] and said(ended) == []
    assert marks(ended) == {"p=2": {"new", "late"}, "t=2": {"new"}}


def nearly(size):
    """As many candidates with both of two parts as without any, and one more with the first alone. A third part tells
    them apart."""
    with_both = {f"a{i}": {"p": 2, "t": 2, "i": i} for i in range(1, size)}
    with_none = {f"b{i}": {"i": i} for i in range(1, size)}
    return design_of({"p": 1, "t": 1, "i": 0}, **with_both, **with_none, one={"p": 2, "i": 0})


def test_parts_that_nearly_always_change_together_get_a_warning_only():
    far, near = nearly(15), nearly(25)
    assert said(far) == []
    assert said(near) == ["parts p=2 and t=2 nearly always change together, so their effects are hard to tell apart"]
    assert near.warnings[0]["code"] == "parts_nearly_together" and "parts_nearly_together" in codes()
    assert {"p=2", "t=2"} <= set(near.columns)
    assert not any(m["why"] == "they always change together" for m in near.merged)


def test_values_that_never_come_together_are_no_overlap():
    cells = {f"a{i}": {"p": 2, "i": i} for i in range(30)} | {f"b{i}": {"t": 2, "i": i} for i in range(30)}
    assert said(design_of({"p": 1, "t": 1, "i": -1}, **cells)) == []


# In an application.


def test_the_warnings_reach_next_and_describe(make_shell):
    shell = make_shell(designer=PartsDesigner)
    shell.define(testing.an_input(candidates=[
        {"name": "old", "base": True, "parts": {"model": "m1", "effort": "low", "prompt": "a"}},
        {"name": "new", "parts": {"model": "m2", "effort": "high"}},
        {"name": "twin", "parts": {"model": "m2", "effort": "high"}},
        {"name": "other", "parts": {"prompt": "b", "tools": "web"}}]))
    wanted = {"identical_parts", "parts_merged", "parts_split_by_prior"}
    for command in ("next", "describe"):
        assert wanted <= {w["code"] for w in shell.json(command, "--experiment", "exp-1")["warnings"]}


def test_runs_of_two_names_with_identical_parts_are_pooled(make_shell):
    shell = make_shell(designer=PartsDesigner)
    shell.define(testing.an_input(candidates=[{"name": "old", "base": True, "parts": {"m": 1}},
                                              {"name": "new", "parts": {"m": 2}}, {"name": "twin", "parts": {"m": 2}}]))
    rows = [testing.a_row(f"r-{arm}", experiment="exp-1", arm=arm, pair="t1#1")
            for arm in ("old", "new", "twin", "box")]
    assert shell.app.log.append(rows + [testing.a_score(f"s-{r['arm']}", r["id"]) for r in rows]).ok
    seen = pipeline.look(shell.app, "exp-1")
    assert seen.engine.keys == ["old", "new", "box"] and seen.design.listed == ("old", "new")
    assert seen.engine.support("new")["own_runs"] == 2


def test_with_no_parts_it_gives_what_the_plain_designer_gives():
    found = testing.an_experiment(candidates=[{"name": "old", "base": True}, {"name": "new", "cost_hint_usd": 1}])
    one, two = (made().design(found, ["stray"]) for made in (PartsDesigner, PlainDesigner))
    assert one == two


def test_the_order_of_the_members_of_an_object_changes_nothing():
    late = {"name": "late", "parts": {"z": 1, "p": 2, "t": 2, "a": {"x": 1, "y": 2}}}
    turned = {"name": "late", "parts": {"a": {"y": 2, "x": 1}, "t": 2, "p": 2, "z": 1}}
    one, two = (design_of({"p": 1, "t": 1}, joined=[held], new={"t": 2, "p": 2}) for held in (late, turned))
    assert one == two and one.columns == ("p=2 + t=2", 'a={"x":1,"y":2} + z=1')


def drawn(seed):
    """The parts of a base, or None for no base, and those of the other candidates, drawn at random."""
    rng = random.Random(seed)
    names = ["model", "effort", "p", "q", "r"][:rng.randint(1, 5)]

    def value(name, size=2):
        return rng.choice(["low", "high", "turbo", "default"][:size + 1]) if name == "effort" else rng.randrange(size)

    base = {n: value(n) for n in names if rng.random() < 0.8} if rng.random() < 0.5 else None
    cells = {f"c{i}": {n: value(n, rng.choice([2, 3])) for n in names if rng.random() < 0.7}
             for i in range(rng.randint(1, 25) if seed % 2 else rng.randint(2, 5))}
    return base, cells


@pytest.mark.parametrize("seed", range(120))
def test_what_holds_for_any_candidates(seed):
    """Against the rules written out, on candidates drawn at random: which names share a key, which values are one
    column or stay apart, that each pair of terms that some keys have both of has one, and that nothing else has one."""
    base, cells = drawn(seed)
    design = design_of(base, ["stray"], **cells)
    given = {**({} if base is None else {"old": base}), **cells}
    full = {n: {**(base or {}), **held} if held else {} for n, held in given.items()}
    for one, two in itertools.combinations(given, 2):
        assert (design.key_of(one) == design.key_of(two)) == (full[one] == full[two] != {})
    assert all(design.parts[design.key_of(n)] == held for n, held in full.items())

    described = [k for k in design.listed if full[k] or k == design.keys.get("old")]
    everyone, listed = frozenset(described), frozenset(design.listed)
    mains = {}  # by part and value, the keys that have it
    for p, v in {(p, v) for k in described for p, v in full[k].items()}:
        marked = frozenset(k for k in described if full[k].get(p, "none") == v)
        if (base is None or base.get(p, "none") != v) and marked != everyone:
            mains[p, v] = marked
    same = {}
    for which, marked in mains.items():
        same.setdefault(marked, set()).add(which)
    groups, done = [], set()
    for marked, several in same.items():
        others = same.get(listed - marked, set())
        if marked in done:
            continue
        here, there = {p for p, _ in several}, {p for p, _ in others}
        if here - there and there - here:
            done.add(listed - marked)
            several = several | others
        groups.append(several)

    def told(part, value):  # whether a prior knows how it differs from the base, or from the keys that have another
        others = [full["old"]] if base is not None else [full[k] for k in everyone - mains[part, value]]
        levels = {EFFORT.get(held.get("effort"), EFFORT["default"]) for held in others}
        return part == "model" or (part == "effort" and value in EFFORT and levels != {EFFORT[value]})

    found = marks(design)
    main_columns = {c: frozenset(m) for c, m in found.items() if " & " not in c}
    crossed = {c: frozenset(m) for c, m in found.items() if " & " in c}
    merges = splits = 0
    for several in groups:
        sure = [w for w in several if told(*w)]
        masks = {mains[w] for w in several}
        columns = [m for m in main_columns.values() if m in masks]
        assert sorted(map(sorted, columns)) == sorted(map(sorted, [mains[w] for w in sure])) if sure else \
            len(columns) == 1, "one column, or one for each that a prior knows"
        sides = [[w for w in several if mains[w] == m] for m in masks]
        unknown = [{p for p, v in side if (p, v) not in sure} for side in sides]
        if len(sides) == 2 and all(unknown) and all(set(side) & set(sure) for side in sides) and (
                unknown[0] <= unknown[1] or unknown[1] <= unknown[0]):
            merges += 2  # each side keeps its own
        else:
            merges += len(several) > len(sure) and len(several) > max(len(sure), 1) if sure else len(several) > 1
        splits += len({p for p, _ in sure}) > 1
    of_groups = [[m for m in main_columns.values() if m in {mains[w] for w in g}] for g in groups]
    assert sum(map(len, of_groups)) == len(main_columns), "and nothing else has a column"
    pairs = {a & b for a, b in itertools.combinations(same, 2) if len(a & b) > 1}
    assert set(crossed.values()) == pairs - set(same), "for each side of a contrast, whatever the order"
    assert len(set(crossed.values())) == len(crossed), "an interaction that marks what another marks is that one"

    warned = {w["code"] for w in design.warnings}
    assert ("parts_merged" in warned) == bool(merges) and ("parts_split_by_prior" in warned) == bool(splits)
    assert sum(m["why"] == "they always change together" for m in design.merged) == merges
    assert len({frozenset(design.names_of(k)) for k in design.listed}) == len(design.listed)
    assert ("identical_parts" in warned) == (len(design.listed) < len(given))


def test_the_random_candidates_reach_what_they_are_for():
    """The draws above hold both kinds of group, or the test above would hold nothing of them."""
    reached = set()
    for seed in range(120):
        base, cells = drawn(seed)
        design = design_of(base, ["stray"], **cells)
        reached |= {w["code"] for w in design.warnings} | {"not" for c in design.columns if "not " in c}
        reached |= {"cross" for c in design.columns if " & " in c}
    assert reached >= {"identical_parts", "parts_merged", "parts_split_by_prior", "not", "cross"}
