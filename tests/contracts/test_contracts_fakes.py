"""The fakes pass the test class of their interface."""

import pytest

from loopmath.contracts import fakes, testing


class TestFakeLog(testing.LogContract):
    def make(self, folders):
        return fakes.FakeLog(folders)

    def put_raw(self, folder, name, data):
        fakes.FakeLog([folder]).files[name] = data

    def get_raw(self, folder):
        return dict(fakes.FakeLog([folder]).files)


class TestFakeStore(testing.StoreContract):
    def make(self, home):
        return fakes.FakeStore(home)


class TestFakeScorer(testing.ScorerContract):
    def make(self):
        return fakes.FakeScorer()


class TestFakeDesigner(testing.DesignerContract):
    pools_identical_parts = False

    def make(self):
        return fakes.FakeDesigner()


class TestFakeEngine(testing.EngineFullContract):
    def make(self, experiment, design, statements=(), prices=None):
        return fakes.FakeEngine(experiment, design, statements, prices)


class TestFakeLiveBelief(testing.LiveBeliefContract):
    def make(self):
        runs = [{"task": "t1", "config": c, "accepted": i % 3 > 0, "usd": 1.0} for c in ("a", "b") for i in range(6)]
        return fakes.FakeLiveBelief(runs)

    def question(self):
        from loopmath.types import Configuration, Task

        return Task(id="t1", type="bugfix", repo="r"), [Configuration(id=c, workflow=None, settings={}) for c in "ab"]


class TestFakePolicy(testing.PolicyContract):
    def make(self):
        return fakes.FakePolicy()


class TestFakeDescriber(testing.DescriberContract):
    def make(self):
        return fakes.FakeDescriber()


class TestFakeGenerator(testing.GeneratorContract):
    def make(self):
        return fakes.FakeGenerator()


class TestFakePriorSource(testing.PriorSourceContract):
    def make(self, log):
        return fakes.FakePriorSource(log)


class TestFakePluginHost(testing.PluginHostContract):
    def make(self):
        return fakes.FakePluginHost()


def test_parts_are_compared_as_json():
    found = testing.an_experiment(candidates=[{"name": "old", "base": True, "parts": {"n": 1}},
                                              {"name": "new", "parts": {"n": True}}])
    made = fakes.FakeGenerator().propose(found, {}, {"parts": {"n": [1.0, True, 2]}})
    assert [c.parts for c in made] == [{"n": 2}]
    design = fakes.FakeDesigner().design(found, [])
    assert fakes.FakeEngine(found, design).support("old")["part_runs"] == 0


class _OneColumnEach:
    """A designer for the test below: a column for each value of a part that the first candidate does not have, and one
    more for the first two of them together. `shift` makes it say each column is for the next one's parts."""

    def __init__(self, shift=0):
        self.shift = shift

    def design(self, experiment, observed):
        from loopmath.contracts.canon import canonical
        from loopmath.contracts.interfaces import Design

        held = {c.name: dict(c.parts) for c in experiment.candidates}
        first = next(iter(held.values()))
        said = {canonical([part, value]): {part: value} for parts in held.values() for part, value in parts.items()
                if part not in first or canonical(first[part]) != canonical(value)}
        terms = [(term,) for term in said.values()]
        both = [t[0] for t in terms[:2] if len({part for t in terms[:2] for part in t[0]}) == 2]
        terms += [tuple(both)] if len(both) == 2 else []

        def marks(parts, column):
            return float(all(part in parts and canonical(parts[part]) == canonical(value)
                             for term in column for part, value in term.items()))

        names = [*held, *observed]
        return Design(keys={n: n for n in names}, listed=tuple(held), parts={n: p for n, p in held.items() if p},
                      columns=tuple(f"column {j}" for j in range(len(terms))),
                      rows={n: tuple(marks(held.get(n) or {}, column) for column in terms) for n in names},
                      terms=tuple(terms[self.shift:] + terms[:self.shift]))


def test_the_rule_on_terms_holds_a_designer_with_columns_to_what_they_mark():
    class Good(testing.DesignerContract):
        def make(self):
            return _OneColumnEach()

    class Shifted(Good):
        def make(self):
            return _OneColumnEach(shift=1)

    found = Good().make().design(Good().grids()[0], [])
    assert [found.part_of(j) for j in range(len(found.columns))] == [("prompt", "b"), ("model", "m2"), None]
    Good().test_terms_say_what_each_column_marks()
    with pytest.raises(AssertionError):
        Shifted().test_terms_say_what_each_column_marks()


def test_the_part_a_column_alone_is_for():
    from loopmath.contracts.interfaces import Design

    design = Design(keys={}, listed=(), columns=("a", "b", "c"),
                    terms=(({"model": "m2"},), ({"prompt": "v2", "tools": "web"},), ({"model": "m2"}, {"prompt": "v2"})))
    assert [design.part_of(j) for j in range(3)] == [("model", "m2"), None, None]
    assert Design(keys={}, listed=(), columns=("a",)).part_of(0) is None  # made by hand, with no terms
