"""The fakes pass the test class of their interface."""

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
