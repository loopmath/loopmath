"""The thin policy keeps the rules of `Policy`."""

from decide_ways import fake_app

from loopmath.contracts import testing
from loopmath.decide import ThinPolicy


class TestThinPolicy(testing.PolicyContract):
    def make(self):
        return ThinPolicy()

    def app(self, **use):
        return fake_app(self.make, **use)
