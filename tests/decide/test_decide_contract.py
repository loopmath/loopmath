"""The thin policy keeps the rules of `Policy`."""

from loopmath.contracts import testing
from loopmath.decide import ThinPolicy


class TestThinPolicy(testing.PolicyContract):
    def make(self):
        return ThinPolicy()
