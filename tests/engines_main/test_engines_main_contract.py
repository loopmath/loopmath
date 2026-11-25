"""The main belief as an engine: both parts of the contract of an engine."""

from loopmath.contracts.testing import EngineFullContract, EngineThinContract
from loopmath.engines.main import MainEngine


class TestMainEngine(EngineThinContract):
    def make(self, experiment, design, statements=(), prices=None):
        return MainEngine(experiment, design, statements, prices)


class TestMainEngineFull(EngineFullContract):
    def make(self, experiment, design, statements=(), prices=None):
        return MainEngine(experiment, design, statements, prices)
