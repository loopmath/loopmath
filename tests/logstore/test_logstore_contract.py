"""The store contract on `LogStore`."""

from loopmath.contracts.interfaces import Store
from loopmath.contracts.testing import StoreContract
from loopmath.logstore import LogStore


class TestLogStore(StoreContract):
    def make(self, home):
        return LogStore(home)


class TestLogStoreInMemory(StoreContract):
    def make(self, home):
        return LogStore(None)


def test_it_is_a_store():
    assert isinstance(LogStore(), Store)
