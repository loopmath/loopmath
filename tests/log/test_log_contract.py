"""The rules of `Log` on the log in folders."""

from loopmath.contracts.testing import LogContract
from loopmath.log import FolderLog


class TestFolderLog(LogContract):
    def make(self, folders):
        return FolderLog(folders)
