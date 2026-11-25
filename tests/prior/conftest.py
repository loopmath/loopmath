"""Fixtures of the prior tests. Helpers live in prior_shell.py."""

import pytest
from prior_shell import Shell, documents


@pytest.fixture
def make_shell(tmp_path, capsys):
    return lambda **use: Shell(capsys, tmp_path, **use)


@pytest.fixture
def shell(make_shell):
    return make_shell()


@pytest.fixture
def defined(shell):
    """A shell whose log holds the small experiment."""
    shell.define()
    return shell


@pytest.fixture(scope="session")
def docs():
    """The documents of one played experiment."""
    return documents()
