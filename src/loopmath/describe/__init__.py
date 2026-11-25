"""Describe: what the belief holds, for a person and for a program."""

from .full import FullDescriber

ThinDescriber = FullDescriber  # the name by which the application knows it

__all__ = ["FullDescriber", "ThinDescriber"]
