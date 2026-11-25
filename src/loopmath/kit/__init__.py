"""The dry test kit: a made up customer who works with loopmath through its commands alone.

A scenario is data: a planted truth, the experiment, what the customer does, which faults happen, and what must hold. One
module of `kit/scenarios/` holds one, as `SCENARIO`. `run` plays one and says what did not hold.
"""

from __future__ import annotations

import importlib
import pkgutil

from .runner import Result, run
from .scenario import Scenario

__all__ = ["Result", "Scenario", "load", "names", "run"]


def names() -> list[str]:
    """The scenarios that are there."""
    package = importlib.import_module(f"{__name__}.scenarios")
    return sorted(m.name for m in pkgutil.iter_modules(package.__path__))


def load(name: str) -> Scenario:
    """One scenario."""
    return Scenario.read(importlib.import_module(f"{__name__}.scenarios.{name}").SCENARIO)
