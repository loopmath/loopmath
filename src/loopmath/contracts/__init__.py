"""The contracts: the formats, the interfaces and the rules that every station shares.

A station is a folder beside this one (`score`, `engines`, `decide` and so on). It imports this package and the
carried math, and never another station. A rule that two stations must agree on is one function here.

| Module | Holds |
|---|---|
| `lines` | the log: checking, reading, appending and linking its lines (`spec/log.md`) |
| `experiment` | the experiment: from the customer's input to a flow document, and back |
| `readings` | one reading: from a row, from a score line, to and from an OCP signal; which ones count |
| `project` | the one way from a run line to an OCP document |
| `cost`, `prices` | a run's dollars; the price table |
| `state` | which runs count and as what, what is taken, what is spent |
| `goals` | what a goal means, and when there is a verdict |
| `answers`, `printing` | the answers of `next` and `describe`, and the text printed from them |
| `ext` | every `dev.loopmath.*` key, with its check (`spec/loopmath-ext.md`) |
| `warnings` | every warning, by code |
| `interfaces` | the Python protocols a station implements |
| `fold`, `pipeline` | from a log to documents; from documents to a belief and an answer |
| `canon`, `times`, `values` | one form of JSON and ids from it; instants and their order; small checks of a value |
| `fakes`, `builders`, `testing` | a working fake of each interface; test data from a planted truth; the test class of each interface |
"""

from __future__ import annotations

from typing import Any

from .. import __version__ as SOFTWARE  # what an answer, a decision and a define line name as what made them

LOG_SCHEMA = "loopmath.log/0.1"
NEXT_SCHEMA = "loopmath.next/1"
DESCRIBE_SCHEMA = "loopmath.describe/1"

__all__ = ["DESCRIBE_SCHEMA", "LOG_SCHEMA", "NEXT_SCHEMA", "SOFTWARE", "belief", "render"]


def render(answer: dict[str, Any]) -> str:
    """The text of an answer of `next` or `describe`. Text is made from the answer alone."""
    from .printing import render as made

    return made(answer)


def belief(app: Any, experiment: str) -> Any:
    """The engine that holds the belief of one experiment, as the log of `app` gives it."""
    from .pipeline import belief as made

    return made(app, experiment)
