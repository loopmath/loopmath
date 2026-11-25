"""The door through which an experiment enters the log, and the views of one.

| Module | Holds |
|---|---|
| `parts` | `PartsDesigner`: candidates to keys, and their parts to columns, with the guards |
| `designer` | `PlainDesigner`: candidates to keys, with no columns |
| `define` | the input file on its way into the log: what is wrong with it, and what differs from what is there |
| `add` | a candidate that joins an experiment, on its way into the log |
| `show` | an experiment, its design and its counts of runs, as JSON and as text |
"""

from __future__ import annotations

from .designer import PlainDesigner
from .parts import PartsDesigner

__all__ = ["PartsDesigner", "PlainDesigner"]
