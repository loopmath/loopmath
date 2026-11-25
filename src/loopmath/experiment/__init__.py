"""The door through which an experiment enters the log, and the views of one.

| Module | Holds |
|---|---|
| `designer` | `PlainDesigner`: candidates to keys, with no columns |
| `define` | the input file on its way into the log: what is wrong with it, and what differs from what is there |
| `show` | an experiment and its counts of runs, as JSON and as text |
"""

from __future__ import annotations

from .designer import PlainDesigner

__all__ = ["PlainDesigner"]
