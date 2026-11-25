"""What is known before the first run: the priors of the log.

| Module | Holds |
|---|---|
| `source` | `Priors`: the statements of an experiment and the shared priors that are active, read from the log |
| `state` | one statement: from the customer's units to the line, and what it weighs |
| `scores` | earlier scores as statements |
| `shared` | shared prior files: the lines that import and remove them, and the file of our own runs |
| `show` | all of it as JSON and as text, with the prior data that ships |

A prior moves an answer and never counts as a run. What holds is what the log's lines say; no file under the root folder
says which priors are active.
"""

from __future__ import annotations

from .source import Priors, Shared

__all__ = ["Priors", "Shared"]
