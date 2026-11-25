"""The built in ways to make candidates. Anyone may make candidates; these are ours. Each is a `Generator`, and each has
a command of its name under `generate`.

| Module | Holds |
|---|---|
| `grid` | `Grid`: every mix of the listed values of parts |
| `edits` | `Edits`: the base with one edit, for each edit of a list. The generator of an application |
| `screen` | `Screen`: a fold over design, where each candidate has about half of the edits on |
| `common` | what they share: the options, which candidates are new, and their names |

Each gives a `Proposal` from `proposal`: the candidates, and the warnings that say what was left out and why. `propose`
gives the candidates alone. A generator from outside joins through `add_generator` of `PluginHost`, and a command for
it through `add_command`.
"""

from __future__ import annotations

from .common import Proposal
from .edits import Edits
from .grid import Grid
from .screen import Screen

__all__ = ["Edits", "Grid", "Proposal", "Screen"]
