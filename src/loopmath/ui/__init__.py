"""Pages for people. A page shows what the store, the describer or the live belief holds, and decides nothing.

| Module | Holds |
|---|---|
| `pages` | the data of `ui runs`, `ui belief`, `ui experiment` and `ui report`, and the page made of it |
| `live` | the session of `ui builder`, on the live belief of what the log holds |

A page is one HTML file with its data inside it, drawn by `views/assets/ui.js` from that data alone. It works out no
number of its own: each number on it is one that the store or an answer of `describe` holds.
"""

from .live import live
from .pages import PAGES, belief, experiment, render, report, runs

__all__ = ["PAGES", "belief", "experiment", "live", "render", "report", "runs"]
