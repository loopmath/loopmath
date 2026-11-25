"""The plain designer: every name has a key of its own, and no part is fitted."""

from __future__ import annotations

import copy
from typing import Sequence

from ..contracts.experiment import Experiment
from ..contracts.interfaces import Design


class PlainDesigner:
    """One key for each listed name, and one that is not listed for each observed arm the experiment does not list. Parts
    are kept beside the key and shown. They give no column, so nothing is fitted from them."""

    def design(self, experiment: Experiment, observed: Sequence[str]) -> Design:
        """The design of an experiment whose runs name the observed arms."""
        listed = experiment.names
        names = list(dict.fromkeys([*listed, *sorted(observed)]))
        return Design(keys={n: n for n in names}, listed=listed,
                      parts={c.name: copy.deepcopy(c.parts) for c in experiment.candidates},
                      rows={n: () for n in names},
                      cost_hints={c.name: c.cost_hint_usd for c in experiment.candidates
                                  if c.cost_hint_usd is not None})
