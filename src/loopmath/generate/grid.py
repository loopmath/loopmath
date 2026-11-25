"""Every mix of the listed values of parts, such as models by efforts. This makes the candidates of a frontier."""

from __future__ import annotations

import itertools
from typing import Any, Mapping

from ..contracts.experiment import Experiment
from .common import BuiltIn, New, Proposal, count_option, label_of, parts_option


class Grid(BuiltIn):
    """The mixes in the order of the lists, the last part fastest. A part of the base that is not listed keeps its
    value. A mix that is there already is left out. An experiment needs no base for it."""

    def proposal(self, experiment: Experiment, report: Mapping[str, Any], options: Mapping[str, Any]) -> Proposal:
        """The candidates, with the warnings. Raises ValueError for options that cannot be read."""
        parts = parts_option(experiment, options)
        new = New(experiment, report, count_option(options))
        for mix in itertools.product(*parts.values()):
            chosen = dict(zip(parts, mix))
            if not new.add(chosen, "+".join(label_of(p, v) for p, v in chosen.items())):
                break
        return Proposal(new.out, new.cut("grid"))
