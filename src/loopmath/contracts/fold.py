"""From a log to everything the store holds. Both stores call `fold`, so they hold the same."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..ocp import finite
from . import prices as price_tables
from . import readings as rd
from . import warnings
from .answers import as_of as make_as_of
from .experiment import Experiment
from .lines import Attached, Line, Snapshot, line_id, line_order, resolve
from .project import project_run
from .state import Counted, classify, fact, takes_of


@dataclass
class Folded:
    """What a store holds: experiments, documents and the lines beside them, with what was refused or waits."""

    as_of: dict[str, Any]
    experiments: dict[str, Experiment] = field(default_factory=dict)
    documents: dict[str, dict[str, Any]] = field(default_factory=dict)  # by the id of the run's line, by time
    of: dict[str, list[str]] = field(default_factory=dict)  # run ids by experiment id, by time then id
    decisions: list[Line] = field(default_factory=list)
    setup: list[Line] = field(default_factory=list)
    report: list[dict[str, Any]] = field(default_factory=list)


def fold(snapshot: Snapshot, attached: Attached, prices: Any) -> Folded:
    """The documents of a snapshot of the log at a price table. Pure: the same snapshot and table give the same."""
    linked = resolve(snapshot.lines, attached)
    out = Folded(make_as_of(snapshot.stamp, price_tables.digest(prices), snapshot.files),
                 experiments=linked.experiments, decisions=sorted(linked.decisions, key=line_order),
                 setup=linked.setup)
    report = [*snapshot.problems, *linked.warnings()]
    counted: dict[str, Counted] = {}
    for ident, found in linked.experiments.items():
        facts = [fact(row, run not in linked.not_failed) for run, row in linked.runs.items()
                 if row.get("experiment") == ident]
        counted.update(classify(facts, found, takes_of([d for d in out.decisions if d.get("experiment") == ident])))
    for row in sorted(linked.runs.values(), key=line_order):
        ident, named = line_id(row), row.get("experiment")
        found = linked.experiments.get(named) if named else None
        if named and found is None:
            report.append(warnings.make("waiting_experiment", kind="run", id=ident, waits=named))
            continue
        how = counted.get(ident)
        try:
            document = finite.loads((attached(row["document"]["sha256"]) or b"").decode("utf-8")) \
                if row.get("document") is not None else None
            out.documents[ident] = project_run(
                row, found, rd.of_run(row, found, linked.scores.get(ident, ())), prices, document=document,
                asked={"used": how.used, "counts": list(how.counts)} if how is not None else None,
                replaces=ident not in linked.not_failed)
        except ValueError as exc:
            report.append(warnings.make("not_projected", run=ident, why=str(exc)))
            continue
        if named:
            out.of.setdefault(named, []).append(ident)
    out.report = warnings.unique(report)
    return out
