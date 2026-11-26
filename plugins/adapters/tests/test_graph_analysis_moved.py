"""The DOT renderer, the graph merge, the grade coverage of analysis rows and the dataset label loader serve the
adapters commands only, so they live in this plugin (review round 1); the core keeps the graph's vocabulary, with
`ROLE_WORDS`, which its HTML view reads. The checks of the renderer and the coverage on the reader's output came from
loopmath's tests/test_ingest_ocp.py, which keeps the reader's own checks."""

from __future__ import annotations

import importlib
import importlib.util

import loopmath.graph
import loopmath.ingest.ocp
from loopmath.ingest.ocp import from_ocp, records_from_ocp
from tests.test_ingest_ocp import _attempt, _doc


def test_the_core_ships_no_renderer_merge_coverage_or_label_loader():
    for gone in ("loopmath.graph.render", "loopmath.ingest.ocp_analysis", "loopmath.graph.dataset_core"):
        assert importlib.util.find_spec(gone) is None, gone
    assert not hasattr(loopmath.graph, "to_dot")
    from loopmath.graph.schema import ROLE_WORDS  # the vocabulary stays

    assert not hasattr(loopmath.ingest.ocp, "merge_graphs") and not hasattr(loopmath.ingest.ocp, "coverage_from_records")
    dataset_core = importlib.import_module("loopmath_adapters.graph.dataset_core")
    assert dataset_core.ROLE_WORDS is ROLE_WORDS and callable(dataset_core.load_labels)
    for module, name in (("loopmath_adapters.graph.render", "to_dot"), ("loopmath_adapters.ocp_analysis", "merge_graphs"),
                         ("loopmath_adapters.ocp_analysis", "coverage_from_records")):
        assert callable(getattr(importlib.import_module(module), name)), name


def test_coverage_counts_the_rows_the_reader_projects():
    from loopmath_adapters.ocp_analysis import coverage_from_records

    coverage = coverage_from_records(records_from_ocp(_doc("one")))
    assert (coverage["n_total"], coverage["n_graded"], coverage["n_accepted"]) == (1, 1, 1)


def test_the_latest_attempt_of_a_retried_node_draws_its_edge_style():
    from loopmath_adapters.graph.render import to_dot

    document = _doc("retry", attempts=[_attempt("retry", n=1, suffix="a1"), _attempt("retry", n=2, suffix="a2")])
    document["nodes"].append({"id": "gate", "kind": "gate"})
    document["edges"].append({"from": "retry", "to": "gate", "kind": "dep", "tier": "reported",
                              "evidence": "declared dependency"})
    assert "style=solid" in to_dot(from_ocp(document))
