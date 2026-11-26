"""Regression coverage for rebinding names through split-module facades. The ADE adapters' routes left with the
adapters plugin, and their rows with them (plugins/adapters/tests/test_split_rebindings_adapters.py)."""

from __future__ import annotations

from types import ModuleType

import pytest

from loopmath import cli, cli_graph
from loopmath.ingest import ocp, ocp_analysis, ocp_common, ocp_convert


# Each row is one original module path followed by the helper modules and names
# whose moved callables resolve those bindings. New split route sets belong here.
SPLIT_ROUTES: dict[
    str,
    tuple[ModuleType, tuple[tuple[ModuleType, frozenset[str]], ...]],
] = {
    "ocp": (
        ocp,
        (
            (
                ocp_common,
                frozenset(
                    {
                        "OCPError",
                        "Path",
                        "_COST_TO_GRAPH",
                        "_LAG_RE",
                        "_unique",
                        "datetime",
                        "defaultdict",
                        "json",
                    }
                ),
            ),
            (
                ocp_convert,
                frozenset(
                    {
                        "Artifact",
                        "Counter",
                        "Graph",
                        "GraphEdge",
                        "GraphNode",
                        "OCPError",
                        "Path",
                        "_OUTCOME_TIERS",
                        "_REROUTED_RE",
                        "_TERMINAL_FALSE",
                        "_TERMINAL_TRUE",
                        "_attempt_graph_ids",
                        "_convert",
                        "_duration",
                        "_ext",
                        "_graph_node",
                        "_lag",
                        "_objects",
                        "_tokens",
                        "_unique",
                        "copy",
                        "defaultdict",
                        "file_kind",
                        "from_ocp",
                        "read_document",
                        "summarize",
                    }
                ),
            ),
            (
                ocp_analysis,
                frozenset(
                    {
                        "Artifact",
                        "Graph",
                        "GraphEdge",
                        "GraphNode",
                        "OCPError",
                        "copy",
                        "summarize",
                    }
                ),
            ),
        ),
    ),
    "cli": (
        cli,
        (
            (
                cli_graph,
                frozenset(
                    {
                        "argparse",
                        "sys",
                        "time",
                        "_pipeline_counters",
                        "_GRAPH_META_TOTALS",
                        "_resolve_out",
                        "_worktree_root",
                    }
                ),
            ),
        ),
    ),
}


EXPECTED_ROUTE_COUNTS = {
    "ocp": 41,
    "cli": 7,
}


CLI_PRE_SPLIT_IMPORT_TIME_NAMES = frozenset(
    {
        "DEFAULT_SINCE_DAYS",
        "GRAPH_FORMATS",
        "ModuleType",
        "_CliModule",
        "_GRAPH_META_TOTALS",
        "_SUPPORT_REBINDINGS",
        "_add_adapt",
        "_add_analyze",
        "_add_fit",
        "_add_graph",
        "_add_prices",
        "_add_validate_prices",
        "_add_verify_receipts",
        "_cli_support",
        "_extremes_ratio",
        "_pipeline_counters",
        "_positive_int",
        "_resolve_out",
        "_slug",
        "_stage_number",
        "_worktree_root",
        "adapt_verb",
        "analyze",
        "annotations",
        "argparse",
        "fit_verb",
        "graph_verb",
        "main",
        "prices_verb",
        "sys",
        "time",
        "transfer_test_verb",
        "validate_prices_verb",
        "verify_receipts_verb",
    }
)


def _rebindings():
    parameters = []
    for split_name, (facade, helper_rows) in SPLIT_ROUTES.items():
        helpers_by_name: dict[str, list[ModuleType]] = {}
        for helper, names in helper_rows:
            for name in names:
                helpers_by_name.setdefault(name, []).append(helper)
        for name, helpers in sorted(helpers_by_name.items()):
            parameters.append(
                pytest.param(
                    facade,
                    name,
                    tuple(helpers),
                    id=f"{split_name}-{name}",
                )
            )
    return tuple(parameters)


REBINDINGS = _rebindings()


@pytest.mark.parametrize(("facade", "name", "helpers"), REBINDINGS)
def test_assignment_through_original_path_propagates_and_restores(
    facade: ModuleType,
    name: str,
    helpers: tuple[ModuleType, ...],
):
    original = getattr(facade, name)
    helper_originals = tuple((helper, getattr(helper, name)) for helper in helpers)
    sentinel = object()

    try:
        setattr(facade, name, sentinel)
        assert getattr(facade, name) is sentinel
        for helper, _helper_original in helper_originals:
            assert getattr(helper, name) is sentinel
    finally:
        setattr(facade, name, original)

    assert getattr(facade, name) is original
    for helper, helper_original in helper_originals:
        assert getattr(helper, name) is helper_original


def test_route_table_counts_are_pinned():
    actual = {
        split_name: sum(len(names) for _helper, names in helper_rows)
        for split_name, (_facade, helper_rows) in SPLIT_ROUTES.items()
    }
    assert actual == EXPECTED_ROUTE_COUNTS
    assert len(REBINDINGS) == 37
    assert sum(actual.values()) == 48


def test_cli_presplit_import_time_surface_remains_available():
    current = frozenset(name for name in vars(cli) if not name.startswith("__"))
    assert CLI_PRE_SPLIT_IMPORT_TIME_NAMES <= current

    expected_public = frozenset(
        name for name in CLI_PRE_SPLIT_IMPORT_TIME_NAMES if not name.startswith("_")
    )
    current_public = frozenset(name for name in vars(cli) if not name.startswith("_"))
    assert current_public == expected_public
