"""Composed shapes onboard names runs with (`team`, `team_review`, ...): `workflows show`, `diff` and `list`
explain them; the catalog, and so recommend, stay as they are."""

from __future__ import annotations


from loopmath.workflows.format import catalog
from loopmath.workflows.shapes import CATALOG_IDS, composed_shapes


def test_composed_shapes_are_outside_the_catalog():
    names = list(composed_shapes())
    assert {"team", "team_review"} <= set(names)
    assert not set(names) & set(CATALOG_IDS) and not set(names) & set(catalog())
