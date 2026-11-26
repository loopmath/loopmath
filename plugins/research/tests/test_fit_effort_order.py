"""The estimates page orders efforts as the research fit does. This was in tests/views/test_posterior_belief_shapes.py
until `fit_pricing` left with the research plugin."""

from loopmath.views import common


def test_page_effort_order_is_the_fit_order():
    from loopmath_research.fit_pricing import EFFORT_ORDER

    assert "var EFFORTS = ['" + "', '".join(EFFORT_ORDER) + "'];" in common.asset("estimates.js")
