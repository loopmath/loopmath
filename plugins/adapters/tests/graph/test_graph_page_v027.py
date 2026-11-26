"""A 0.2.7 fix on the graph page: a count is followed by a plural noun unless it is 1, in the page's footer. It came
from loopmath's tests/test_v027_p3.py, whose other fixes stay with loopmath's pages."""

from __future__ import annotations

import re
import shutil

import pytest

from loopmath.graph.schema import Graph
from loopmath_adapters.graph.html_render import to_html
from test_graph_page_h3 import CHROME, _node, _probe


@pytest.mark.skipif(shutil.which("node") is None or not CHROME.exists(), reason="needs node and Google Chrome")
def test_the_graph_footer_counts_agree_with_their_nouns(tmp_path):
    one = Graph(nodes=[_node("lead", 0, 600.0, role="lead", role_tier="heuristic", usd=None)], meta={})
    three = Graph(nodes=[_node(n, at, 300.0, usd=0.01) for n, at in (("a", 0), ("b", 60), ("c", 120))], meta={})
    feet = {}
    for name, graph in (("one", one), ("three", three)):
        page = tmp_path / f"{name}.html"
        page.write_text(to_html(graph), encoding="utf-8")
        got = _probe(page, 1440)
        assert (got["exceptions"], got["console_errors"], got["network"]) == ([], [], [])
        feet[name] = got["result"]["times"]["foot"]
    assert "1 attempt, " in feet["one"] and "with 1 unpriced attempt." in feet["one"]
    assert "3 attempts, " in feet["three"] and "with 0 unpriced attempts." in feet["three"]
    for foot in feet.values():
        for n, noun in re.findall(r"\b(\d+) (attempts?|artifacts?)\b", foot):
            assert noun.endswith("s") == (n != "1"), (n, noun, foot)
