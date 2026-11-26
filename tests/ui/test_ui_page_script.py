"""`ui.js` draws a page from its data alone. Each number in a column of numbers is one the data holds, formatted; a
value that is not known shows as unknown, never as 0; and the page loads in Chrome with no error and no network."""

import math
import re
from html.parser import HTMLParser

import pytest

from loopmath.contracts import testing
from loopmath.contracts.builders import Plan
from loopmath.views.common import extract_data

PAGES = ("runs", "belief", "experiment", "report")
NEVER = ("undefined", "NaN", "[object Object]", "null")


def js_x(v):
    """`fmt.x`: `Number(v.toPrecision(3)).toString()`, for the values the sample holds."""
    text = f"{float(f'{v:.3g}'):.15g}"
    return text[:-2] if text.endswith(".0") else text


def js_int(v):
    """`fmt.int`: rounded, with thousands separators."""
    return f"{round(v):,}"


def js_usd(v):
    """`fmt.usd` from a cent up, and an exact 0: what the sample holds."""
    return "$0" if v == 0 else f"{'-' if v < 0 else ''}${abs(v):,.2f}"


def js_pct(v):
    """`fmt.pct(v, 1)`."""
    return f"{v * 100:.1f}%"


def numbers(value):
    """Every number a data object holds, at any depth."""
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float)):
        if math.isfinite(value):
            yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from numbers(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from numbers(v)


class Cells(HTMLParser):
    """The text of each cell of a column of numbers, and all the text."""

    def __init__(self):
        super().__init__()
        self.cells, self.text, self.depth = [], [], 0

    def handle_starttag(self, tag, attrs):
        if tag == "td" and ("class", "num") in attrs:
            self.depth, self.cells = 1, [*self.cells, ""]
        elif self.depth and tag == "td":
            self.depth += 1

    def handle_endtag(self, tag):
        if self.depth and tag == "td":
            self.depth -= 1

    def handle_data(self, data):
        self.text.append(data)
        if self.depth:
            self.cells[-1] += data


def written(full, tmp_path, page, *more):
    path = tmp_path / f"{page}.html"
    full("ui", page, "--out", str(path), *more)
    return extract_data(path.read_text("utf-8")), path


@pytest.mark.parametrize("page", PAGES)
@pytest.mark.parametrize("one", (False, True))
def test_each_number_in_a_column_of_numbers_is_one_the_data_holds(full, tmp_path, draw, page, one):
    data, _ = written(full, tmp_path, page, *(("--experiment", full.experiment) if one else ()))
    cells = Cells()
    cells.feed(draw(page, data))
    text = " ".join(cells.text)
    assert not [w for w in NEVER if re.search(rf"\b{re.escape(w)}\b", text)], text
    held = {f(v) for v in numbers(data) for f in (js_x, js_int, js_usd, js_pct)}
    assert cells.cells, "the page has no column of numbers"
    strange = [c for c in cells.cells if c.strip() not in held and c.strip() != "unknown"]
    assert not strange, strange


def test_a_cost_that_is_not_known_shows_as_unknown(full, tmp_path, draw):
    data, _ = written(full, tmp_path, "belief", "--experiment", full.experiment)
    html = draw("belief", data)
    unpriced = html.split(">unpriced<", 1)[1].split("</tr>", 1)[0]
    assert "unknown" in unpriced and "$0<" not in unpriced
    runs, _ = written(full, tmp_path, "runs")
    row = draw("runs", runs).split(">x-2<", 1)[1].split("</tr>", 1)[0]
    assert "unknown" in row and "$0" not in row
    assert "$3.00" in draw("runs", runs).split(">x-1<", 1)[1].split("</tr>", 1)[0]


def test_an_unscored_run_is_not_shown_as_used(shell, tmp_path, draw):
    """A finished run of a listed candidate with no score yet is one the belief may use, not one it uses: the store says
    it is eligible, the describer that the belief rests on its prior alone, and the page says only what the store
    says."""
    plan = Plan(blocks=1)
    testing.define(shell.app, testing.a_truth(), plan)
    assert shell.app.log.append([testing.a_row("pending", experiment=plan.id, arm="new")]).ok
    data, _ = written(shell, tmp_path, "runs", "--experiment", plan.id)
    pending, = (r for r in data["runs"] if r["id"] == "pending")
    assert pending["eligible"] is True and "used" not in pending
    rests = shell.json("describe", "--experiment", plan.id)["rests_on"]["candidates"]["new"]
    assert (rests["own_runs"], rests["priced_runs"], rests["prior_only"]) == (1, 0, True)  # on its prior alone
    html = draw("runs", data)
    assert "the belief uses it" not in html and "eligible for the belief" in html


def test_text_from_the_log_is_escaped(full, tmp_path, draw):
    data, _ = written(full, tmp_path, "runs")
    data["runs"][0]["candidate"] = "<img src=x onerror=alert(1)>"
    html = draw("runs", data)
    assert "<img" not in html and "&lt;img src=x onerror=alert(1)&gt;" in html


def test_a_page_that_is_not_known_says_so(draw):
    assert "no page nope" in draw("nope", {})


@pytest.mark.parametrize("page", PAGES)
def test_each_page_loads_in_chrome(full, tmp_path, probe, page):
    _, path = written(full, tmp_path, page)
    got = probe(path, "(() => { const m = document.getElementById('ui'); return { text: m.innerText, "
                      "panels: m.querySelectorAll('section.panel').length }; })()")
    assert got["exceptions"] == [] and got["console_errors"] == [] and got["network"] == []
    assert got["result"]["panels"] >= 3
    assert not [w for w in NEVER[:3] if w in got["result"]["text"]]
