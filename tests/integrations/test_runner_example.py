"""The links of `docs/integration.md` and of every other 0.5 page, held to the files they name.

The guide tells people how to connect their own agent runner, and its links send them on. Every link of it, and
of every other page the docs check holds (the README, each page of `docs/` not marked as about 0.4, each plugin's
README), lands: on a file that exists and, with `#anchor`, on a heading of that file.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).parents[2]
DOC = REPO / "docs" / "integration.md"


def _doc_texts():
    """tests/docs/doc_texts.py, which knows which pages are about 0.4."""
    if "doc_texts" not in sys.modules:
        spec = importlib.util.spec_from_file_location("doc_texts", REPO / "tests" / "docs" / "doc_texts.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules["doc_texts"] = module
        spec.loader.exec_module(module)
    return sys.modules["doc_texts"]


D = _doc_texts()
PAGES = ["README.md",
         *(f"docs/{page.name}" for page in sorted(D.DOCS.glob("*.md"))
           if page.name not in D.NOT_OURS and D.historical(page) is None),
         *(readme.relative_to(REPO).as_posix() for readme in sorted(REPO.glob("plugins/*/README.md")))]


def _prose(text: str) -> str:
    """The text without its fenced blocks."""
    return re.sub(r"^```.*?^```[^\n]*$", "", text, flags=re.S | re.M)


def _anchors(path: Path) -> set[str]:
    heads = [line.lstrip("#").strip() for line in _prose(path.read_text(encoding="utf-8")).splitlines()
             if line.startswith("#")]
    return {re.sub(r"[^a-z0-9 _-]", "", head.lower()).replace(" ", "-") for head in heads}


def _links(page: Path) -> list[str]:
    links = re.findall(r"\]\(([^)\s]+)\)", _prose(page.read_text(encoding="utf-8")))
    return [link for link in links if not re.match(r"[a-z][a-z0-9+.-]*:", link)]


def test_the_pages_are_the_0_5_pages():
    assert "docs/integration.md" in PAGES and "plugins/adapters/README.md" in PAGES
    assert not any(D.historical(REPO / page) for page in PAGES)


@pytest.mark.parametrize("page", PAGES)
def test_every_link_lands(page):
    path = REPO / page
    links = _links(path)
    assert links or page != "docs/integration.md"
    if path == DOC:
        assert len(links) >= 15
    for link in links:
        target, _, anchor = link.partition("#")
        landed = (path.parent / target).resolve() if target else path
        assert landed.exists(), link
        if anchor:
            assert landed.suffix != ".md" or anchor in _anchors(landed), link
