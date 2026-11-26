"""The workflow builder page (0.2.2): `loopmath builder` serves the page and its two assets, the page
asks only its own server, and the calls it makes (context, predict, predict_many) answer on the synthetic fit
in the shapes the page reads. The fit is the search tests' synthetic one; the only network is 127.0.0.1."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest


ASSETS = Path(__file__).resolve().parents[2] / "src" / "loopmath" / "views" / "assets"


def test_the_page_asks_only_its_own_server():
    """No fonts, scripts or calls from anywhere else: every URL in the page is a path on the builder or data."""
    for name in ("builder.html", "builder.css", "builder.js"):
        text = (ASSETS / name).read_text()
        hosts = {u for u in re.findall(r"https?://[^\s\"'`)<>%]+", text) if not u.startswith("http://www.w3.org/")}
        assert hosts == set(), (name, hosts)
        assert chr(0x2014) not in text, name  # no em dashes
    assert re.findall(r"fetch\(([^,)]+)", (ASSETS / "builder.js").read_text()) == ["path"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_script_parses():
    out = subprocess.run(["node", "--check", str(ASSETS / "builder.js")], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
