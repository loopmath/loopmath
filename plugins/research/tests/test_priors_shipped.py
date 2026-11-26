"""The bundle that ships in loopmath is small, valid and consistent, by the validator the bundle build uses. This was in
tests/prior/test_prior_shipped.py until that validator left with the research plugin."""

from __future__ import annotations

import gzip
import json

import pytest
from research_cli import REPO

from loopmath.priors import manifest

SHIPPED = REPO / "src" / "loopmath" / "priors" / "bundle"


def test_shipped_bundle_is_small_valid_and_consistent():
    from loopmath_research.priors.validate import validate_bundle_doc

    m = manifest(SHIPPED)
    if not m.get("sources"):
        pytest.skip("no bundle built in this checkout")
    total = 0
    for name, entry in m["sources"].items():
        path = SHIPPED / entry["file"]
        total += path.stat().st_size
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            docs = [json.loads(line) for line in fh if line.strip()]
        assert len(docs) == entry["runs"], name
        for doc in docs:
            assert doc["run"]["task"]["source"]["kind"] == name
            errors = [f for f in validate_bundle_doc(doc)[0] if f["level"] == "error"]
            assert errors == [], (doc["run"]["id"], errors[:2])
            text = json.dumps(doc)
            assert "/Users/" not in text and "\u2014" not in text
    assert total == m["size_bytes"] < 5_000_000
    assert not m.get("problems")
