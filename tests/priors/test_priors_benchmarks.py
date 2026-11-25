"""The file of published benchmark results is what its generator writes. Its other tests are in `tests/prior`."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from loopmath.priors.benchmarks import BENCHMARKS_TOML

ROOT = Path(__file__).resolve().parents[2]
MAKER = ROOT / "design" / "0.1" / "data" / "benchmarks" / "make_benchmarks.py"


def test_shipped_file_is_what_the_generator_writes():
    spec = importlib.util.spec_from_file_location("make_benchmarks", MAKER)
    maker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(maker)
    import json

    shipped = BENCHMARKS_TOML.read_text(encoding="utf-8")
    assert maker.render(maker.all_results()) == shipped
    # Terminal-Bench 4.0 read again on 09-25 equals the 09-23 pin, variant for variant
    old = json.loads(maker.EVIDENCE.read_text(encoding="utf-8"))["records"]
    new = json.loads(maker.EVIDENCE_21.read_text(encoding="utf-8"))["records"]
    assert set(old) == set(new) and all(new[s]["terminalBench40"] == old[s]["terminalBench40"] for s in old)
    for name in ("tbench-2-1-2026-09-25.json", "scale-swe-bench-pro-2026-09-25.json"):  # pinned, no row used
        pin = json.loads((maker.HERE / name).read_text(encoding="utf-8"))
        assert pin["rows"] and pin["rows_used"] == [] and pin["url"].startswith("https://")
