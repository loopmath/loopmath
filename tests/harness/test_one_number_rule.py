"""The one number rule of harness factors: a store with no harness record gives 0.2.8's numbers exactly.

The guard is pinned: the fit's seed key, head seeds and design nodes on simulated stores without records, recorded
from 0.2.8. They hash the rows every head is fitted on, so any changed row moves them; they do not depend on the
machine's floating point. (The comparison of `fit`, `recommend` and `posterior --json` against a 0.2.8 checkout
went with the old command line in 0.5.)
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "belief"))
import simdata  # noqa: E402

from loopmath.belief import fit as F  # noqa: E402

NOW = datetime.fromisoformat("2026-10-18T12:00:00-07:00")
# Recorded from loopmath 0.2.8 (the release merge) on `_docs` below; both stores give the same values.
PIN_028 = {"seed_key": "13dbca953f2169503a46fb35fdc638e2dcbcbe4e6d3c1725c2e878d1e2159b8a",
           "seeds": {"cost": 2345460883, "gate": 4247663959, "rate": 2926494645, "success": 3997672742},
           "nodes": "ea0980bd5c46e570562062f502b570da7d4a99893ea1e706963ce326abf94a0e"}


def _docs(other_ext: bool) -> list[dict]:
    docs = simdata.simulate(240, seed=19, source="user", n_tasks=60, seats="average")[0]  # 0.2.8's world
    if other_ext:
        docs = copy.deepcopy(docs)
        for i, d in enumerate(docs):  # a third party's ext keys, and a name close to the record's
            d["run"]["ext"]["org.example.tool"] = {"stage": f"s{i % 3}"}
            d["run"]["ext"]["harnessed"] = True
    return docs


@pytest.mark.parametrize("other_ext", [False, True])
def test_a_store_without_records_fits_on_0_2_8_rows(tmp_path, other_ext):
    (tmp_path / "config.toml").write_text('[belief]\nlevel = "shared"\n', encoding="utf-8")  # 0.3.5's fit
    path = Path(F.fit(tmp_path, docs=_docs(other_ext), no_prior=True, now=NOW))
    meta = json.loads((path / "meta.json").read_text())
    design = json.loads((path / "design.json").read_text())
    assert meta["seed_key"] == PIN_028["seed_key"]
    assert {h: meta["heads"][h]["seed"] for h in sorted(meta["heads"])} == PIN_028["seeds"]
    assert hashlib.sha256(json.dumps(design["nodes"], sort_keys=True).encode()).hexdigest() == PIN_028["nodes"]
    assert "harness_variants" not in design
    assert not any(n["id"].startswith("hfactor:") for n in design["nodes"])
