"""A fit uses the stored copy of a run that also ships. The reader's own tests are in `tests/prior`."""

from __future__ import annotations

import gzip
import json


def _bundle(tmp_path, sources):
    manifest = {"schema": "loopmath.prior.manifest/1", "sources": {}}
    for name, docs in sources.items():
        with gzip.open(tmp_path / f"{name}.jsonl.gz", "wt", encoding="utf-8") as fh:
            for doc in docs:
                fh.write(json.dumps(doc) + "\n")
        manifest["sources"][name] = {"file": f"{name}.jsonl.gz", "runs": len(docs)}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return tmp_path


STAMPED = "rq1-ahc039-A01-20260102-030405-phase1"  # the RQ1 conversion's id, as an RQ1 store keeps it


def test_the_fit_uses_the_stored_copy_of_a_stamped_rq1_run(tmp_path):
    from loopmath.belief import fit as F
    from loopmath_research.priors.rq1 import normalize
    from test_priors_sources import rq1_doc

    stored = rq1_doc()
    stored["run"].update(id=STAMPED, started_at="2026-01-02T03:04:05-07:00", ended_at="2026-01-02T05:04:05-07:00")
    home = tmp_path / "home"
    (home / "runs").mkdir(parents=True)
    (home / "runs" / f"{STAMPED}.ocp.json").write_text(json.dumps(stored), encoding="utf-8")
    shipped = normalize(json.loads(json.dumps(stored)))
    assert shipped["run"]["id"] == "rq1-ahc039-A01-phase1"
    (tmp_path / "bundle").mkdir()
    d = _bundle(tmp_path / "bundle", {"rq1": [shipped]})
    meta = json.loads((F.fit(home, bundle_dir=d, benchmarks=tmp_path / "none.toml") / "meta.json").read_text())
    assert meta["shipped_overlap"] == {"rq1": 1} and meta["dropped"][F.SHIPPED_COPY] == 1
    assert meta["runs_by_source"] == {"user": 1}
