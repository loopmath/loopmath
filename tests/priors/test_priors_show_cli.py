"""`loopmath prior show` on the shipped bundle and on none. These were in tests/priors/test_priors_bundle.py, which left
with the research plugin and its bundle build; these two need no plugin, so they stay with the core."""

from __future__ import annotations

import json
from pathlib import Path

SHIPPED = Path(__file__).resolve().parents[2] / "src" / "loopmath" / "priors" / "bundle"


def _cli(argv, capsys):
    from loopmath.cli import main

    code = main(argv)
    out = capsys.readouterr()
    return code, out.out, out.err


def test_prior_show_says_what_its_totals_leave_out(capsys, monkeypatch, tmp_path):
    import loopmath.priors as priors

    m = json.loads((SHIPPED / "manifest.json").read_text(encoding="utf-8"))
    summary = m["sources"]["sweep"]["summary"]
    summary["cost_unknown_attempts"] = 30
    summary["attempts_by_model"] = {f"model-{i}": 10 - i for i in range(8)}
    (tmp_path / "manifest.json").write_text(json.dumps(m))
    monkeypatch.setattr(priors, "BUNDLE_DIR", tmp_path)
    code, out, _ = _cli(["prior", "show"], capsys)
    sweep = out.split("\nsweep:")[1].split("\n\n")[0]
    assert code == 0 and "(not counting 30 attempts with unknown usage)" in sweep
    assert "attempts by model (top 6 of 8): model-0 10," in sweep and "model-6" not in sweep
    assert "not counting" not in out.split("\nrq1:")[1].split("\n\n")[0]  # nothing left out, nothing said
    assert "Analyst" not in out and "D19" not in out and "spec 03" not in out  # no internal decision ids


def test_prior_show_without_bundle_is_not_found(capsys, monkeypatch, tmp_path):
    import loopmath.priors as priors

    monkeypatch.setattr(priors, "BUNDLE_DIR", tmp_path)
    code, _, err = _cli(["prior", "show"], capsys)
    assert code == 2 and "research prior-build" in err  # the research plugin builds the bundle now
