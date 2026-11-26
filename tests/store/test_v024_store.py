"""0.2.4 store fixes: small costs, UTC times, spend (labelling, onboard history), background refit
exclusions, store receipt checks, artifact and outcome summaries. Synthetic stores only."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import pytest

from loopmath.output import fmt_time, fmt_usd
from loopmath.store import Store
from loopmath.store.budget import spend
from loopmath.store.ids import now_iso, utc_iso

from store_helpers import finished_doc


def test_small_costs_print_with_one_significant_digit_and_zero_as_dollar_zero():
    assert [fmt_usd(x) for x in (0, 0.0, 0.0016, 0.00004, 0.0049, 0.0096, 0.01, 2.74, 1234.5)] == [
        "$0", "$0", "$0.002", "$0.00004", "$0.005", "$0.01", "$0.01", "$2.74", "$1,234.50"]
    assert fmt_usd(None) == "n/a" and fmt_usd(True) == "n/a" and fmt_usd(-0.002) == "-$0.002"
    assert all(fmt_usd(x) not in ("$0.00", "$0") for x in (1e-9, 0.001, 0.004999, 0.0099))
    # rounding up to the next power of ten keeps one significant digit
    assert [fmt_usd(x) for x in (0.00096, 0.000999, 0.000096, 0.0000096)] == ["$0.001", "$0.001", "$0.0001", "$0.00001"]


def test_store_runs_are_oldest_first_by_instant_across_offsets(tmp_path):
    store = Store(tmp_path / "home")  # an upgraded store holds local-offset and UTC strings side by side
    for rid, started in (("run_late", "2026-09-27T20:00:00-07:00"), ("run_early", "2026-09-28T01:00:00Z"),
                         ("run_first", "2026-09-27T17:59:00-07:00")):
        store.import_run(finished_doc(rid, usd=0.01, started=started))
    assert [r["run"] for r in store.runs()] == ["run_first", "run_early", "run_late"]


def test_times_are_stored_in_utc_and_shown_in_local_time_with_the_zone():
    stamp = now_iso()
    assert stamp.endswith("Z") and len(stamp) == 20
    assert utc_iso("2026-09-27T19:56:09-07:00") == "2026-09-28T02:56:09Z"
    assert utc_iso("2026-09-28T02:56:09.250000+00:00") == "2026-09-28T02:56:09.250Z"
    assert utc_iso(None) is None and utc_iso("not a time") == "not a time"
    local = datetime(2026, 9, 27, 19, 56, tzinfo=timezone.utc).astimezone()
    zone = local.strftime("%Z") or local.strftime("%z")
    assert fmt_time("2026-09-27T19:56:00Z") == local.strftime("%Y-%m-%d %H:%M") + f" {zone}"
    assert fmt_time(None) == "n/a" and fmt_time("garbage") == "garbage"


def _now_stamp() -> str:
    return datetime.now().astimezone().replace(microsecond=0).isoformat()


def test_an_old_index_row_without_the_flag_reads_the_run(tmp_path):
    store = Store(tmp_path / "lm")
    stamp = _now_stamp()
    store.import_run(finished_doc("run_h1", source="habit", usd=5.0, started=stamp))
    store.import_run(finished_doc("run_c1", source="habit", usd=0.5, started=stamp, history=False))
    lines = [json.loads(x) for x in store.index_path.read_text().splitlines()]
    for row in lines:
        row.pop("history", None)  # as 0.2.3 wrote them
    store.index_path.write_text("".join(json.dumps(r) + "\n" for r in lines))
    s = spend(store, "month")
    assert s["history_runs"] == 1 and s["runs"] == 1 and s["usd"] == pytest.approx(0.5)


def _fit(home, fit_id, options):
    folder = home / "fits" / fit_id
    folder.mkdir(parents=True)
    (folder / "meta.json").write_text(json.dumps({"fit": fit_id, "options": options}), encoding="utf-8")
    link = home / "fits" / "latest"
    if link.is_symlink():
        link.unlink()
    os.symlink(fit_id, link)


def _receipt(store, run, usd, lo, hi, *, after=True, inside=None):
    rc = {"id": f"rct_{run[4:]}", "rec": None, "run": run, "fit": "fit_1",
          "before": {"config": "cfg_aaaaaaaaaaaa", "p_success": {"mean": 0.7, "lo": 0.6, "hi": 0.8, "level": 0.8},
                     "cost": {"usd": {"mean": (lo + hi) / 2, "lo": lo, "hi": hi, "level": 0.8},
                              "tokens": {"mean": 1, "lo": 0, "hi": 2, "level": 0.8}},
                     "ell": {"usd": {"mean": 1, "lo": 1, "hi": 1, "level": 0.8},
                             "tokens": {"mean": 1, "lo": 0, "hi": 2, "level": 0.8}},
                     "rounds": {"mean": 1, "lo": 1, "hi": 1, "level": 0.8}, "per_piece": {}}}
    if after:
        rc["after"] = {"cost": {"usd": usd, "tokens": 110}, "z": 1.0, "q": 0.95}
        rc["scored"] = {"cost_in_interval": (lo <= usd <= hi) if inside is None else inside}
    store.write_receipt(rc)
    return rc["id"]


    # A research ledger, named explicitly, is the research plugin's: plugins/research/tests/test_receipts.py
