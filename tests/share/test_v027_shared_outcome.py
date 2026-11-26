"""A shared run's outcome reaches the receiver (0.2.7).

`share` writes each run's outcome as `ext["dev.loopmath.share"]["outcome"] = {z, q, tier}` and its scores as a
list. Before 0.2.7 the receiver read only an `evidence` object or z and q at the top of that ext, so every
imported run had an unknown outcome and the receiver's success head never saw a shared run. The receiver now
reads the shape the export writes and still reads the old ones. A shared run that carries no q takes the
receiver's configured q for its tier, as a local run does.
"""

from __future__ import annotations

import copy
from datetime import datetime

import pytest

from loopmath.belief.design import rule_from_doc
from loopmath.belief.outcome import TIER_Q, outcome_evidence

NOW = datetime.fromisoformat("2026-09-23T12:00:00-07:00")


def _shared(z=1.0, q=0.9, tier="verified", **extra):
    return {"run": {"id": "run_x", "ext": {"dev.loopmath.share": {"outcome": {"z": z, "q": q, "tier": tier}, **extra}}}}


def _ev(doc, q_by_tier=None):
    return outcome_evidence(doc, rule_from_doc(doc), now=NOW, q_by_tier=q_by_tier)


@pytest.mark.parametrize("ext", [
    {"evidence": {"z": 1.0, "q": 0.9, "tier": "verified"}},
    {"z": 1.0, "q": 0.9, "tier": "verified"},
])
def test_the_old_shapes_still_read(ext):
    ev = _ev({"run": {"id": "run_x", "ext": {"dev.loopmath.share": ext}}})
    assert (ev.z, ev.q, ev.tier) == (1.0, 0.9, "verified")


def test_scores_read_as_a_list_or_a_dict():
    listed = _shared(scores=[{"name": "perf", "value": 2.5, "better": "higher"}, {"name": "bad", "value": "x"}])
    assert _ev(listed).scores == {"perf": 2.5}
    keyed = _shared(scores={"perf": 2.5})
    assert _ev(keyed).scores == {"perf": 2.5}


def test_a_carried_q_is_kept_whatever_the_receivers_config():
    doc = _shared(q=0.9, tier="reported")
    assert _ev(doc).q == 0.9
    assert _ev(doc, {"reported": 0.6}).q == 0.9


def test_no_carried_q_takes_the_receivers_configured_q():
    doc = _shared(q=None, tier="reported")
    assert _ev(doc).q == TIER_Q["reported"]
    assert _ev(doc, {**TIER_Q, "reported": 0.6}).q == 0.6
    assert _ev(doc, {**TIER_Q, "verified": 0.6}).q == TIER_Q["reported"]


def test_a_local_run_is_unchanged_by_the_shared_reader():
    local = {"run": {"id": "run_l", "ended_at": "2026-09-20T11:00:00-07:00", "signals": [
        {"id": "s", "kind": "verdict", "name": "tests", "value": "pass", "observed_at": "2026-09-20T11:00:00-07:00",
         "tier": "reported"}]}}
    assert _ev(copy.deepcopy(local), {**TIER_Q, "reported": 0.6}).q == 0.6
    assert _ev(local).z == 1.0
