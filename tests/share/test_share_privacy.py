"""The privacy test (design/0.1/08-lanes.md section 8, spec 03 section 7).

A store holds titles, paths, commands, session ids, commit shas, repo and org
names, task and run ids, labels, extension data, event references and free-text
reasons in every place an OCP v0.3 run can carry them. Neither `share --preview`
nor the file `share --out` writes may contain any of them.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from share_store import NOW, PLANTED, WORDS, planted_docs

from loopmath.belief.outcome import outcome_evidence
from loopmath.ocp import conformance
from loopmath.share.export import is_identifier, reduce_run, run_rule
from loopmath.types import Evidence


def _assert_clean(text: str) -> None:
    low = text.lower()
    leaked = {what: value for what, value in PLANTED.items() if value.lower() in low}
    assert not leaked, f"planted strings in the share: {sorted(leaked)}"
    words = [w for w in WORDS if w in low]
    assert not words, f"planted words in the share: {words}"


def test_session_ids_and_shas_are_hashed_even_where_identifiers_pass():
    """UUIDs and full commit shas look like identifiers; they are locators, so they never pass through."""
    doc = planted_docs()[0]
    sha, session = PLANTED["base commit"], PLANTED["claude session"]
    doc["run"]["configuration"]["workflow"]["id"] = sha
    doc["run"]["configuration"]["workflow"]["pieces"][0]["role"] = f"plan-{session}"
    doc["run"]["task"]["subtype"] = f"payments/{sha}"
    doc["run"]["task"]["features"]["lang"] = session
    for attempt in doc["attempts"]:
        attempt["vertex"] = session
        attempt["effort"] = sha.upper()
    doc["nodes"][0]["kind"] = sha[:40]
    reduced = reduce_run(doc, salt=b"k" * 32, evidence=outcome_evidence(doc, run_rule(doc), now=NOW),
                         rule=run_rule(doc), subtypes="guess")
    text = json.dumps(reduced).lower()
    assert sha not in text and session not in text
    assert reduced["run"]["task"]["subtype"].startswith("payments/h_")
    assert reduced["attempts"][0]["vertex"].startswith("h_")
    assert is_identifier("gpt-6-astra") and is_identifier("cfg_0123456789ab") and is_identifier("h_0123456789abcdef")


@pytest.mark.parametrize("subtype", ["payments/webhooks", "ahc/ahc001", "infra/ci/linux/arm64", "docs"])
def test_guess_keeps_a_short_category_subtype_readable(subtype):
    doc = planted_docs()[0]
    doc["run"]["task"]["subtype"] = subtype
    rule = run_rule(doc)
    reduced = reduce_run(doc, salt=b"k" * 32, evidence=outcome_evidence(doc, rule, now=NOW), rule=rule, subtypes="guess")
    assert reduced["run"]["task"]["subtype"] == subtype


def test_cost_basis_and_the_log_match_record(capsys):
    """Allocated keeps exactly the tier, whatever the source record holds; any other basis leaves no cost."""
    doc = planted_docs()[0]
    costs = [a["cost"] for a in doc["attempts"]]
    costs[0]["basis"] = "expected"
    del costs[2]["basis"]
    costs[3].update(basis="allocated", ext={})  # an allocated cost whose record was lost still says heuristic
    rule = run_rule(doc)
    reduced = reduce_run(doc, salt=b"k" * 32, evidence=outcome_evidence(doc, rule, now=NOW), rule=rule)
    shared = [a.get("cost") for a in reduced["attempts"]]
    assert shared[0] is None and shared[2] is None
    assert [c["basis"] for c in (shared[1], shared[3], shared[4])] == ["allocated", "allocated", "measured"]
    assert shared[1]["ext"]["dev.loopmath.logmatch"] == {"tier": "heuristic"}
    assert set(shared[1]["ext"]) == {"dev.loopmath.logmatch", "dev.loopmath.model_tokens"}
    assert shared[3]["ext"] == {"dev.loopmath.logmatch": {"tier": "heuristic"}}
    assert "ext" not in shared[4]
    _assert_clean(json.dumps(reduced))


T = {"input_tokens": 100, "cached_input_tokens": 2_000, "cache_creation_tokens": 30, "output_tokens": 40}


def _split(split):
    """The D71 split a single measured cost carrying `split` shares as."""
    doc = planted_docs()[0]
    doc["attempts"] = doc["attempts"][:1]
    doc["attempts"][0]["cost"]["ext"] = {"dev.loopmath.model_tokens": split}
    rule = run_rule(doc)
    reduced = reduce_run(doc, salt=b"k" * 32, evidence=outcome_evidence(doc, rule, now=NOW), rule=rule)
    _assert_clean(json.dumps(reduced))
    return reduced["attempts"][0]["cost"]["ext"]["dev.loopmath.model_tokens"]


@pytest.mark.parametrize("split, shared", [
    ({}, {}),  # more than one model, no split
    ({"gpt-6-astra": T, "unknown": T}, {"gpt-6-astra": T, "unknown": T}),
    ({"gpt-6-astra": {**T, "reasoning_tokens": 9, "requests": 2, "session": PLANTED["codex session"]}},
     {"gpt-6-astra": T}),
    # labels that reduce to one model id are summed; tokens with no usable label are unknown
    ({"Claude-Haiku-4-5": T, "claude-haiku-4-5": T}, {"haiku-4.5": {k: 2 * v for k, v in T.items()}}),
    ({"<synthetic>": T, "": T}, {"unknown": {k: 2 * v for k, v in T.items()}}),
    # a split without the D71 shape says only that more than one model ran
    ({"gpt-6-astra": T, "opus-5": {**T, "output_tokens": -1}}, {}),
    ({"gpt-6-astra": T, "opus-5": {**T, "output_tokens": 1.5}}, {}),
    ({"gpt-6-astra": {k: v for k, v in T.items() if k != "output_tokens"}}, {}),
    ({"gpt-6-astra": [100, 2_000, 30, 40]}, {}),
    ([["gpt-6-astra", T]], {}),
])
def test_model_token_split(split, shared):
    """Model ids and the four OCP token counts, nothing else."""
    assert _split(split) == shared


def test_model_token_split_hashes_a_private_label():
    (key,) = _split({PLANTED["model label"]: T})
    assert re.fullmatch(r"h_[0-9a-f]{16}", key)


def test_model_token_split_absent_means_one_model():
    doc = planted_docs()[0]
    rule = run_rule(doc)
    doc["attempts"][4]["cost"]["ext"] = {"com.acme.cost": PLANTED["ext value"]}
    reduced = reduce_run(doc, salt=b"k" * 32, evidence=outcome_evidence(doc, rule, now=NOW), rule=rule)
    assert "ext" not in reduced["attempts"][4]["cost"]


SHARED = {"session": PLANTED["codex session"], "attempts": ["att_impl_1", "att_impl_2"]}  # ingest's record


@pytest.mark.parametrize("source, shared", [
    ({"tier": "verified", "shared_session": SHARED}, {"tier": "verified", "shared_session": True}),
    ({"tier": "heuristic", "shared_session": SHARED}, {"tier": "heuristic", "shared_session": True}),
    ({"tier": "verified", "shared_session": True}, {"tier": "verified", "shared_session": True}),
    ({"tier": "reported", "shared_session": SHARED}, {"tier": "heuristic", "shared_session": True}),
    ({"shared_session": SHARED}, {"tier": "heuristic", "shared_session": True}),
    ({"tier": "verified", "shared_session": False}, {"tier": "heuristic"}),
    ({"tier": "verified", "shared_session": None}, {"tier": "heuristic"}),
    ({"tier": "verified", "shared_session": {}}, {"tier": "heuristic"}),
    ({"tier": "verified", "shared_session": 1}, {"tier": "heuristic"}),
    ({"tier": "verified", "shared_session": PLANTED["codex session"]}, {"tier": "heuristic"}),
    ({"tier": "verified", "shared_session": ["att_impl_1", "att_impl_2"]}, {"tier": "heuristic"}),
    ({"tier": "verified"}, {"tier": "heuristic"}),
])
def test_shared_session_is_a_bare_boolean(source, shared):
    """An allocated cost split from a shared session keeps its tier and `shared_session: true`; the session
    id and the attempt ids stay home, next to the planted path, clip, parts and reason."""
    doc = planted_docs()[0]
    rule = run_rule(doc)
    (cost,) = [a["cost"] for a in doc["attempts"] if a["cost"]["basis"] == "allocated"]
    del cost["ext"]["dev.loopmath.logmatch"]["tier"]
    cost["ext"]["dev.loopmath.logmatch"].update(source)
    reduced = reduce_run(doc, salt=b"k" * 32, evidence=outcome_evidence(doc, rule, now=NOW), rule=rule)
    (kept,) = [a["cost"]["ext"] for a in reduced["attempts"] if a["cost"]["basis"] == "allocated"]
    assert kept["dev.loopmath.logmatch"] == shared
    assert PLANTED["codex session"] not in json.dumps(reduced)


def test_reviewer_repro_allocated_cost_is_strict_ocp():
    """A repro: the OCP v0.3 examples, and solo with a heuristic allocated cost."""
    examples = Path(__file__).parents[2] / "spec" / "examples" / "v0.3"
    evidence = Evidence(z=1.0, q=1.0, tier="verified", scores={})

    def errors(doc):
        reduced = reduce_run(doc, salt=b"k" * 32, evidence=evidence, rule=run_rule(doc))
        return reduced, [(f.code, f.path) for f in conformance.validate_doc(reduced) if f.level == "error"]

    paths = sorted(examples.glob("*.ocp.json"))
    assert paths, "the OCP module's v0.3 examples"
    for path in paths:
        assert errors(json.loads(path.read_text(encoding="utf-8")))[1] == [], path.name
    allocated = json.loads((examples / "solo.ocp.json").read_text(encoding="utf-8"))
    allocated["attempts"][0]["cost"]["basis"] = "allocated"
    allocated["attempts"][0]["cost"]["ext"] = {"dev.loopmath.logmatch": {
        "tier": "heuristic", "session": PLANTED["codex session"], "clip": {"from": "2026-09-20T10:00:00-07:00"},
        "reason": PLANTED["logmatch reason"]}}
    reduced, found = errors(allocated)
    assert found == []
    assert reduced["attempts"][0]["cost"]["ext"] == {"dev.loopmath.logmatch": {"tier": "heuristic"}}
    # The per-model split passes the checker on a measured and an allocated cost, empty or not
    for basis, split in (("measured", {"gpt-6-astra": T, "unknown": T}), ("allocated", {})):
        allocated["attempts"][0]["cost"]["basis"] = basis
        allocated["attempts"][0]["cost"]["ext"]["dev.loopmath.model_tokens"] = split
        if basis == "measured":
            allocated["attempts"][0]["cost"]["ext"].pop("dev.loopmath.logmatch")
        reduced, found = errors(allocated)
        assert found == [] and reduced["attempts"][0]["cost"]["ext"]["dev.loopmath.model_tokens"] == split
