"""`config get` lists every key loopmath reads; `config set` refuses a key it does not read (exit 2)."""

from __future__ import annotations


from loopmath.store import config as C


def test_known_key():
    for key in ("rescue", "rescue.decay", "outcome.q.verified", "outcome.q", "rules.perf", 'usual.bug_fix."a/b"',
                "usual.feature", "usual_meta.bug_fix.web", "features.size", "features.size.edges",
                "features.min_tasks", "efforts.codex", "onboard.labeler", "labeler", "research.e0_corpus"):
        assert C.known_key(key), key
    for key in ("nosuch", "nosuch.key", "budget.usdd", "onboard.labeller", "rescue.kind.x", "research.other"):
        assert not C.known_key(key), key


def test_unset_keys():
    unset = C.unset_keys(C.Config(C.Path("x")).merged())
    assert "onboard.labeler" in unset and "org" in unset and "features.<key>.<field>" in unset
    assert "goal" not in unset and "outcome.q.<tier>" not in unset and "labeler" not in unset
    unset = C.unset_keys({"features": {"min_tasks": 4}, "onboard": {"labeler": "none"}})
    assert "features.<key>.<field>" in unset and "features.min_tasks" not in unset
    assert "onboard.labeler" not in unset and "onboard.skip" in unset
    assert "features.<key>.<field>" not in C.unset_keys({"features": {"size": {"kind": "number"}}})
