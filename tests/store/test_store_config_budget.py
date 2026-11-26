"""config.toml keys and rules (the research root) and budget spend."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest
from store_helpers import finished_doc, usual_config

from loopmath.store import config as C
from loopmath.store.budget import period_start
from loopmath.store.lock import atomic_write_json


def test_split_key_and_coerce():
    assert C.split_key('usual.bug_fix."acme/web.v2"') == ["usual", "bug_fix", "acme/web.v2"]
    assert C.split_key("usual.bug_fix.acme/web") == ["usual", "bug_fix", "acme/web"]
    assert C.coerce("models.allowed", "claude-opus-5-5, gpt-6-sol") == ["claude-opus-5-5", "gpt-6-sol"]
    assert C.coerce("budget.usd", "25") == 25
    assert C.coerce("research.sweep_dir", "123") == "123"  # research values stay strings, as given
    with pytest.raises(C.ConfigError):
        C.coerce("budget.usd", "lots")
    with pytest.raises(C.ConfigError):
        C.coerce("goal", "p42")
    with pytest.raises(C.ConfigError):
        C.coerce("outcome.q.verified", "0.3")


@pytest.mark.parametrize("key, value, expected", [("plan.time_budget_s", "12.5", 12.5), ("plan.exact_picks", "3", 3),
                                                  ("plan.exact_picks", "0", 0), ("plan.time_budget_s", "0", None),
                                                  ("plan.exact_picks", "2.5", None), ("plan.exact_picks", "-1", None),
                                                  ("plan.time_budget_s", "soon", None)])
def test_plan_keys_d59(key, value, expected):
    if expected is None:
        with pytest.raises(C.ConfigError):
            C.coerce(key, value)
    else:
        assert C.coerce(key, value) == expected


@pytest.mark.parametrize("value, ok", [("codex:gpt-6-luna", True), ("claude:claude-sonnet-5", True),
                                       ("command:my-labeler --fast", True), ("none", True),
                                       ("codex", False), ("claude:", False), ("gpt-6-luna", False), ("", False)])
def test_labeler_values_d39(value, ok):
    if ok:
        assert C.coerce("onboard.labeler", value) == value
    else:
        with pytest.raises(C.ConfigError):
            C.coerce("onboard.labeler", value)


def test_no_default_labeler_d39(tmp_path):
    conf = C.Config.load(tmp_path / "config.toml")
    assert conf.get("onboard.labeler", None) is None and conf.get("labeler", None) is None


@pytest.mark.parametrize("text, requires, score", [
    ("tests", ("tests",), None), ("tests+referee", ("tests", "referee"), None), ("merged", ("merge",), None),
    ("heldout_perf>=2400", (), ("heldout_perf", 2400.0, "higher")), ("runtime_s<=200", (), ("runtime_s", 200.0, "lower")),
    ("tests+perf>=10", ("tests",), ("perf", 10.0, "higher")),
])
def test_parse_rule(text, requires, score):
    rule = C.parse_rule(text)
    assert tuple(rule.requires) == requires
    if score is None:
        assert rule.score is None
    else:
        assert (rule.score.name, rule.score.target, rule.score.better) == score


def test_usual_lookup_d5(tmp_path):
    conf = C.Config.load(tmp_path / "config.toml")
    conf.set('usual.bug_fix."*"', "cfg_000000000001")
    conf.set('usual.bug_fix."acme/web"', "cfg_000000000002")
    conf.save()
    again = C.Config.load(tmp_path / "config.toml")
    assert again.usual("bug_fix", "acme/web") == "cfg_000000000002"
    assert again.usual("bug_fix", "other/repo") == "cfg_000000000001"
    assert again.usual("docs", "acme/web") is None


def test_toml_round_trip_with_both_readers(tmp_path):
    data = {"org": "acme", "budget": {"usd": 12.5, "period": "week"}, "models": {"allowed": ["a", "b"]},
            "usual": {"bug_fix": {"*": "cfg_000000000001", "acme/web": "cfg_000000000002"}},
            "rules": {"perf": C.rule_to_table(C.parse_rule("perf>=3", name="perf"))},
            "research": {"sweep_dir": "~/a b/c"}, "onboard": {"labeler": "codex:gpt-6-luna"}}
    text = C.dumps(data)
    assert C.loads(text) == data
    assert C._loads_subset(text) == data


def _finished(store, run, source, usd, started):
    store.import_run(finished_doc(run, source=source, usd=usd, started=started))


def test_period_start():
    wed = datetime(2026, 9, 23, 15, 0, tzinfo=timezone.utc)
    assert period_start("week", wed).date().isoformat() == "2026-09-21"
    assert period_start("month", wed).date().isoformat() == "2026-09-01"
    assert period_start("none", wed) is None


def test_configuration_round_trip_keeps_id(tmp_path):
    cfg = usual_config()
    atomic_write_json(tmp_path / "c.json", cfg.to_dict())
    assert json.loads((tmp_path / "c.json").read_text())["id"] == cfg.id
