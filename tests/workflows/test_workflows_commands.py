"""`loopmath workflows list|show|validate|diff`, the show page and package exports (spec 02 section 2)."""

from __future__ import annotations

import json
import re
import types
from pathlib import Path

import pytest

from loopmath.types import Setting
from loopmath.workflows.format import catalog
from loopmath.workflows.graphview import workflow_graph
from loopmath.workflows.ids import make_config

ROOT = Path(__file__).resolve().parents[2]
IMPL = Setting("claude-code", "claude-opus-5-5", "high")
REVIEW = Setting("codex", "gpt-6-astra", "xhigh")

MY_REVIEW = """\
id = "my_review"
title = "Implement, two reviewers"
artifacts = [{id = "issue", kind = "issue"}, {id = "diff", kind = "diff"}, {id = "v1", kind = "verdict"}, {id = "v2", kind = "verdict"}]
edges = ["issue -> implement", "implement -> diff", "diff -> r1", "diff -> r2", "r1 -> v1", "r2 -> v2"]

[[pieces]]
id = "implement"
role = "implementer"

[[pieces]]
id = "r1"
role = "reviewer"

[[pieces]]
id = "r2"
role = "reviewer"

[control]
budget_rounds = 2
rescue = "person"

[[control.gates]]
after = "r1"
on_fail = "implement"

[settings.implement]
harness = "claude-code"
model = "claude-opus-5-5"
effort = "high"

[settings.r1]
harness = "codex"
model = "gpt-6-astra"
effort = "xhigh"

[settings.r2]
harness = "claude-code"
model = "claude-fable-5-1"
effort = "high"
"""

BAD = """\
id = "bad"
edges = ["a -> b"]

[[pieces]]
id = "a"
role = "implementer"
"""


@pytest.fixture
def home(tmp_path):
    root = tmp_path / "store"
    (root / "workflows").mkdir(parents=True)
    (root / "workflows" / "mine.toml").write_text(MY_REVIEW, encoding="utf-8")
    (root / "workflows" / "bad.toml").write_text(BAD, encoding="utf-8")
    return root


def ir_config():
    return make_config(catalog()["implement_review"], {"implement": IMPL, "review": REVIEW})


# ------------------------------------------------------------------ show


def _page_data(page: str) -> dict:
    found = re.search(r'<script[^>]*id="data"[^>]*>(.*?)</script>', page, re.S)
    assert found, "the page embeds no data"
    return json.loads(found.group(1))


def test_workflow_graph_matches_fixture_format():
    cfg = ir_config()
    g = workflow_graph(cfg.workflow, cfg.settings, cfg)
    assert set(g) == {"config", "label", "nodes", "edges", "gates", "workflow", "title", "budget_rounds"}
    assert g["config"] == cfg.id and g["workflow"] == "implement_review" and g["budget_rounds"] == 3
    pieces = [n for n in g["nodes"] if n["kind"] == "piece"]
    assert [n["id"] for n in pieces] == ["implement", "review"]
    assert pieces[0]["setting"]["model"] == "claude-opus-5-5"
    assert {"issue", "diff"} <= {n["id"] for n in g["nodes"] if n["kind"] == "artifact"}
    assert {"from": "implement", "to": "diff"} in g["edges"]
    assert g["gates"] == [{"id": "g_review", "after": "review", "rule": "review_approve", "on_fail": "implement"}]
    wide = workflow_graph(catalog()["swarm"])
    assert wide["config"] is None and next(n for n in wide["nodes"] if n["id"] == "work")["width"] == 3


# ------------------------------------------------------------------ exports

def test_package_exports():
    import loopmath.workflows as wf
    from loopmath.workflows import infer as infer_module  # the OCP module's migrate imports the module this way
    from loopmath.workflows import infer_workflow, normalize_role

    assert isinstance(infer_module, types.ModuleType) and infer_module.infer_workflow is infer_workflow
    assert wf.catalog is catalog and callable(wf.config_id)
    assert normalize_role("Review") == "reviewer" and normalize_role("") == "" and normalize_role(None) is None
    with pytest.raises(AttributeError):
        wf.not_a_name  # noqa: B018


def test_normalize_role_agrees_with_the_belief():
    from loopmath.belief.forest import ROLE_WORDS, canonical_role
    from loopmath.workflows import normalize_role
    from loopmath.workflows.models import ROLE_ALIASES

    assert set(ROLE_ALIASES.values()) == set(ROLE_WORDS)  # every word folds onto the belief's vocabulary
    for word in [*ROLE_ALIASES, "Reviewer ", "Something"]:
        assert canonical_role(word) == normalize_role(word), word  # the belief folds through normalize_role
    assert normalize_role("Something") == "something"  # unknown words pass through
