"""The docs check: every command shown in the skill, a guide topic, the README, the changelog's 0.5 section or a page
of `docs/` parses with the command line of 0.5 (plans/03-widen.md section 4.4).

A command in an `sh` block is run as it is shown, so it must parse whole: a missing required option, two options
that exclude each other or a value its option refuses fails. An inline code span names a command, so it must be one,
with only options it has and values they allow. A placeholder in capitals stands for a value. The commands of a group
whose lane has not built it yet (`route`, `ui`) are skipped while the group has no commands, and held to the parser
as soon as it has one. The texts carry no em dash, and every link of the README and the integration guide lands.
"""

from __future__ import annotations

import re
import shlex

import pytest

from doc_texts import (DOCS, NOT_OURS, OLD_DOCS, ROOT, VERSION, changelog_section, commands, parser, problems,
                       skipped, texts, waiting)
from loopmath.skill import guide

TEXTS = texts()


@pytest.mark.parametrize("name", sorted(TEXTS))
def test_every_command_shown_parses(name):
    top = parser()
    shown = commands(TEXTS[name])
    assert shown, f"{name} shows no loopmath command"
    bad = [problem for kind, command in shown for problem in problems(kind, command, top)]
    assert not bad, "\n".join(bad)


def test_the_check_finds_what_is_wrong():
    top = parser()
    assert problems("sh", "loopmath prior export --out shared.json --preview", top)  # two that exclude each other
    assert problems("sh", "loopmath prior state --candidate NAME", top)  # --about is required
    assert problems("sh", "loopmath next --experiment ID --nope", top)
    assert problems("sh", "loopmath prior state --about mood --candidate a", top)
    assert problems("inline", "loopmath next --nope", top)
    assert problems("inline", "loopmath next act --did adore", top)
    assert problems("inline", "loopmath rows next out.jsonl", top) == ["loopmath rows next out.jsonl: no such command"]
    assert not problems("sh", "loopmath prior state --about ABOUT --candidate NAME --value NUMBER --sd NUMBER", top)
    assert not problems("inline", "loopmath next act", top)  # an inline span may name a command alone


def test_only_groups_not_built_yet_are_skipped_and_the_skip_ends_when_one_is_built():
    top = parser()
    assert {shlex.split(command)[1] for _, command in skipped(top)} <= {"route", "ui"}
    assert not any(waiting(top, group) for group in ("experiment", "next", "record", "score", "describe", "prior",
                                                     "generate", "guide", "self"))
    if waiting(top, "route"):  # once route has a command, its commands are held like the others
        route = next(a for a in top._actions if a.dest == "group").choices["route"]
        route.add_subparsers(dest="command").add_parser("pick")
        assert not waiting(top, "route")
        assert problems("sh", "loopmath route pick --type TYPE", top)


def test_every_page_of_docs_is_checked_or_named_with_what_becomes_of_it():
    pages = {page.name for page in DOCS.glob("*.md")}
    checked = {name.split("/", 1)[1] for name in TEXTS if name.startswith("docs/")}
    assert "integration.md" in checked
    assert pages == checked | set(OLD_DOCS) | (NOT_OURS & pages), "a page that went leaves OLD_DOCS"


def test_the_changelog_starts_with_the_0_5_entry():
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert text.startswith(f"# Changelog\n\n## {VERSION} (")
    section = changelog_section()
    for topic in guide.GUIDES:
        assert f"`{topic}`" in section, topic


def test_the_skill_sends_the_agent_to_every_topic_and_names_no_old_one():
    skill = TEXTS["skill loopmath"]
    for topic in guide.GUIDES:
        assert f"`loopmath guide {topic}`" in skill, topic
    for old in set(guide.TOPICS) - set(guide.GUIDES):
        assert f"`loopmath guide {old}`" not in skill, old
    assert "`loopmath self status --json`" in skill and "`--help`" in skill


def test_no_text_or_example_file_has_an_em_dash():
    examples = sorted((DOCS / "examples" / "integration").iterdir())
    for name, text in [*TEXTS.items(), *((p.name, p.read_text(encoding="utf-8")) for p in examples)]:
        assert chr(0x2014) not in text, name


@pytest.mark.parametrize("page", ["README.md", "docs/integration.md"])
def test_every_link_lands(page):
    text = (ROOT / page).read_text(encoding="utf-8")
    links = [link.split("#", 1)[0] for link in re.findall(r"\]\(([^)\s]+)\)", text)]
    local = [link for link in links if link and not re.match(r"[a-z]+:", link)]
    assert local, page
    missing = [link for link in local if not ((ROOT / page).parent / link).exists()]
    assert not missing, missing
    anchors = [a for a in re.findall(r"\]\(#([^)]+)\)", text)]
    heads = {re.sub(r"[^\w\- ]", "", h).strip().lower().replace(" ", "-") for h in re.findall(r"^#+ (.+)$", text, re.M)}
    assert set(anchors) <= heads, set(anchors) - heads


def test_the_readme_links_the_integration_guide():
    assert "[Connecting your own agent runner](docs/integration.md)" in TEXTS["README.md"]
