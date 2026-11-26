"""The docs check: every command shown in the skill, a guide topic, the README, the changelog's 0.5 section or a page
of `docs/` parses with the command line of 0.5.

A command in an `sh` block, or in an inline code span with anything after the command's name, is an invocation: it
must parse whole. A missing required option, two options that exclude each other, an unknown command or a value its
option refuses fails. An inline span of a command's name alone, such as `loopmath next act`, must name a command. A
placeholder in capitals stands for a value. The commands of a group that is not built yet (`route`, `ui`) are
skipped while the group has no commands, and held to the parser as soon as it has one. Only a page of `docs/` whose
line under the title marks it as about loopmath 0.4 is skipped. A plugin's page, and a plugin's README, are held to the
parser with that plugin attached. A file a command reads with `--answer` is written by
an earlier line. The texts carry no em dash, and every link of the README and the integration guide lands.
"""

from __future__ import annotations

import re
import shlex

import pytest

from doc_texts import (DOCS, NOT_OURS, PLUGIN_PAGES, ROOT, SH_BLOCK, VERSION, changelog_section, commands, historical,
                       parser, parser_for, plugin_parser, problems, skipped, subcommands, texts, waiting)
from loopmath.skill import guide

TEXTS = texts()


@pytest.mark.parametrize("name", sorted(TEXTS))
def test_every_command_shown_parses(name):
    top = parser_for(name)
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
    assert problems("inline", "loopmath prior bogus", top)  # an inline invocation parses whole
    assert problems("inline", "loopmath next --take --check", top)
    assert problems("inline", "loopmath next --experiment ID --check --candidate", top)
    assert problems("inline", "loopmath prior state --candidate NAME", top)
    assert not problems("sh", "loopmath prior state --about ABOUT --candidate NAME --value NUMBER --sd NUMBER", top)
    assert not problems("inline", "loopmath next act", top)  # an inline span may name a command alone
    assert not problems("inline", "loopmath record add", top)
    assert not problems("inline", "loopmath --version", top) and not problems("sh", "loopmath --help", top)
    assert problems("inline", "loopmath --nope", top)


def test_a_plugins_page_is_held_to_the_parser_with_that_plugin():
    from loopmath.plugin import KNOWN

    assert set(PLUGIN_PAGES) <= {page.name for page in DOCS.glob("*.md")}
    assert set(PLUGIN_PAGES.values()) <= set(KNOWN)
    command = "loopmath adapters adapt plugin-eval result.json --rows rows.jsonl"
    assert problems("sh", command, parser()) == [f"{command}: no such command"]  # not a command of the core
    adapters = plugin_parser("adapters")
    assert not problems("sh", command, adapters)
    assert problems("sh", command + " --nope", adapters)  # and held to the plugin's own options
    assert problems("sh", "loopmath prior state --candidate NAME", adapters)  # the core's commands are held as before
    assert "adapters" in subcommands(parser_for("docs/plugin-eval.md"))
    assert "adapters" in subcommands(parser_for("plugins/adapters/README.md"))
    assert "adapters" not in subcommands(parser_for("docs/integration.md"))


# Commands of 0.4 that moved, and a word of where each went.
MOVED = {"analyze": "adapters analyze", "graph": "adapters graph", "adapt": "adapters adapt",
         "onboard": "adapters onboard", "ocp migrate": "ocp-old migrate",
         "ocp validate": "python3 -m loopmath.ocp.conformance", "run import": "record add", "eval fit": "score fit",
         "fit": "self refit"}


def test_the_upgrade_table_maps_each_moved_command_and_every_0_5_command_it_names_parses():
    import importlib.util

    rows = [line.split("|")[1:3] for line in guide.guide_text("upgrade").splitlines() if line.startswith("| `")]
    assert rows
    for old, new in MOVED.items():
        cells = [right for left, right in rows if f"`{old}`" in left]
        assert cells and all(new in cell for cell in cells), (old, cells)
    top = plugin_parser("adapters", "ocp-old", "harness")
    for left, right in rows:
        for span in re.findall(r"`([^`]+)`", right):
            if span.startswith("-"):
                continue  # an option, named with its command
            if span.startswith("python3 -m "):
                assert importlib.util.find_spec(span.split()[2]) is not None, span
                continue
            command = span if span.startswith("loopmath ") else f"loopmath {span}"
            assert not problems("inline", command, top), (left, span, problems("inline", command, top))


def test_the_release_page_shows_each_command_the_release_check_runs_as_it_runs_it():
    script = (ROOT / "scripts" / "release-check.sh").read_text(encoding="utf-8").replace("\\\n", " ")
    ran = re.findall(r'^check "[^"]*" (loopmath [^\n]*)$', script, re.M)
    ran += re.findall(r"(loopmath score fit [^\n]*?) 2>&1", script)
    assert len(ran) >= 20 and any("--engine pymc" in line for line in ran)
    page = " ".join((DOCS / "release.md").read_text(encoding="utf-8").split())
    for line in ran:
        shown = re.sub(r'"\$work/[^"]*"', "FILE", re.sub(r'"\$root/([^"]*)"', r"\1", " ".join(line.split())))
        assert f"`{shown}`" in page, shown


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


def test_every_page_of_docs_is_checked_unless_it_is_marked_as_about_0_4():
    pages = {page.name for page in DOCS.glob("*.md")}
    checked = {name.split("/", 1)[1] for name in TEXTS if name.startswith("docs/")}
    marked = {page.name: historical(page) for page in DOCS.glob("*.md") if historical(page) is not None}
    assert "integration.md" in checked and "integration.md" not in marked
    assert pages == checked | set(marked) | (NOT_OURS & pages)
    assert all(fate.strip() for fate in marked.values())
    for name in marked:  # the mark is the line under the title, word for word; the title stays the first line
        lines = (DOCS / name).read_text(encoding="utf-8").splitlines()
        assert lines[0].startswith("# ") and lines[1].startswith("<!-- historical: "), name


def test_a_file_read_with_answer_is_written_by_an_earlier_line_of_the_same_text():
    for name, text in TEXTS.items():
        written = set()
        for block in SH_BLOCK.finditer(text):
            for line in block.group(1).splitlines():
                read = re.search(r"--answer (\S+)", line.split(" #", 1)[0])
                if read:
                    assert read.group(1) in written, f"{name}: {line.strip()} reads a file no line before writes"
                into = re.search(r" > (\S+)", line.split(" #", 1)[0])
                if into:
                    written.add(into.group(1))


def test_the_changelog_starts_with_the_0_5_entry():
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert text.startswith(f"# Changelog\n\n## {VERSION} (")
    section = changelog_section()
    for topic in guide.GUIDES:
        assert f"`{topic}`" in section, topic


# the guide topics of 0.4, which went with the old command line
OLD_TOPICS = ("onboard", "import", "plan", "record", "fit", "flow", "eval", "eval-record", "reference")


def test_the_skill_sends_the_agent_to_every_topic_and_names_no_old_one():
    skill = TEXTS["skill loopmath"]
    for topic in guide.GUIDES:
        assert f"`loopmath guide {topic}`" in skill, topic
    for old in OLD_TOPICS:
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
