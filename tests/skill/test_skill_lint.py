"""Spec 07: static checks on the packaged skill and the `loopmath guide` texts.

The skill is named for its folder, has a short description and may run only loopmath and the few
commands the guides show. Every `loopmath ...` command the skill, the guides and the README show names a
real command of `loopmath.cmd`, only flags that command has and only values its choices allow.
No example hands the shell a comparison it would read as a redirection. The texts carry no em dash
and none of the private names. (The reference topic, its flag checks and the `--target` probe went with
the old command line in 0.5.)
"""

from __future__ import annotations

import re

import pytest

from loopmath.skill import install as inst
from skill_texts import ROOT, PLACEHOLDER, commands, frontmatter, parser, texts, walk, words

SOURCES = [*texts(), "README.md"]


def _text(source: str) -> str:
    return (ROOT / source).read_text(encoding="utf-8") if source == "README.md" else texts()[source]


@pytest.mark.parametrize("name", inst.SKILLS)
def test_the_skill_has_its_folder_name_a_short_description_and_its_tools(name):
    text = inst.skill_text(name)
    meta = frontmatter(text)
    assert meta["name"] == name
    desc = meta["description"]
    assert 0 < len(desc) <= 1024 and "loopmath" in desc, desc
    assert meta["allowed-tools"].split(", ")[0] == "Bash(loopmath:*)", meta["allowed-tools"]
    body = text.split("---\n", 2)[2]
    assert "`loopmath guide`" in body and "`--help`" in body


@pytest.mark.parametrize("source", SOURCES)
def test_every_command_shown_parses(source):
    top = parser()
    shown = [c for _, c in commands(_text(source))]
    assert shown, f"{source} shows no loopmath command"
    problems = []
    for command in shown:
        chain, p, rest = walk(top, words(command))
        if rest and rest[0].startswith("<"):
            continue  # the README's `loopmath <command> --help`
        if not chain and not (rest and rest[0].startswith("--")):
            problems.append(f"{command}: no such command")
            continue
        flags = {s: a for a in p._actions for s in a.option_strings}
        for i, w in enumerate(rest):
            if not w.startswith("--"):
                continue
            action = flags.get(w)
            if action is None:
                problems.append(f"{command}: `loopmath {' '.join(chain)}` has no {w}")
            elif w == "--help" and source != "README.md":
                problems.append(f"{command}: an agent never runs --help")
            elif action.choices and i + 1 < len(rest) and not PLACEHOLDER.fullmatch(rest[i + 1]) \
                    and rest[i + 1] not in action.choices:
                problems.append(f"{command}: {w} {rest[i + 1]} is not one of {sorted(action.choices)}")
    assert not problems, "\n".join(problems)


def test_no_text_names_a_retired_skill_or_command():
    for name, text in texts().items():
        assert not re.findall(r"`(loopmath-[a-z-]+)`", text), name
        assert "loopmath plan " not in text and "loopmath plan`" not in text, name


TOOLS = {"Bash(loopmath:*)", "Bash(git rev-parse:*)", "Bash(git remote get-url:*)", "Bash(open:*)", "Bash(xdg-open:*)"}


def test_the_skill_allows_only_loopmath_git_reads_and_open_and_no_text_names_a_web_tool():
    """The skill may run loopmath, read git and open a page without a prompt; nothing else, and never the web."""
    for name in inst.SKILLS:
        assert set(frontmatter(inst.skill_text(name))["allowed-tools"].split(", ")) <= TOOLS, name
    for name, text in texts().items():
        assert not re.search(r"\b(WebFetch|WebSearch|curl|wget)\b|https?://", text), name


def test_no_em_dash_or_private_name():
    em_dash = "\u2014"
    names_file = ROOT / "scripts" / "private-names.txt"
    private = None
    if names_file.is_file():
        names = [ln.strip() for ln in names_file.read_text(encoding="utf-8").splitlines()
                 if ln.strip() and not ln.lstrip().startswith("#")]
        private = re.compile(r"\b(?:" + "|".join(re.escape(n) for n in names) + r")\b", re.I) if names else None
    for name, text in texts().items():
        assert em_dash not in text, name
        if private:
            assert not private.search(text), f"{name} names a private name"


def _shell_snippets(text: str) -> list[str]:
    """Everything a reader may paste into a shell: sh block lines, and inline spans that are a
    `loopmath ...` command or start with a flag."""
    found = []
    for block in re.findall(r"```sh\n(.*?)```", text, re.S):
        found += [ln.split("#", 1)[0] for ln in block.replace("\\\n", " ").splitlines()]
    found += [s for s in re.findall(r"`([^`\n]+)`", text) if s.startswith(("loopmath ", "--"))]
    return [s.strip() for s in found if s.strip()]


# `<` or `>` inside a word, outside quotes: the shell takes it as a redirection and the word
# is cut there. A placeholder (`<command>`) and a spaced redirect (`> rec.json`) are fine.
IN_WORD_REDIRECT = re.compile(r"[\w\])][<>]=?[\w.]")


@pytest.mark.parametrize("source", SOURCES)
def test_no_example_hands_the_shell_a_comparison(source):
    bad = [s for s in _shell_snippets(_text(source))
           if IN_WORD_REDIRECT.search(re.sub(r"'[^']*'|\"[^\"]*\"", "''", s))]
    assert not bad, "quote these, the shell would redirect: " + " | ".join(bad)
