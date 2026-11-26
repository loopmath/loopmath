"""The texts the docs check reads, and the commands they show, for the tests of `tests/docs`.

A text is checked when it is the skill, a guide topic of the new command line, the README, the 0.5 section of the
changelog, or a page of `docs/`. A page of `docs/` that is about loopmath 0.4 says so on the line under its title, with
what becomes of it (`HISTORICAL`), and only such a page is skipped.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import re
import shlex
from pathlib import Path

from loopmath.cmd.entry import GROUPS, parser
from loopmath.skill import guide
from loopmath.skill import install as inst

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
SH_BLOCK = re.compile(r"```sh\n(.*?)```", re.S)
INLINE = re.compile(r"`(loopmath [^`]+)`")
PLACEHOLDER = re.compile(r"[A-Z][A-Z_]*(\.\.\.)?")
VERSION = "0.5.0"

# The line under the title of a page of docs/ that is about loopmath 0.4: what becomes of it, and that the check
# skips it.
HISTORICAL = re.compile(r"# [^\n]*\n<!-- historical: this page is about loopmath 0\.4, and (?P<fate>[^<>]+?)\. "
                        r"The docs check of 0\.5 skips it\. -->\n")
NOT_OURS = {"error-rates.md"}  # written and checked with the study of error rates


def changelog_section(version: str = VERSION) -> str:
    """The section of CHANGELOG.md for a version, from its heading to the next."""
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    found = re.search(rf"^## {re.escape(version)} \(.*?(?=^## )", text, re.S | re.M)
    assert found, f"CHANGELOG.md has no section for {version}"
    return found.group(0)


def historical(page: Path) -> str | None:
    """What becomes of a page of docs/ that is about loopmath 0.4, as the line under its title says; None for any
    other page."""
    found = HISTORICAL.match(page.read_text(encoding="utf-8"))
    return found.group("fate") if found else None


def texts() -> dict[str, str]:
    """Each checked text by a name: the skill, each guide topic, the README, the changelog section, each page."""
    out = {f"skill {name}": inst.skill_text(name) for name in inst.SKILLS}
    out.update({f"guide {topic}": guide.guide_text(topic) for topic in guide.GUIDES})
    out["README.md"] = (ROOT / "README.md").read_text(encoding="utf-8")
    out[f"CHANGELOG.md {VERSION}"] = changelog_section()
    for page in sorted(DOCS.glob("*.md")):
        if page.name not in NOT_OURS and historical(page) is None:
            out[f"docs/{page.name}"] = page.read_text(encoding="utf-8")
    return out


def commands(text: str) -> list[tuple[str, str]]:
    """("sh" or "inline", the `loopmath ...` command) for each command in an sh block (continuations joined) or an
    inline code span, in text order. A `> FILE` after a command is the shell's, and is cut off."""
    found = []
    for block in SH_BLOCK.finditer(text):
        for n, line in enumerate(block.group(1).replace("\\\n", " ").splitlines()):
            line = line.split(" #", 1)[0].split(" > ", 1)[0].strip()
            if line.startswith("loopmath "):
                found.append((block.start() + n, "sh", line))
    outside = SH_BLOCK.sub(lambda m: " " * len(m.group(0)), text)
    found += [(m.start(), "inline", m.group(1)) for m in INLINE.finditer(outside)]
    return [(kind, command) for _, kind, command in sorted(found)]


def subcommands(p: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    for action in p._actions:
        if isinstance(action, argparse._SubParsersAction):
            return dict(action.choices)
    return {}


def walk(top: argparse.ArgumentParser, words: list[str]) -> tuple[list[str], argparse.ArgumentParser, list[str]]:
    """(the command chain, its parser, the words after it) for `loopmath WORDS`."""
    p, chain, words = top, [], list(words)
    while words and words[0] in subcommands(p):
        chain.append(words[0])
        p = subcommands(p)[words.pop(0)]
    return chain, p, words


def waiting(top: argparse.ArgumentParser, group: str) -> bool:
    """Whether a group is one whose commands are not built yet: it has none, and is no command itself."""
    p = subcommands(top).get(group)
    run = p.get_default("_run") if p is not None else None
    return p is not None and not subcommands(p) and getattr(run, "__name__", "") == "_missing"


def filled(p: argparse.ArgumentParser, words: list[str]) -> list[str]:
    """The words with each placeholder replaced by a value its option takes: the first choice, else 1."""
    flags = {s: a for a in p._actions for s in a.option_strings}
    out = []
    for i, word in enumerate(words):
        if PLACEHOLDER.fullmatch(word):
            action = flags.get(words[i - 1]) if i else None
            word = str(sorted(action.choices)[0]) if action is not None and action.choices else "1"
        out.append(word)
    return out


def problems(kind: str, command: str, top: argparse.ArgumentParser | None = None) -> list[str]:
    """What is wrong with one command a text shows. A command in an sh block, or an inline span with anything after
    the command's name, is an invocation: it must parse whole. An inline span of the name alone, such as
    `loopmath next act`, names a command: it must be one. `kind` is "sh" or "inline"."""
    top = top or parser()
    words = shlex.split(command)[1:]
    chain, p, rest = walk(top, words)
    if not chain:
        return [f"{command}: no such command"]
    if waiting(top, chain[0]) or (kind == "inline" and not rest):
        return []
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            p.parse_args(filled(p, rest))
    except SystemExit:
        return [f"{command}: {err.getvalue().strip().splitlines()[-1]}"]
    return []


def skipped(top: argparse.ArgumentParser | None = None) -> list[tuple[str, str]]:
    """(text, command) for each command of a group that is not built yet, which the check cannot hold yet."""
    top = top or parser()
    return [(name, command) for name, text in texts().items() for _, command in commands(text)
            if waiting(top, shlex.split(command)[1])]


__all__ = ["GROUPS", "ROOT", "DOCS", "HISTORICAL", "NOT_OURS", "VERSION", "texts", "commands", "problems", "skipped",
           "waiting", "historical", "changelog_section", "parser"]
