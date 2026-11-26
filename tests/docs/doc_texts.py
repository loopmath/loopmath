"""The texts the docs check reads, and the commands they show, for the tests of `tests/docs`.

A text is checked when it is the skill, a guide topic of the new command line, the README, the 0.5 section of the
changelog, or a page of `docs/`. A page of `docs/` that is written for the old command line is named in `OLD_DOCS`,
with what becomes of it, until wave C moves or removes it (plans/03-widen.md section 5).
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

# The pages of docs/ for the old command line, and what wave C does with each. Each is read by old tests.
OLD_DOCS = {
    "adapters.md": "leaves with the adapters plugin",
    "dspy.md": "leaves with the adapters plugin",
    "eval-recording.md": "becomes a section of `loopmath guide judges` or goes; its study members are the score lane's",
    "eval.md": "goes: `loopmath guide judges` takes its place",
    "frontier.md": "goes: `loopmath guide frontier` takes its place",
    "graph.md": "leaves with the adapters plugin",
    "harness.md": "leaves with the harness plugin",
    "plugin-eval.md": "leaves with the plugins",
    "release.md": "the release lane rewrites it",
    "screen.md": "goes: `loopmath guide improve` takes its place",
}
NOT_OURS = {"error-rates.md"}  # its lane writes it


def changelog_section(version: str = VERSION) -> str:
    """The section of CHANGELOG.md for a version, from its heading to the next."""
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    found = re.search(rf"^## {re.escape(version)} \(.*?(?=^## )", text, re.S | re.M)
    assert found, f"CHANGELOG.md has no section for {version}"
    return found.group(0)


def texts() -> dict[str, str]:
    """Each checked text by a name: the skill, each guide topic, the README, the changelog section, each page."""
    out = {f"skill {name}": inst.skill_text(name) for name in inst.SKILLS}
    out.update({f"guide {topic}": guide.guide_text(topic) for topic in guide.GUIDES})
    out["README.md"] = (ROOT / "README.md").read_text(encoding="utf-8")
    out[f"CHANGELOG.md {VERSION}"] = changelog_section()
    for page in sorted(DOCS.glob("*.md")):
        if page.name not in OLD_DOCS and page.name not in NOT_OURS:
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
    """Whether a group is one whose lane has not built its commands yet: it has none, and is no command itself."""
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
    """What is wrong with one command a text shows. A command in an sh block is run as it is, so it must parse whole.
    An inline span names a command: it must be one, with only flags it has and values they allow."""
    top = top or parser()
    words = shlex.split(command)[1:]
    chain, p, rest = walk(top, words)
    if not chain:
        return [f"{command}: no such command"]
    if waiting(top, chain[0]):
        return []
    if kind == "sh":
        err = io.StringIO()
        try:
            with contextlib.redirect_stderr(err):
                p.parse_args(filled(p, rest))
        except SystemExit:
            return [f"{command}: {err.getvalue().strip().splitlines()[-1]}"]
        return []
    out, flags = [], {s: a for a in p._actions for s in a.option_strings}
    for i, word in enumerate(rest):
        if not word.startswith("--"):
            continue
        action = flags.get(word)
        if action is None:
            out.append(f"{command}: `loopmath {' '.join(chain)}` has no {word}")
        elif action.choices and i + 1 < len(rest) and not PLACEHOLDER.fullmatch(rest[i + 1]) \
                and rest[i + 1] not in action.choices:
            out.append(f"{command}: {word} {rest[i + 1]} is not one of {sorted(action.choices)}")
    return out


def skipped(top: argparse.ArgumentParser | None = None) -> list[tuple[str, str]]:
    """(text, command) for each command of a group that is not built yet, which the check cannot hold yet."""
    top = top or parser()
    return [(name, command) for name, text in texts().items() for _, command in commands(text)
            if waiting(top, shlex.split(command)[1])]


__all__ = ["GROUPS", "ROOT", "DOCS", "OLD_DOCS", "NOT_OURS", "VERSION", "texts", "commands", "problems", "skipped",
           "waiting", "changelog_section", "parser"]
