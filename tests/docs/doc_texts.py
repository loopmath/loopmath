"""The texts the docs check reads, and the commands they show, for the tests of `tests/docs`.

A text is checked when it is the skill, a guide topic of the new command line, the README, the 0.5 section of the
changelog, a page of `docs/`, or the README of one of loopmath's own plugins. A page of `docs/` that is about loopmath
0.4 says so on the line under its title, with what becomes of it (`HISTORICAL`), and only such a page is skipped. A
page of a plugin (`PLUGIN_PAGES`) and a plugin's README are checked with that plugin attached (`parser_for`).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import re
import shlex
from pathlib import Path
from typing import Any

from loopmath.cmd.entry import GROUPS, parser
from loopmath.skill import guide
from loopmath.skill import install as inst

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
SH_BLOCK = re.compile(r"```sh\n(.*?)```", re.S)
INLINE = re.compile(r"`(loopmath [^`]+)`")
PLACEHOLDER = re.compile(r"[A-Z][A-Z_]*(\.\.\.)?")
VERSION = "0.5.2"

# The line under the title of a page of docs/ that is about loopmath 0.4: what becomes of it, and that the check
# skips it.
HISTORICAL = re.compile(r"# [^\n]*\n<!-- historical: this page is about loopmath 0\.4, and (?P<fate>[^<>]+?)\. "
                        r"The docs check of 0\.5 skips it\. -->\n")
NOT_OURS = {"error-rates.md"}  # written and checked with the study of error rates

# The pages of docs/ that belong to a plugin of loopmath's own, by the plugin. Their commands are the plugin's, beside
# the core's, so they are held to the parser with that plugin attached. A plugin's packages are put on the path from
# plugins/ in the repository, as a clone installs them: the adapters plugin needs the research plugin.
PLUGIN_PAGES = {"adapters.md": "adapters", "graph.md": "adapters", "plugin-eval.md": "adapters", "harness.md": "harness"}
NEEDS = {"adapters": ("adapters", "research")}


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
    for readme in sorted((ROOT / "plugins").glob("*/README.md")):
        out[f"plugins/{readme.parent.name}/README.md"] = readme.read_text(encoding="utf-8")
    return out


def _plugins(names: tuple[str, ...]) -> Any:
    """The `plugins` factory of an application that loads plugins of loopmath's own from plugins/ in the repository."""
    import sys
    from importlib.metadata import EntryPoint

    from loopmath.plugin import load_plugins

    for need in (need for name in names for need in NEEDS.get(name, (name,))):
        src = str(ROOT / "plugins" / need / "src")
        if src not in sys.path:
            sys.path.append(src)
    points = [EntryPoint(name, f"loopmath_{name.replace('-', '_')}:join", "loopmath.plugins") for name in names]
    return lambda: load_plugins(points)


def plugin_parser(*names: str) -> argparse.ArgumentParser:
    """The whole parser with plugins of loopmath's own attached, loaded from plugins/ in the repository."""
    from loopmath.app import build
    from loopmath.cmd.self.plugins import attach

    made = parser()
    warnings = attach(made, build({"plugins": _plugins(names)}))
    assert not warnings, warnings
    return made


def run_page(lines: list[str], home: Path, *plugins: str) -> list[tuple[str, int, str]]:
    """Run `loopmath` lines of a page in order, as a user runs them: in the current folder, each on its own
    application with those plugins attached and the log under `home`. (line, exit code, what it printed) for each."""
    from loopmath.app import build
    from loopmath.cmd.entry import main

    out = []
    for line in lines:
        words = shlex.split(line, comments=True)
        assert words[0] == "loopmath", line
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
            try:
                code = main(words[1:], build({"plugins": _plugins(plugins)}, home=home))
            except SystemExit as stop:
                code = stop.code
        out.append((line, code, printed.getvalue()))
    return out


def block_after(text: str, marker: str, language: str = "sh") -> str:
    """The first fenced block in `language` after `marker` in `text`."""
    found = re.compile(rf"^```{language}\n(.*?)^```", re.S | re.M).search(text, text.index(marker))
    assert found, (marker, language)
    return found.group(1)


def parser_for(name: str) -> argparse.ArgumentParser:
    """The parser a checked text is held to, by its name in `texts()`: for a page of a plugin or a plugin's README, the
    whole parser with that plugin attached; for any other, the core's."""
    if name.startswith("plugins/"):
        return plugin_parser(name.split("/")[1])
    if name.startswith("docs/") and name[len("docs/"):] in PLUGIN_PAGES:
        return plugin_parser(PLUGIN_PAGES[name[len("docs/"):]])
    return parser()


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
    if words and words[0].startswith("-"):  # an option of loopmath itself, such as `loopmath --version`
        err = io.StringIO()
        try:
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                top.parse_args(words)
        except SystemExit as stop:
            return [] if stop.code == 0 else [f"{command}: {err.getvalue().strip().splitlines()[-1]}"]
        return []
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


__all__ = ["GROUPS", "ROOT", "DOCS", "HISTORICAL", "NOT_OURS", "PLUGIN_PAGES", "VERSION", "texts", "commands",
           "problems", "skipped", "subcommands", "waiting", "historical", "changelog_section", "parser", "parser_for",
           "plugin_parser", "walk", "run_page", "block_after"]
