"""The host: what a plugin is given, and where everything that plugins add is kept."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

NAME = re.compile(r"[a-z][a-z0-9]*(-[a-z0-9]+)*")


@dataclass(frozen=True)
class Plugin:
    """A plugin that is installed: its name, the package it is in, and what it added, as keys of `Host.added`. `why` says
    why it is not used, and is None when it is. `ready` holds its commands that are set up."""

    name: str
    package: str | None = None
    version: str | None = None
    added: tuple[tuple[str, ...], ...] = ()
    why: str | None = None
    ready: dict[tuple[str, ...], Any] = field(default_factory=dict, compare=False, repr=False)


class Host:
    """A `PluginHost`. `added` holds what was added, under `("command", group, name)`, `("generator", name)` or
    `("adapter", name)`. A factory of a generator or of an adapter is called with nothing."""

    def __init__(self) -> None:
        self.added: dict[tuple[str, ...], Any] = {}
        self.plugins: list[Plugin] = []
        self.warnings: list[dict[str, Any]] = []

    def add_command(self, group: str, name: str, add: Any) -> None:
        """A command in a group; a group that is not there is made. `add(parser)` gets the command's own `argparse`
        parser, adds its options, and gives the function to run: `run(args, app)`, which gives an exit code. The first
        line of `add`'s docstring is the command's help."""
        self._put(("command", group, name), add)

    def add_generator(self, name: str, factory: Any) -> None:
        """A way to propose candidates: `factory()` gives a `Generator` of `loopmath.contracts.interfaces`."""
        self._put(("generator", name), factory)

    def add_adapter(self, name: str, factory: Any) -> None:
        """A reader of another tool's logs. The core keeps it, and calls none."""
        self._put(("adapter", name), factory)

    def owner(self, key: tuple[str, ...]) -> str:
        """The name of the plugin that added something."""
        return next((p.name for p in self.plugins if key in p.added), "?")

    def take(self, own: "Host") -> tuple[tuple[str, ...], ...]:
        """Take what a plugin put into a host of its own: all of it, or nothing when a name is wrong or taken."""
        both = Host()
        both.added = dict(self.added)
        for (kind, *names), what in own.added.items():
            {"command": both.add_command, "generator": both.add_generator, "adapter": both.add_adapter}[kind](*names, what)
        self.added = both.added
        return tuple(own.added)

    def _put(self, key: tuple[str, ...], what: Any) -> None:
        for name in key[1:]:
            if not isinstance(name, str) or not NAME.fullmatch(name):
                raise ValueError(f"{key[0]} {name!r}: a name is lower case letters and digits, with single hyphens "
                                 "between")
        if key in self.added:
            raise ValueError(f"{' '.join(key)} is there already")
        if not callable(what):
            raise ValueError(f"{' '.join(key)}: a function is needed, got {type(what).__name__}")
        self.added[key] = what
