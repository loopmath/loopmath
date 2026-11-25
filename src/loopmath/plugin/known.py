"""loopmath's own plugins, and the one command that installs one."""

from __future__ import annotations

import re
import shlex
import sys
from typing import Iterable, NamedTuple


class Known(NamedTuple):
    """A plugin of loopmath's own: its package, what it is for, and whether the package is published. Until it is, nobody
    is told to install it, since anybody could publish something under that name."""

    package: str
    says: str
    published: bool


KNOWN = {  # by name
    "adapters": Known("loopmath-adapters", "read the logs of other tools", published=False),
    "harness": Known("loopmath-harness", "tune a harness", published=False),
    "ocp-old": Known("loopmath-ocp-old", "read OCP 0.1 and 0.2", published=False),
    "research": Known("loopmath-research", "the older fits, and the tools that build the shipped priors", published=False),
}


def normal(package: str | None) -> str:
    """The name of a package as an index compares it."""
    return re.sub(r"[-_.]+", "-", package or "").lower()


def install_command(package: str, installer: str, beside: Iterable[str] = ()) -> str:
    """The command that installs a plugin's package where loopmath is. `installer` is how loopmath was installed: "uv",
    "pipx" or "pip". `beside` are the packages of the plugins that are there; uv drops those its command does not name."""
    if installer == "uv":
        return " ".join(["uv tool install loopmath", *(f"--with {shlex.quote(p)}" for p in sorted({package, *beside}))])
    if installer == "pipx":
        return f"pipx inject loopmath {package}"
    return f"{shlex.quote(sys.executable)} -m pip install {package}"
