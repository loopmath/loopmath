"""loopmath's own plugins, and the one command that installs one."""

from __future__ import annotations

import shlex
import sys
from typing import Iterable

KNOWN = {  # by name: the package, and what it is for
    "adapters": ("loopmath-adapters", "read the logs of other tools"),
    "harness": ("loopmath-harness", "tune a harness"),
    "ocp-old": ("loopmath-ocp-old", "read OCP 0.1 and 0.2"),
    "research": ("loopmath-research", "the older fits, and the tools that build the shipped priors"),
}


def install_command(package: str, installer: str, beside: Iterable[str] = ()) -> str:
    """The command that installs a plugin's package where loopmath is. `installer` is how loopmath was installed: "uv",
    "pipx" or "pip". `beside` are the packages of the plugins that are there; uv drops those its command does not name."""
    if installer == "uv":
        return " ".join(["uv tool install loopmath", *(f"--with {shlex.quote(p)}" for p in sorted({package, *beside}))])
    if installer == "pipx":
        return f"pipx inject loopmath {package}"
    return f"{shlex.quote(sys.executable)} -m pip install {package}"
