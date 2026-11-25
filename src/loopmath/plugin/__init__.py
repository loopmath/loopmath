"""How a plugin joins loopmath: a Python entry point names it, and a host takes what it adds."""

from .host import Host, Plugin
from .known import KNOWN, install_command
from .load import GROUP, load_plugins

__all__ = ["GROUP", "Host", "KNOWN", "Plugin", "install_command", "load_plugins"]
