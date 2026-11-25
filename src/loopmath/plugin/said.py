"""The warnings about plugins. This is imported when there is one to give, so that help loads no contracts."""

from __future__ import annotations

from ..contracts import warnings

BROKEN = warnings.register("plugin_broken", "plugin {plugin} is not used: {why}",
                           "Update it, or uninstall its package. `loopmath self plugins list` shows every plugin.")
COMMAND = warnings.register("plugin_command", "command {command} of plugin {plugin} does not work: {why}",
                            "Update the plugin, or uninstall its package.")
UNREADABLE = warnings.register("plugin_unreadable", "what {where} says of its plugins cannot be read: {why}",
                               "Install that package again, or uninstall it.")

make = warnings.make
