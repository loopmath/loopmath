"""`route task-types`: the task types, and the task features of the root folder (today's `task-types`)."""

from __future__ import annotations

from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    group.command("task-types", run, "list the task types and the task features")


def run(args: Any, app: Any) -> int:
    """Print the types and features."""
    import sys

    from ...store.config import Config, ConfigError
    from ...taskmodel import task_types_payload
    from ..common import emit

    features = subtypes = None
    if app.home is not None:
        try:  # the declared features, read without making anything
            conf = Config.load(app.home / "config.toml")
        except ConfigError as exc:
            print(f"warning: {exc}; showing the built-in features", file=sys.stderr)
        else:
            features, subtypes = conf.features_or_builtin(), conf.get("subtypes")
    payload = task_types_payload(subtypes, features)
    lines = [f"{t['id']:<10} {t['description']}" for t in payload["types"]] + [""]
    for f in payload["features"]:
        values = "|".join(f["values"]) or "free text"
        scope = f"({', '.join(f['types'])} only)" if f.get("types") else ""
        lines.append((f"--feature {f['key']}=<{values}>  " + " ".join(x for x in (f["description"], scope) if x))
                     .rstrip())
    lines.append(f"--horizon <8h|90m|seconds|none>  {payload['horizon']['description']}")
    return emit(args, payload, "\n".join(lines))
