"""What `self config` does: today's settings file, read and written by `store.config`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..store.config import KEYS, KNOWN_ROOTS, READ_ERRORS, Config, ConfigError, coerce, dumps, known_key, read_error
from ..store.config import split_key, unset_keys
from ..store.lock import store_lock

PAYLOAD = "loopmath.config/1"


class Unknown(ConfigError):
    """A key that loopmath does not read."""


def load(home: Path) -> Config:
    """The settings of a root folder. Raises ConfigError."""
    path = home / "config.toml"
    try:
        return Config.load(path)
    except READ_ERRORS as exc:
        raise ConfigError(read_error(path, exc)) from None


def unknown(key: str) -> str | None:
    """Why loopmath does not read a key, or None when it does."""
    if known_key(key):
        return None
    parts = split_key(key)
    if parts[0] not in KNOWN_ROOTS:
        return f"{parts[0]!r} is not a key loopmath reads (known: {', '.join(KNOWN_ROOTS)})"
    under = [k for k in KEYS if k.split(".")[0] == parts[0]] or [parts[0]]
    return f"{'.'.join(parts)!r} is not a key loopmath reads (known under {parts[0]}: {', '.join(under)})"


def in_file(held: Config, key: str) -> bool:
    """Whether the file itself sets a key."""
    node: Any = held.data
    for part in split_key(key):
        if not isinstance(node, dict) or part not in node:
            return False
        node = node[part]
    return True


def show(home: Path) -> dict[str, Any]:
    """Every setting, with the defaults."""
    held = load(home)
    merged = held.merged()
    return {"schema": PAYLOAD, "path": str(held.path), "config": merged, "unset": unset_keys(merged)}


def get(home: Path, key: str) -> dict[str, Any]:
    """One setting. A key that loopmath does not read has a `warning`."""
    held = load(home)
    found = {"schema": PAYLOAD, "key": key, "value": held.get(key), "set": in_file(held, key)}
    why = unknown(key)
    return {**found, "warning": why} if why else found


def put(home: Path, key: str, value: str) -> dict[str, Any]:
    """Set a key. Raises Unknown for a key that loopmath does not read; `null` takes such a key out of the file."""
    with store_lock(home):
        held = load(home)
        why = unknown(key)
        if why and not (value.strip() == "null" and in_file(held, key)):
            raise Unknown(f"{why}; nothing was written (loopmath self config get lists every key)")
        held.set(key, coerce(key, value))
        held.save()
        return {"schema": PAYLOAD, "key": key, "value": held.get(key), "set": in_file(held, key),
                "path": str(held.path)}


def drop(home: Path, key: str) -> dict[str, Any]:
    """Take a key out of the file, so that it has its default."""
    with store_lock(home):
        held = load(home)
        removed = in_file(held, key)
        if removed:
            held.set(key, None)
            held.save()
        return {"schema": PAYLOAD, "key": key, "removed": removed, "value": held.get(key), "path": str(held.path)}


def as_toml(value: Any) -> str:
    """A setting for people: a table as TOML, and anything else as it is written."""
    import json

    if isinstance(value, dict):
        return dumps(value).rstrip("\n")
    if value is None:
        return "(not set)"
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def text(found: dict[str, Any]) -> str:
    """Every setting, for people. What is not set is in a comment, so the text still reads as a settings file."""
    import textwrap

    out = as_toml(found["config"]).splitlines()
    if found["unset"]:
        out += ["", "# not set (loopmath self config set KEY VALUE sets one; <...> is a name of your choice):"]
        out += [f"#   {line}" for line in textwrap.wrap(", ".join(found["unset"]), 96, break_on_hyphens=False)]
    return "\n".join(out)
