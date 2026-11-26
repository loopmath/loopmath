"""`guide [TOPIC]`: the topics, or the text of one, for an agent to read and follow. It reads no log and writes nothing."""

from __future__ import annotations

from typing import Any

SCHEMA = "loopmath.guide/1"


def add(group: Any) -> None:
    """Make the group a command."""
    parser = group.default(run)
    parser.add_argument("topic", nargs="?", metavar="TOPIC", help="the topic to print (default: list the topics)")


def run(args: Any, app: Any) -> int:
    """Print the topics, or one topic's text."""
    from ...output import EXIT_NOT_FOUND
    from ...skill.guide import GUIDE_FOLLOW, GUIDES, guide_listing, guide_text
    from ..common import Stop, emit

    if args.topic is None:
        topics = [{"name": name, "when": when} for name, when in GUIDES.items()]
        return emit(args, {"schema": SCHEMA, "topics": topics, "follow": GUIDE_FOLLOW}, guide_listing())
    try:
        text = guide_text(args.topic)
    except KeyError:
        raise Stop(f"there is no guide {args.topic!r}", EXIT_NOT_FOUND, f"the topics are {', '.join(GUIDES)}. "
                   f"{GUIDE_FOLLOW}") from None
    return emit(args, {"schema": SCHEMA, "topic": args.topic, "text": text}, text)
