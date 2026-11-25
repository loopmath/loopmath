"""`self skill`: install, take away and show the skill that tells an agent how to use loopmath."""

from __future__ import annotations

from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    from ...skill.install import SCOPES, TARGET_CHOICES
    from ..entry import common

    parser = group.command("skill", status, "install, take away or show the skill for coding agents")
    parts = parser.add_subparsers(dest="part", metavar="part")
    for verb, said in (("install", "write the skill where the agents look for it"),
                       ("uninstall", "take away what install wrote")):
        part = parts.add_parser(verb, help=said)
        part.add_argument("--target", choices=TARGET_CHOICES, default="auto",
                          help="which agent (default: auto, those that are on this machine)")
        part.add_argument("--scope", choices=SCOPES, default="user", help="for you, or for a project (default: user)")
        part.add_argument("--dir", metavar="DIR", help="the project folder, for --scope project (default: this one)")
        if verb == "install":
            part.add_argument("--dry-run", action="store_true", help="say what would be written, and write nothing")
        part.set_defaults(_run=change, _name=f"self skill {verb}", verb=verb)
        common(part)
    shown = parts.add_parser("show", help="print the text of the skill")
    shown.set_defaults(_run=show, _name="self skill show")
    common(shown)


def change(args: Any, app: Any) -> int:
    """Install or take away the skill."""
    from ...selfcmd import skills
    from ..common import Stop, emit

    try:
        done = skills.apply(args.verb, args.target, args.scope, args.dir, getattr(args, "dry_run", False))
    except ValueError as exc:
        raise Stop(str(exc)) from None
    return emit(args, done, skills.text(done))


def show(args: Any, app: Any) -> int:
    """Print the text of the skill."""
    from ...skill.install import skill_text
    from ..common import emit

    text = skill_text("loopmath")
    return emit(args, {"schema": "loopmath.skill/3", "verb": "show", "text": text}, text)


def status(args: Any, app: Any) -> int:
    """Print where the skill is installed."""
    from ...selfcmd import doctor
    from ...skill.doctor import check_skill
    from ..common import emit

    found = check_skill(None, None, doctor.INSTALL)
    return emit(args, {"schema": "loopmath.skill/3", "verb": "status", "results": found["detail"]["places"],
                       "summary": found["summary"]}, found["summary"])
