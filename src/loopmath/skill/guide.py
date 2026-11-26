"""`loopmath guide [TOPIC]`: the instructions for each thing a customer wants, for an agent to read and follow.

The one installed skill (`skills/loopmath/SKILL.md`) sends the agent here, so the instructions always match the
installed loopmath. Each topic is a packaged file in `guides/`. Read only: it needs no store and writes nothing, so
this module imports nothing from the rest of loopmath.

`GUIDES` are the topics of the command line (`loopmath.cmd`, group `guide`).
"""

from __future__ import annotations

from importlib import resources

# Each topic of 0.5, with one line on when to read it, in the order `loopmath guide` lists them.
GUIDES = {
    "check": "is a new config better than the one you run, or as good and cheaper: the whole loop, start here",
    "frontier": "many configs, such as models by efforts: which is best for the goal and the budget",
    "improve": "let a loop improve a config: propose edits, run them, keep what helps, go on from there",
    "late-scores": "scores that come hours or days after the run, several judges, and corrections",
    "judges": "judge tools: each judge's bias and noise, judge studies, and forms for a person to score",
    "live": "live work: pick a config for the task at hand, and record what happened",
    "pipeline": "the verdict as a step in a build pipeline: a new experiment from an old one, and the exit status",
    "from-scores": "start from scores the candidates had before the experiment, or state what you know",
    "upgrade": "moving from loopmath 0.4: import the old root folder and go on",
    "files": "every file and line the guides name: the input, the row, the score line, the answers, the exit codes",
}
GUIDE_FOLLOW = "Run `loopmath guide <topic>` and follow it."


def guide_text(topic: str) -> str:
    """One topic's text, as packaged. KeyError on another name."""
    if topic not in GUIDES:
        raise KeyError(topic)
    return resources.files("loopmath.skill").joinpath("guides", f"{topic}.md").read_text(encoding="utf-8")


def guide_listing() -> str:
    """What `loopmath guide` alone prints: each topic with when to read it, then how to read one."""
    width = max(map(len, GUIDES))
    rows = [f"  {name:<{width}}  {when}" for name, when in GUIDES.items()]
    return "loopmath guides, one for each thing you want:\n\n" + "\n".join(rows) + f"\n\n{GUIDE_FOLLOW}\n"

