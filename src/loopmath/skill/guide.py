"""`loopmath guide [TOPIC]`: the instructions for each thing a customer wants, for an agent to read and follow.

The one installed skill (`skills/loopmath/SKILL.md`) sends the agent here, so the instructions always match the
installed loopmath. Each topic is a packaged file in `guides/`. Read only: it needs no store and writes nothing, so
this module imports nothing from the rest of loopmath.

`GUIDES` are the topics of the command line of 0.5 (`loopmath.cmd`, group `guide`). `TOPICS` and the functions after
them are the guide of the old command line (`cli_registry.py`), with their own files in the same folder; they go when
the old command line goes (plans/03-widen.md section 5.2).
"""

from __future__ import annotations

import argparse
import sys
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


# The guide of the old command line, until it goes. Each topic, in the order the old `loopmath guide` lists them.
TOPICS = {
    "onboard": "set up, start or try loopmath from the user's Claude Code and Codex history, or loopmath has no runs yet",
    "import": "OCP files or a folder of finished runs to bring into loopmath",
    "plan": "a task to do: pick its workflow, models and effort, then start the run",
    "record": "a task is done: record the run and show its receipt, or judge a pair blind",
    "fit": "update the fit, say what loopmath learned, or the fit is not usable",
    "flow": "an experiment on a fixed multi-step workflow: set it up, run its arms, record them, read the verdicts",
    "eval": "outputs scored on a rubric by model judges and people: fit, judges, value, labels (experimental)",
    "eval-record": "write each run and judge call of a scored pipeline in the files eval reads (experimental)",
    "reference": "every command, flag, JSON field and exit code the guides use",
}
FOLLOW = "Run `loopmath guide <topic>` and follow it."
EXIT_UNKNOWN = 2  # the CLI's "not found"


def text(topic: str) -> str:
    """One topic's text, as packaged. KeyError on another name."""
    if topic not in TOPICS:
        raise KeyError(topic)
    return resources.files("loopmath.skill").joinpath("guides", f"{topic}.md").read_text(encoding="utf-8")


def listing() -> str:
    """What `loopmath guide` alone prints: each topic with when to use it, then how to read one."""
    width = max(map(len, TOPICS))
    rows = [f"  {name:<{width}}  {when}" for name, when in TOPICS.items()]
    return "loopmath guides, one per job, and the command reference:\n\n" + "\n".join(rows) + f"\n\n{FOLLOW}\n"


def command(args: argparse.Namespace) -> int:
    topic = getattr(args, "topic", None)
    if topic is None:
        sys.stdout.write(listing())
        return 0
    try:
        sys.stdout.write(text(topic))
    except KeyError:
        print(f"error: no guide {topic!r}; the topics are {', '.join(TOPICS)}. {FOLLOW}", file=sys.stderr)
        return EXIT_UNKNOWN
    return 0
