"""What came with stage 3 and waits for its lane (plans/03-widen.md section 6.4).

A value of an axis that the modules of stage 2 do not pass yet is in `WAITS`, with the lanes that make it pass.
Until all of them are merged, a scenario with that value is played and its problems are counted apart: they do not
fail a tier, and the scenario is left out of the rates. A command that a lane of stage 3 brings is in `COMMANDS`;
until its lane is merged, the command may be missing.

Whoever merges a lane adds its name to `MERGED`. From then on its values and its commands are held to every check.

A value in `REAL_ONLY` is about something that a fake module never does: the fake designer pools nothing and fits
no part, the fake scorer knows no rubric, and the fake plugin host loads no plugin. Where such a station is a fake,
the scenario waits for a real one, and is counted apart in the same way.
"""

from __future__ import annotations

from .matrix import Scenario

# The lanes of stage 3 that are merged.
MERGED: frozenset[str] = frozenset({"decide-many", "describe-full", "engine-parts", "experiment-full", "generate",
                                    "plugins", "prior", "route", "score-tools", "self", "ui"})

WAITS: dict[tuple[str, str], tuple[str, ...]] = {
    ("tasks", "held_back"): ("decide-many",),
    ("candidates", "identical_parts"): ("experiment-full",),
    ("candidates", "overlapping_parts"): ("experiment-full",),
    ("scores", "rubric_change"): ("score-tools",),
    ("machines", "two_take"): ("decide-many",),
    ("machines", "two_logs"): ("decide-many",),
    ("before", "stated_prior"): ("engine-parts",),
    ("before", "earlier_scores"): ("prior", "engine-parts"),
    ("before", "old_data"): ("self",),
    ("beside", "live_work"): ("route",),
    ("fault", "plugin_fails"): ("plugins",),
}

REAL_ONLY: dict[tuple[str, str], tuple[str, ...]] = {
    ("candidates", "identical_parts"): ("designer",),
    ("candidates", "overlapping_parts"): ("designer",),
    ("scores", "rubric_change"): ("scorer",),
    ("fault", "plugin_fails"): ("plugins",),
}

COMMANDS: dict[str, str] = {
    "next --take": "decide-many",
    "prior state": "prior",
    "prior from-scores": "prior",
    "score study": "score-tools",
    "self import": "self",
    "ui belief": "ui",
    "ui report": "ui",
    "ui experiment": "ui",
    "ui runs": "ui",
    "route pick": "route",
    "route start": "route",
    "route finish": "route",
}


def waits(scenario: Scenario, merged: frozenset[str] | None = None,
          fake: frozenset[str] = frozenset()) -> tuple[str, ...]:
    """What this scenario waits for, in the order of its axes: lanes that are not merged, and `a real <station>`
    where the application has a fake one in `fake`. None: it is held to every check."""
    merged = MERGED if merged is None else merged
    found = [lane for change in scenario.changed for lane in WAITS.get(change, ()) if lane not in merged]
    found += [f"a real {station}" for change in scenario.changed for station in REAL_ONLY.get(change, ())
              if station in fake]
    return tuple(dict.fromkeys(found))


def owed(merged: frozenset[str] | None = None) -> set[str]:
    """The commands of stage 3 that may still be missing."""
    merged = MERGED if merged is None else merged
    return {command for command, lane in COMMANDS.items() if lane not in merged}
