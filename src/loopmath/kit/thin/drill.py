"""The thin tier as one call: pick a tier, play it, give the report (plans/02-thin-path.md section 6.3).

The command `self drill` is this function and a few flags. A lane calls it with its own module in `use`.

A tier is its scenarios, made from the axes of `matrix.py`, and the stories: the scenarios of
`loopmath.kit.scenarios`, each written out step by step. The stories are few and are played in every tier.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable

from .guard import watch
from .matrix import AXES, Scenario, full, quick
from .run import MakeApp, Played, Report, run_tier
from .seam import build

TIERS = ("quick", "full")
FULL_SEEDS = (1, 2, 3)
SWEEP_SEEDS = tuple(range(1, 11))  # the base scenario with each truth on these seeds, for the rates


def sweep() -> list[Scenario]:
    """The base scenario under each planted truth, on ten seeds. Three seeds of a truth say little of a rate:
    a policy that never adopts a small gain, or adopts a null half the time, passes them by luck."""
    return [Scenario(truth=truth, seed=seed) for truth in AXES["truth"] for seed in SWEEP_SEEDS]


def scenarios(tier: str, only: str | None = None) -> list[Scenario]:
    """The scenarios of a tier. `only` keeps those whose name holds that text, such as `fault=` or `goal=margin`."""
    if tier not in TIERS:
        raise ValueError(f"tier: {tier!r} is not one of {', '.join(TIERS)}")
    found = quick() if tier == "quick" else full(FULL_SEEDS)
    if tier == "full":
        found += [s for s in sweep() if s not in found]
    return [s for s in found if only is None or only in s.name]


def drill(tier: str = "quick", *, use: dict[str, Any] | None = None, only: str | None = None, deep: int = 1,
          kills: bool = True, keep: Path | None = None, runner: str | None = None,
          said: Callable[[Played], None] | None = None) -> Report:
    """Play a tier on an application built with `use`, as `loopmath.app.build` reads it: for an interface, `"fake"`,
    `"real"` or a factory, and where it does not say, the real one when there is one. A lane gives its own factory.
    `runner` is a command that makes the runs in place of the made up runner (`runner.py`). The scratch folders
    are deleted at the end, unless `keep` names a folder to put them in."""
    root = Path(keep) if keep is not None else Path(tempfile.mkdtemp(prefix="loopmath-drill-"))

    def make_app(scratch: Path) -> Any:
        return build(dict(use or {}), scratch)

    try:
        report = run_tier(scenarios(tier, only), make_app, root, kills=kills, deep=deep, runner=runner, said=said,
                          compare=tier == "full" and only is None)
        if runner is None:  # a story's runs are made by its own truth, in process
            report.stories = stories(make_app, root, only)
        return report
    finally:
        if keep is None:
            shutil.rmtree(root, ignore_errors=True)


def stories(make_app: MakeApp, root: Path, only: str | None = None) -> dict[str, list[str]]:
    """Play the stories, each on an application and in a folder of its own. Gives, by name, what did not hold."""
    from loopmath import kit

    out: dict[str, list[str]] = {}
    for name in kit.names():
        if only is not None and only not in name:
            continue
        scratch = Path(root) / f"story-{name}"
        scratch.mkdir(parents=True, exist_ok=True)
        with watch(scratch) as seen:
            result = kit.run(kit.load(name), make_app(scratch), scratch)
        out[name] = [*result.problems, *seen.problems()]
    return out
