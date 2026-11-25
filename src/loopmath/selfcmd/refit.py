"""What `self refit` does: make the belief of each experiment again from the log."""

from __future__ import annotations

from typing import Any, Mapping

PAYLOAD = "loopmath.refit/1"


def fitted(look: Any, full: bool) -> dict[str, Any]:
    """The belief of one experiment, as a `contracts.pipeline.Look`. With `full`, after the full fit, when the engine
    has one."""
    engine, quick = look.engine, _quality(look)
    out = {"experiment": look.experiment.id, "engine": engine.name, "runs": len(look.state.scored)}
    refit = getattr(engine, "refit", None)
    if not full or refit is None:
        why = {"why": f"the engine {engine.name!r} has no full fit, so this is its quick one"} if full else {}
        return {**out, "fit": engine.fit_kind, "quality": quick, **why}
    refit()
    return {**out, "fit": engine.fit_kind, "quality": _quality(look), "quick_quality": quick}


def _quality(look: Any) -> dict[str, float]:
    """The mean quality of each candidate."""
    names = [c.name for c in look.experiment.candidates]
    means = look.engine.q([look.design.key_of(name) for name in names])
    return {name: float(mean) for name, mean in zip(names, means)}


def text(found: Mapping[str, Any]) -> str:
    """What was fitted, for people."""
    if not found["experiments"]:
        return "the log has no experiment, so there is nothing to fit"
    out = []
    for one in found["experiments"]:
        out.append(f"{one['experiment']}: {one['fit']} fit of {one['runs']} runs by {one['engine']}")
        before = one.get("quick_quality", {})
        out += [f"  {name}: quality {mean:.4f}" + (f", {before[name]:.4f} by the quick fit" if name in before else "")
                for name, mean in one["quality"].items()]
        out += [f"  {one['why']}"] if "why" in one else []
    return "\n".join(out)
