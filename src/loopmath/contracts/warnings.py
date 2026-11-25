"""Every warning loopmath raises, by code: a text and a hint that says what would fix it.

A station raises a warning with `make` and prints none of its own. A code a station needs and that is not listed
here is added by the station itself, once, with `register`.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

_REGISTRY: dict[str, tuple[str, str]] = {}


def register(code: str, text: str, hint: str) -> str:
    """Add a code. The same code with another text is refused, so two stations cannot mean two things by it."""
    known = _REGISTRY.get(code)
    if known is not None and known != (text, hint):
        raise ValueError(f"warning code {code!r} is already there with another text")
    _REGISTRY[code] = (text, hint)
    return code


def codes() -> tuple[str, ...]:
    """Every code, sorted."""
    return tuple(sorted(_REGISTRY))


class _Fields(dict):
    def __missing__(self, key: str) -> str:
        return "?"


def make(code: str, **fields: Any) -> dict[str, Any]:
    """The warning of a code: `{code, text, hint}` and its fields. An unknown code raises KeyError."""
    text, hint = _REGISTRY[code]
    shown = _Fields({k: v for k, v in fields.items() if v is not None})
    out: dict[str, Any] = {"code": code, "text": text.format_map(shown), "hint": hint.format_map(shown)}
    out.update({k: v for k, v in fields.items() if v is not None})
    return out


def about(report: Iterable[Mapping[str, Any]], experiment: str) -> list[dict[str, Any]]:
    """What a store reports, without what is plainly another experiment's. The one rule of which of the store's
    warnings an answer about an experiment holds."""
    return [dict(w) for w in report if w.get("experiment") in (None, experiment)]


def unique(warnings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The warnings without repeats, sorted by code then text."""
    seen = {(w["code"], w["text"]): w for w in warnings}
    return [seen[k] for k in sorted(seen)]


# The candidates and their parts.
register("identical_parts", "candidates {names} have the same parts, so their runs are pooled",
         "Give them different parts, or drop one of them.")
register("parts_merged", "parts {names} always change together, so they are fitted as one term",
         "Run a candidate in which only one of them changes.")
register("parts_split_by_prior", "parts {names} always change together and are told apart only by their priors",
         "Run a candidate in which only one of them changes.")
register("misfit", "the model does not fit candidate {candidate}: {why}",
         "Run more tasks with this candidate, or treat it as a candidate with no shared parts.")
register("prior_only", "what is said about candidate {candidate} rests on a prior alone",
         "Run it. A prior never gives a verdict.")
register("engine_note", "{text}", "Nothing to do unless you expected otherwise.")
# The runs.
register("run_not_asked", "runs of {experiment} that were not asked for: {count}; the belief uses {used} of them",
         "Copy `chosen` from the answer of `next` onto the row of each run it hands out.")
register("candidate_not_listed", "run {run} is of candidate {candidate}, which {experiment} does not list",
         "Add the candidate to the experiment, or fix the row's arm.")
register("task_not_listed", "run {run} is on task {task}, which {experiment} does not list; it is not used",
         "The tasks of an experiment are fixed. Define a new experiment to use other tasks.")
register("replaces_not_failed", "run {run} says that it replaces run {target}, which did not fail; it replaces none",
         "Name in `replaces` a run that failed. A second run of a key counts as extra.")
register("key_taken_twice", "{arm} on {task} in {pair} was taken twice; the earlier take holds it",
         "Let runners that share an experiment write to the same log folder.")
register("cost_missing", "{count} runs of {candidate} have no dollars",
         "Put `cost.usd` on the row, or `cost.tokens` with a `model` the price table knows.")
register("prices_changed", "the price table is not the one this experiment was defined with",
         "Nothing is lost. Dollars already paid stay; dollars worked out from tokens use the table of now.")
register("harness_text", "run {run} names its harness as text, {harness!r}; its parts are not read",
         "Give the harness as an object with a digest and factors.")
# The log.
register("torn_line", "the last line of {file} is cut; the rest is read",
         "On the machine that writes this file, `loopmath record repair` cuts it; a file of another writer is mended "
         "where it is written. Then send that record again.")
register("line_refused", "{place}: {why}", "Write a corrected line with a new id.")
register("duplicate_id", "two lines have id {id!r} with different content; the one kept is {kept}",
         "Write the other one again under a new id.")
register("waiting_run", "{kind} {id!r} is waiting for run {waits!r}", "Record the run.")
register("waiting_experiment", "{kind} {id!r} is waiting for experiment {waits!r}", "Define the experiment.")
register("waiting_document", "{kind} {id!r} is waiting for document {waits}", "Attach the file, then read again.")
register("waiting_line", "{kind} {id!r} is waiting for line {waits!r}", "Record the line it names.")
register("log_moved", "the log changed after the answer that was acted on; the line is written all the same",
         "Ask `next` again to see what it answers now.")
register("not_projected", "run {run} cannot be read as a document: {why}", "Correct the row under a new id.")
register("goal_disagrees", "{experiment}: the objective of its document and its goal disagree; the goal is read",
         "Define the experiment again from its input file.")
register("candidate_refused", "{experiment}: {why}", "A candidate keeps its parts. Add it under a new name.")
# The metadata.
register("unknown_ext_key", "{where}: the key {key!r} is not known{near}", "Fix the spelling, or remove the key.")
register("bad_ext_value", "{where}: {key}: {why}", "See spec/loopmath-ext.md for what the key holds.")
# The scores.
register("reading_skipped", "{count} readings were not used: {why}", "`loopmath score show` lists each of them.")
register("criteria_partial", "judge {judge} scored only some criteria of run {run}; their weights were scaled to 1",
         "Have the judge score every criterion.")
register("quality_cut", "{count} runs had a quality outside 0 to 1, which was cut to the range",
         "Let each judge score more runs, so that its bias is known better.")
register("no_score", "{count} runs have no score, since every judge gave none", "Score them, or run them again.")
