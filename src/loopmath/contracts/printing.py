"""The text of an answer. It is made from the answer object alone, so the two can never say different things. What has no
order in JSON is shown sorted by name, so an answer read back from JSON gives the same text."""

from __future__ import annotations

from typing import Any, Mapping

from . import DESCRIBE_SCHEMA, NEXT_SCHEMA


def render(answer: Mapping[str, Any]) -> str:
    """The text of an answer of `next` or `describe`."""
    if answer.get("schema") == NEXT_SCHEMA:
        return _next(answer)
    if answer.get("schema") == DESCRIBE_SCHEMA:
        return _describe(answer)
    raise ValueError(f"{answer.get('schema')!r} is not the schema of an answer")


NOT_CHECKED = "not checked"  # what an engine with no check of the fit says of every candidate


def _num(value: Any, digits: int = 3) -> str:
    return "unknown" if value is None else f"{value:.{digits}g}"


def _usd(value: Any) -> str:
    return "unknown" if value is None else f"{value:,.4g} USD"


def _next(answer: Mapping[str, Any]) -> str:
    out = [f"experiment  {answer['experiment']}", f"action      {answer['action']}"]
    stop, wait = answer["stop"], answer["wait"]
    if stop is not None:
        out.append(f"verdict     {stop['verdict']}")
        if stop["candidate"] is not None:
            out.append(f"candidate   {stop['candidate']}")
        out += [f"goal        {stop['goal']}", f"sure        {_num(stop['sure'])} (needed: {_num(stop['line'])})",
                f"holds for   {stop['claim']}", f"grounds     {stop['grounds']}",
                f"checked     {', '.join(stop['checked']) or 'nothing'}",
                f"not checked {', '.join(stop['not_checked']) or 'nothing'}"]
    if wait is not None:
        out.append(f"waiting     {wait['reason']}")
        blocking = list(wait["blocking"])
        if blocking:
            out.append(f"for         {', '.join(map(str, blocking[:8]))}"
                       + (f" and {len(blocking) - 8} more" if len(blocking) > 8 else ""))
    if answer["runs"]:
        out.append(f"runs        {len(answer['runs'])}, each with its id, task, arm and block:")
        for run in answer["runs"]:
            again = f", again for {run['replaces']}" if run["replaces"] else ""
            out.append(f"  {run['id']}  {run['task_id']}  {run['arm']}  {run['pair']}  ({run['purpose']}{again})")
        out.append(f"price       {_usd(answer['price_usd']['usd'])}"
                   + (f" ({answer['price_usd']['why']})" if answer["price_usd"]["why"] else ""))
        out.append(f"worth       {_usd(answer['value']['usd'])}"
                   + (f" ({answer['value']['why']})" if answer["value"]["why"] else ""))
    return "\n".join(out + _rests(answer["rests_on"]) + _money(answer) + _tail(answer)) + "\n"


def _rests(rests: Mapping[str, Any]) -> list[str]:
    out = ["rests on"]
    for name, held in sorted(rests["candidates"].items()):
        more = [f"{held['priced_runs']} with dollars"]
        if held["not_asked_runs"]:
            more.append(f"{held['not_asked_runs']} not asked for")
        if held["pooled_with"]:
            more.append(f"pooled with {', '.join(held['pooled_with'])}")
        if held["prior_only"]:
            more.append("a prior alone")
        out.append(f"  {name}: {held['own_runs']} runs of its own ({', '.join(more)})")
    for ident, held in sorted(rests.get("experiments", {}).items()):
        out.append(f"  experiment {ident}: {_counts(held) or 'no runs'}")
    counts = _counts({k: v for k, v in rests.items() if k not in ("candidates", "experiments")})
    return out + ([f"  {'in all' if 'experiments' in rests else 'other runs'}: {counts}"] if counts else [])


def _counts(held: Mapping[str, int]) -> str:
    return ", ".join(f"{n} {word.replace('_', ' ')}" for word, n in sorted(held.items()) if n)


def _money(answer: Mapping[str, Any]) -> list[str]:
    spent, budget = answer["spent"], answer["budget"]
    unknown = f", and {spent['unknown']} runs with unknown dollars" if spent["unknown"] else ""
    out = [f"spent       {_usd(spent['runs_usd'])} on runs, {_usd(spent['judging_usd'])} on judging{unknown}"]
    if budget is not None:
        usd = "" if budget["usd_left"] is None else f", {_usd(budget['usd_left'])}"
        out.append(f"left        {budget['runs_left']} of {budget['runs']} runs{usd}")
    return out


def _tail(answer: Mapping[str, Any]) -> list[str]:
    out = [f"warning     {w['text']}" for w in answer["warnings"]]
    as_of, fit = answer["as_of"], answer.get("fit")
    if fit is not None:
        out.append(f"fit         {fit['engine']}, {fit['kind']}")
    return out + [f"answer      {answer['id']}",
                  f"as of       log {as_of['log'][:19]}, prices {as_of['prices'][:12]}, loopmath {as_of['software']}"]


def _range(held: Mapping[str, Any] | None, usd: bool = False) -> str:
    if held is None:
        return "unknown"
    show = _usd if usd else _num
    return f"{show(held['mean'])} ({show(held['lo'])} to {show(held['hi'])})"


def _describe(answer: Mapping[str, Any]) -> str:
    out = [f"experiment  {answer['experiment'] or 'everything in the log'}"]
    if answer["goal"] is not None:
        out.append(f"goal        {answer['goal']}")
    for held in answer["candidates"]:
        marks = [m for m, yes in (("base", held.get("base")), ("not listed", not held.get("listed", True))) if yes]
        out.append(f"candidate   {held['name']}{' (' + ', '.join(marks) + ')' if marks else ''}")
        if held.get("parts"):
            out.append("  parts     " + ", ".join(f"{k}={v}" for k, v in sorted(held["parts"].items())))
        sure = "the base, which the others are held against" if held.get("base") and held.get("sure") is None \
            else _num(held.get("sure"))
        out += [f"  quality   {_range(held.get('quality'))}", f"  cost      {_range(held.get('cost_usd'), True)}"]
        if answer["goal"] is not None:  # a report on everything has no goal, so nothing in it is sure or not
            out.append(f"  sure      {sure}")
        if not held.get("listed", True) and held.get("not_asked_runs") is not None:
            out.append(f"  runs      {held['not_asked_runs']}, none of them asked for")  # a listed one: "rests on"
        if held.get("misfit") and held["misfit"] != NOT_CHECKED:
            out.append(f"  misfit    {held['misfit']}")
    if any(held.get("misfit") == NOT_CHECKED for held in answer["candidates"]):  # once, and not as a fault of each
        out.append("misfit      this engine does not check how well a candidate fits")
    for task in answer["tasks"]:
        if task["means"] is None:
            out.append(f"task        {task['task']}: held back, no numbers")
            continue
        out.append(f"task        {task['task']}: "
                   + ", ".join(f"{name} {_num(mean)}" for name, mean in sorted(task["means"].items())))
    for held in answer["criteria"]:
        out.append(f"criterion   {held['criterion']}: "
                   + ", ".join(f"{name} {_num(mean)}" for name, mean in sorted(held["means"].items())))
    for lost in answer["lost_where"]:
        out.append(f"lost        {lost['candidate']} by {_num(lost['lost'])} on {lost['by']} {lost['where']}")
    for part in answer["parts"]:
        out.append(f"part        {part['part']}={part['value']}: {_num(part['effect'])} "
                   f"({_num(part['lo'])} to {_num(part['hi'])})")
    for line in answer["decisions"]:
        what = f"{line['did']} {line['candidate']}" if line["candidate"] else line["did"]
        more = (", against the answer" if line["against"] else "") + \
            (f", overruled by {line['overruled_by']}" if line["overruled_by"] else "")
        out.append(f"decision    {line['id']}: {what} by {line['by']}{more}")
    for held in answer["numbers"].get("experiments", ()):
        out.append(f"holds       experiment {held['id']}: {held['runs']} runs")
    if answer["experiment"] is None and answer["numbers"].get("runs"):
        out.append(f"holds       {answer['numbers']['runs']} runs that name no experiment; the belief of an experiment "
                   "uses none of them")
    return "\n".join(out + _rests(answer["rests_on"]) + _money(answer) + _tail(answer)) + "\n"
