"""The text of the views that `contracts.render` does not print, and the short text for a proposer. Both are made from the
report alone, so the text and the JSON can never say different things. A report that lacks a view prints none."""

from __future__ import annotations

from typing import Any, Mapping


def more(report: Mapping[str, Any]) -> str:
    """The text of each config's support when no experiment is named, of the frontier view, of "was loopmath right" and
    of the second look."""
    numbers = report["numbers"]
    out = [line for held in report["candidates"] if held.get("support") for line in _support(held)]
    out += [line for view, show in (("frontier", _frontier), ("was_right", _was_right), ("second_look", _second_look))
            if numbers.get(view) for line in show(numbers[view])]
    return "".join(f"{line}\n" for line in out)


def proposer(report: Mapping[str, Any]) -> str:
    """The short text for who proposes the next candidates: what each candidate is and has, where it lost to the base, by
    task and by criterion, and the effect of each part with its range. A held back task is counted and not named."""
    out = [f"experiment  {report['experiment']}, for a proposer", f"goal        {report['goal']}"]
    for held in report["candidates"]:
        marks = [m for m, yes in (("base", held["base"]), ("not listed", not held["listed"])) if yes]
        quality = "unknown" if held["quality"] is None else _fixed_range(held["quality"])
        sure = "" if held["sure"] is None else f", sure {_fixed(held['sure'])}"
        out.append(f"candidate   {held['name']}{' (' + ', '.join(marks) + ')' if marks else ''}: quality {quality}, cost "
                   f"{_usd(held['cost_usd'] and held['cost_usd']['mean'])}{sure}, {_runs(report, held)}"
                   + "".join(f", {k}={_line(v)}" for k, v in sorted(held["parts"].items())))
    others = ", ".join(f"{n} {word.replace('_', ' ')}" for word, n in sorted(report["rests_on"].items())
                       if word != "candidates" and n)
    out += [f"other runs  {others}"] if others else []
    out += [f"lost        {w['candidate']} by {_fixed(w['lost'])} on {w['by']} {w['where']}" for w in report["lost_where"]]
    out += [f"part        {p['part']}={_line(p['value'])}: {_fixed(p['effect'])} ({_fixed(p['lo'])} to {_fixed(p['hi'])})"
            for p in report["parts"]]
    if not report["parts"]:
        out.append("part        no part has an effect yet")
    hidden = sum(t["held_back"] for t in report["tasks"])
    if hidden:
        out.append(f"held back   {hidden} tasks, which show no numbers")
    out += [f"misfit      {w['text']}" for w in report["warnings"] if w["code"] == "misfit"]
    out.append(f"fit         {report['fit']['engine']}, {report['fit']['kind']}")
    return "".join(f"{line}\n" for line in [*out, f"answer      {report['id']}"])


def _runs(report: Mapping[str, Any], held: Mapping[str, Any]) -> str:
    """The runs a candidate rests on, as `contracts.render` says them."""
    rests = report["rests_on"]["candidates"].get(held["name"], {"pooled_with": [], "prior_only": False})
    more = [f"{held['priced_runs']} with dollars"]
    if held["not_asked_runs"]:
        more.append(f"{held['not_asked_runs']} not asked for")
    if rests["pooled_with"]:
        more.append(f"pooled with {', '.join(rests['pooled_with'])}")
    if rests["prior_only"]:
        more.append("a prior alone")
    return f"{held['own_runs']} runs of its own ({', '.join(more)})"


def _support(held: Mapping[str, Any]) -> list[str]:
    has = held["support"]
    alone = ", a prior alone" if has["prior_only"] else ""
    same = f", one with {', '.join(held['pooled_with'])}" if held["pooled_with"] else ""
    return [f"support     {held['name']}: {has['own_runs']} runs of its own, {has['own_priced_runs']} with dollars, "
            f"{has['part_runs']} of others that share a part{alone}{same}"]


def _frontier(view: Mapping[str, Any]) -> list[str]:
    out = []
    for on, says in ((True, "from {usd} a run: {names}, quality {quality}; on it in {share} of the draws"),
                     (False, "not on it: {names} at {usd}, quality {quality}; on it in {share} of the draws")):
        out += ["frontier    " + says.format(usd=_usd(p["cost_usd"]), names=", ".join(p["names"]),
                                             quality=_num(p["quality"]), share=_num(p["p_frontier"]))
                for p in view["points"] if p["on_frontier"] is on]
    if view["no_cost"]:
        out.append(f"frontier    cost unknown: {', '.join(view['no_cost'])}")
    return out


def _was_right(view: Mapping[str, Any]) -> list[str]:
    out = []
    for one in view["decisions"]:
        out += _take(one) if one["did"] == "take" else _verdict(one)
    if not out:
        return []
    held = view["summary"]
    parts = [f"{held['held']} claims held, {held['did_not_hold']} did not, {held['not_known']} cannot be said"]
    if held["takes"]:
        parts.append(f"{held['takes']} takes planned at {_usd(held['planned_usd'])} cost {_usd(held['usd'])}")
    if held["runs"]:
        parts.append(f"predicted quality {_num(held['predicted'])} was {_num(held['quality'])} over {held['runs']} runs")
    return [*out, f"was right   in all: {'; '.join(parts)}"]


def _verdict(one: Mapping[str, Any]) -> list[str]:
    head, said = f"was right   {one['decision']}: ", one["said"]
    if said is None:
        return [head + one["why"]]
    sure = "read on held back tasks, which show no numbers" if said["held_back"] else f"sure {_num(said['sure'])}"
    today = "" if one["now"] is None else f", {_num(one['now'])} today on the search tasks"
    over = "; the decision went against it" if said["against"] else ""
    out = [f"{head}the answer said {said['verdict']}"
           f"{' ' + said['candidate'] if said['candidate'] is not None else ''}, {sure}{today}{over}"]
    for c in one["later"] or ():
        out.append(f"  later     {c['candidate']} against {c['versus']}: quality {_num(c['quality'])} to "
                   f"{_num(c['versus_quality'])}, cost {_usd(c['cost_usd'])} to {_usd(c['versus_cost_usd'])}, on "
                   f"{c['tasks']} of the {c['on']}, {c['runs']} and {c['versus_runs']} runs, {c['not_asked_runs']} not asked for")
    held = {True: "yes, by the later runs alone", False: "no, by the later runs alone",
            None: f"cannot be said: {one['why']}"}
    return [*out, f"  held      {held[one['held']]}"]


def _take(one: Mapping[str, Any]) -> list[str]:
    head, said, later = f"was right   {one['decision']}: ", one["said"], one["later"]
    if said is None or not later["made"]:
        return [head + one["why"]]
    out = f"{head}a take of {said['runs']} runs, {later['made']} made, planned at {_usd(said['price_usd'])}, cost " \
          f"{_usd(later['usd'])}"
    if later["unknown_usd"]:
        out += f" ({later['unknown_usd']} runs with no dollars, or not made)"
    if later["compared"]:
        out += f"; predicted quality {_num(later['predicted'])} was {_num(later['quality'])} over {later['compared']} runs"
    return [out]


def _second_look(held: Mapping[str, Any]) -> list[str]:
    if held["raw"] is None:
        return []
    out = [f"second look {held['candidate']} over {held['base']}, the best of {held['candidates']} ({held['note']}):",
           f"  scores    {_num(held['raw'])}", f"  belief    {_range(held['belief'])}"]
    if held["shrunk"] is None:
        return [*out, f"  shrunk    unknown: {held['why']}"]
    few = "; with so few candidates this rests on the model's own prior" if held["few"] else ""
    return [*out, f"  shrunk    {_range(held['shrunk'])}, as the winner model shrinks it{few}"]


def _num(value: float | None) -> str:
    return "unknown" if value is None else f"{value:.3g}"


def _usd(value: float | None) -> str:
    return "unknown" if value is None else f"{value:,.4g} USD"


def _range(held: Mapping[str, float]) -> str:
    return f"{_num(held['mean'])} ({_num(held['lo'])} to {_num(held['hi'])})"


def _fixed(value: float) -> str:
    """A number on a scale of 0 to 1, with three decimals and no minus before a zero."""
    return f"{round(value, 3) + 0.0:.3f}"


def _fixed_range(held: Mapping[str, float]) -> str:
    return f"{_fixed(held['mean'])} ({_fixed(held['lo'])} to {_fixed(held['hi'])})"


def _line(value: Any) -> str:
    """A part's value on one line."""
    return " ".join(str(value).split())
