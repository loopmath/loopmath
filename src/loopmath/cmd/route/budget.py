"""`route budget`: the cap, and what the runs in the log spent in the period."""

from __future__ import annotations

from typing import Any

SCHEMA = "loopmath.budget/1"


def add(group: Any) -> None:
    """Add the command."""
    parser = group.command("budget", run, "show the spend against the cap, or set the cap")
    parser.add_argument("--usd", type=float, default=None, metavar="X", help="set the cap in dollars")
    parser.add_argument("--period", default=None, choices=["week", "month", "none"],
                        help="the period of the cap (none: in total)")


def _config(home: Any) -> Any:
    """The config file of the root folder, as `store.config` reads it. ConfigError."""
    from ...store.config import READ_ERRORS, Config, ConfigError, read_error

    path = home / "config.toml"
    try:
        return Config.load(path)
    except READ_ERRORS as exc:
        raise ConfigError(read_error(path, exc)) from None


def put(home: Any, usd: float | None, period: str | None) -> None:
    """Set the cap and its period in the config file, under the lock of the root folder."""
    from ...store.lock import store_lock

    with store_lock(home):
        held = _config(home)
        if usd is not None:
            held.set("budget.usd", float(usd))
        if period is not None:
            held.set("budget.period", period)
        held.save()


def cap_of(app: Any) -> tuple[float | None, str]:
    """(the cap in dollars or None, its period) from the config file. ConfigError."""
    if app.home is None:
        return None, "month"
    held = _config(app.home)
    cap = held.get("budget.usd", None)
    period = held.get("budget.period", None) or "month"
    return (float(cap) if isinstance(cap, (int, float)) and not isinstance(cap, bool) else None), str(period)


def run(args: Any, app: Any) -> int:
    """Set what was given, then print the state of the budget."""
    from ...contracts import pipeline
    from ...output import EXIT_LOCKED, EXIT_USER, fmt_usd
    from ...route import spend
    from ...store.budget import history_line, since_text, spend_amounts, spend_parts
    from ...store.config import ConfigError
    from ...store.lock import StoreLocked
    from ..common import Stop, emit

    if args.usd is not None or args.period is not None:
        if app.home is None:
            raise Stop("name the root folder with --home")
        if args.usd is not None and not args.usd >= 0:
            raise Stop("--usd is a cap in dollars, at least 0", EXIT_USER)
        try:
            put(app.home, args.usd, args.period)
        except ConfigError as exc:
            raise Stop(str(exc), EXIT_USER) from None
        except StoreLocked as exc:
            raise Stop(str(exc), EXIT_LOCKED, "another process holds it; try again") from None
    try:
        cap, period = cap_of(app)
    except ConfigError as exc:
        raise Stop(str(exc), EXIT_USER) from None
    table = pipeline.refresh(app)  # the active price table
    state = spend.state(app.store, app.home, cap, period, prices=table)
    s = state["spent"]
    lines = [("budget: no cap set (loopmath route budget --usd X --period week|month|none)" if cap is None else
              f"budget: {fmt_usd(cap)} per {period}" if period != "none" else f"budget: {fmt_usd(cap)} in total")]
    dollars, tokens = spend_amounts(s)  # an unknown cost is never $0
    lines.append(f"spent{since_text(s.get('since'))}: {dollars}, {tokens}; {spend_parts(s)}; "
                 f"exploration {fmt_usd(s['exploration_usd'])}")
    if state["remaining_usd"] is not None:
        lines.append("cap reached: exploration picks are paused" if state["reached"]
                     else f"remaining: {fmt_usd(state['remaining_usd'])}")
    if s["attempts_not_costed"]:
        lines.append(f"{s['runs_not_costed']} run(s) have no dollars; spend above counts known dollars only")
    if s["open_runs"]:
        lines.append(f"{s['open_runs']} open run(s) not yet costed")
    if s.get("history_runs"):
        lines.append(history_line(s))
    return emit(args, {"schema": SCHEMA, **state}, "\n".join(lines))
