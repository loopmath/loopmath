"""`self fit` saves a fit of finished runs in the store."""

from __future__ import annotations

import json
from typing import Any


def add(group: Any) -> None:
    group.command("fit", run, "save a fit of the store's finished runs and prior data")


def run(args: Any, app: Any) -> int:
    from ...belief.fit import FitBusy, NothingToFit, fit
    from ...output import EXIT_LOCKED, EXIT_NO_FIT, counted
    from ..common import Stop, emit

    if app.home is None:
        raise Stop("name the root folder with --home")
    try:
        folder = fit(app.home)
    except FitBusy as exc:
        raise Stop(str(exc), EXIT_LOCKED, "try again when that fit finishes") from None
    except NothingToFit as exc:
        raise Stop(str(exc), EXIT_NO_FIT) from None

    runs = json.loads((folder / "meta.json").read_text(encoding="utf-8"))["n_runs"]
    stored = counted(runs["user"], "stored run") if runs["user"] else "no usable stored runs"
    text = f"Saved {folder} using {stored} and {counted(runs['prior'], 'prior run')}."
    return emit(args, {"schema": "loopmath.self.fit/1", "ok": True, "fit": folder.name,
                       "path": str(folder), "n_runs": runs}, text)
