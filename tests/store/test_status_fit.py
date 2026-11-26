"""`loopmath status` names the current fit's options and run counts."""

from __future__ import annotations

import json
import os
from datetime import datetime

from loopmath.belief.design import DESIGN_VERSION
from loopmath.store.status import fit_options_text


def _fit(home, fit_id, meta):
    folder = home / "fits" / fit_id
    folder.mkdir(parents=True)
    meta = {"fit": fit_id, "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "design_version": DESIGN_VERSION, **meta}
    (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    link = home / "fits" / "latest"
    if link.is_symlink():
        link.unlink()
    os.symlink(fit_id, link)


def test_options_text():
    assert fit_options_text({}) == ""
    assert fit_options_text({"no_prior": True, "without": ["rq1", "benchmark"], "full": True}) == \
        "--no-prior --without rq1 --without benchmark --full"
