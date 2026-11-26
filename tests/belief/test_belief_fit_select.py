"""`--fit ID` on recommend and posterior: read a kept fit instead of `fits/latest`."""

from __future__ import annotations

import json
from datetime import datetime, timedelta

import pytest
import simdata

from loopmath.belief import fit as F

NOW = datetime.fromisoformat("2026-09-24T17:00:00-07:00")


@pytest.fixture(scope="module")
def two_fits(tmp_path_factory):
    """A store of 60 runs and two fits of it: the older one on 40 runs, the newer on all 60."""
    home = tmp_path_factory.mktemp("select") / "home"
    docs, _ = simdata.simulate(60, seed=41, source="live", prefix="run_sel")
    (home / "runs").mkdir(parents=True)
    for doc in docs:
        (home / "runs" / f"{doc['run']['id']}.ocp.json").write_text(json.dumps(doc), encoding="utf-8")
    old = F.fit(home, docs=docs[:40], no_prior=True, now=NOW).name
    new = F.fit(home, docs=docs, no_prior=True, now=NOW + timedelta(minutes=5)).name
    return home, old, new


def test_kept_fits_and_the_folder_of_one(two_fits):
    home, old, new = two_fits
    assert F.kept_fits(home) == [old, new]
    assert F.fit_folder(home, old) == home / "fits" / old
    assert F.fit_folder(home, "latest").name == new
    assert F.load_fit(home, old).fit_id == old
    with pytest.raises(F.UnknownFit, match=f"no fit fit_nope in .*; kept fits, newest last: {old}, {new}"):
        F.fit_folder(home, "fit_nope")
    with pytest.raises(F.UnknownFit):
        F.fit_folder(home, "../fits/" + old)
    with pytest.raises(F.UnknownFit, match="none yet") as exc:
        F.fit_folder(home / "empty", old)
    assert str(exc.value).endswith(f"(to make one, run `{F.refit_command(home / 'empty')}`)")  # no 0.5 command does
