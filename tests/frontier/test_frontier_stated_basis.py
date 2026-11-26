"""Stated priors that look along the same direction: the draws that decide do not depend on the ids of the runs.

Two names that share a key, each with a stated quality, make two statements on one key. The draws under stated priors
are taken anew in the directions the statements look along (`TaskPosterior._stated_draws`). A full QR of four columns
that span three directions made up the fourth from rounding, and the rounding followed the order of the rows, which is
the order of their ids. A play stopped straight and the same play killed and started again then said another `sure`
(plan 02 section 6.3, check 9)."""

from dataclasses import replace

import numpy as np
import pytest

from loopmath.contracts.builders import Arm, Truth
from loopmath.contracts.testing import EngineThinContract
from loopmath.engines.frontier import FrontierEngine

TASKS = {f"t{i:02d}": 0.0 for i in range(8)}
ARMS = {"old": Arm(0.5, 1.0, base=True), "new": Arm(0.65, 1.0), "alt1": Arm(0.5, 1.0)}
SAID = [{"about": "quality", "candidate": "alt1", "value": 0.28, "sd": 0.29},
        {"about": "quality", "candidate": "alt2", "value": 0.34, "sd": 0.29},
        {"about": "quality", "candidate": "new", "value": 0.84, "sd": 0.2},
        {"about": "quality", "candidate": "old", "value": 0.52, "sd": 0.2}]


@pytest.fixture(autouse=True)
def only_fakes(monkeypatch):
    """The rows come from the fakes of the other stations, as in `tests/engines`."""
    monkeypatch.setattr("loopmath.app.REAL", {})


def evidence():
    """An experiment whose `alt2` shares the key of `alt1`, its design and its rows."""
    experiment, design, rows = EngineThinContract().setup_one(Truth(ARMS, TASKS), blocks=2)
    return experiment, replace(design, keys={**design.keys, "alt2": design.keys["alt1"]}), rows


def engine(experiment, design, rows, statements=SAID):
    made = FrontierEngine(experiment, design, statements)
    made.add(rows)
    return made


def other_ids(rows):
    """The same runs under other ids, which sort the other way round."""
    return [replace(row, run=f"run-{len(rows) - i:04d}") for i, row in enumerate(rows)]


def basis_input(made):
    """The posterior the draws are made from, and the columns its basis is made of."""
    world = made._belief().worlds(made._weights(None))
    return world, (world._looks(world.z[None])[1][0] @ world._runs_alone()[1]).T


def test_the_same_evidence_under_other_ids_gives_the_same_draws():
    experiment, design, rows = evidence()
    one, two = engine(experiment, design, rows), engine(experiment, design, other_ids(rows))
    assert one.notes() == two.notes() == []  # all four statements are used
    keys = [design.keys[name] for name in ("old", "new", "alt1")]
    q1, _ = one.draws(keys, 8192, np.random.default_rng(20251124))
    q2, _ = two.draws(keys, 8192, np.random.default_rng(20251124))
    np.testing.assert_allclose(q1, q2, rtol=0, atol=1e-9)
    best = [float(np.mean(q[:, 1] > q[:, [0, 2]].max(1))) for q in (q1, q2)]
    assert best[0] == best[1]


def test_a_statement_along_no_new_direction_adds_none():
    experiment, design, rows = evidence()
    world, columns = basis_input(engine(experiment, design, rows))
    assert columns.shape[1] == 4 and np.linalg.matrix_rank(columns) == 3
    basis = world._stated_basis(columns)
    assert basis.shape == (columns.shape[0], 3)
    np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(columns - basis @ (basis.T @ columns), 0.0, atol=1e-12 * np.abs(columns).max())
    shaken = columns * (1 + 1e-15 * np.random.default_rng(3).standard_normal(columns.shape))
    np.testing.assert_allclose(world._stated_basis(shaken), basis, rtol=0, atol=1e-9)


def test_with_every_statement_new_the_basis_is_the_qr_as_it_was():
    experiment, design, rows = evidence()
    world, columns = basis_input(engine(experiment, design, rows, [s for s in SAID if s["candidate"] != "alt2"]))
    assert columns.shape[1] == 3
    assert np.array_equal(world._stated_basis(columns), np.linalg.qr(columns)[0])
