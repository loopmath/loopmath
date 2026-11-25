"""`loopmath.screen.design`: the fold-over design.

The design gives each pair a +-1 row: arm A runs the edits at +1, arm B (the mirror) the edits at -1. Columns are
balanced (each edit on in A for half the pairs) and, for 8, 12, 16, 20, 24 or 32 pairs, orthogonal.
"""

from __future__ import annotations

import numpy as np
import pytest

from loopmath.screen import design as D


@pytest.mark.parametrize("p,m", [(8, 12), (11, 12), (15, 16), (5, 8), (16, 20), (19, 20), (23, 24), (20, 32)])
def test_fold_over_rows_are_balanced_and_orthogonal(p, m):
    rows = D.fold_over(p, m, seed=3)
    assert rows.shape == (m, p)
    assert set(np.unique(rows)) <= {-1, 1}
    assert (rows.sum(axis=0) == 0).all()  # every edit is on in arm A for half the pairs
    gram = rows.T @ rows
    assert (gram == m * np.eye(p)).all()  # no edit's estimate leans on another's


def test_fold_over_falls_back_to_balanced_rows_when_no_orthogonal_design_fits():
    rows = D.fold_over(4, 10, seed=1)
    assert rows.shape == (10, 4)
    assert (rows.sum(axis=0) == 0).all()
    corr = np.corrcoef(rows.T)
    assert np.abs(corr[np.triu_indices(4, 1)]).max() <= 0.61


def test_fold_over_refuses_a_single_pair_and_odd_pair_counts():
    with pytest.raises(ValueError):
        D.fold_over(3, 1)
    with pytest.raises(ValueError):
        D.fold_over(3, 7)  # a balanced column needs an even number of pairs


def test_arms_are_mirrors():
    rows = D.fold_over(6, 8, seed=0)
    names = [f"e{j}" for j in range(6)]
    for row in rows:
        a, b = D.arms(row, names)
        assert sorted(a + b) == sorted(names) and not set(a) & set(b)
