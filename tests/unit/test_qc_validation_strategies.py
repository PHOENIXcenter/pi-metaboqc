"""Random default regression and optional blocked SERRF OOF contracts."""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold

from pimqc.processing.correction.qc_validation import assign_qc_folds
from pimqc.processing.correction.serrf import SERRFCorrector
from tests.correction_fixtures import serrf_data as _data


def test_random_default_exactly_matches_original_kfold():
    """Preserve the existing seeded, batchwise random QC fold assignment."""
    _, batches, qc, orders = _data()
    expected = np.full(len(qc), -1, dtype=int)
    for batch in pd.unique(batches):
        indices = np.flatnonzero((batches == batch) & qc)
        split = KFold(n_splits=3, shuffle=True, random_state=13)
        for fold, (_, held_out) in enumerate(split.split(indices)):
            expected[indices[held_out]] = fold
    np.testing.assert_array_equal(assign_qc_folds(batches, qc, 3, 13), expected)
    np.testing.assert_array_equal(
        assign_qc_folds(
            batches, qc, 3, 13, strategy="random", order_array=orders[::-1]
        ),
        expected,
    )


def test_blocked_is_chronological_and_leaves_non_qc_unassigned():
    """Assign chronological QC blocks without allocating study samples to
    folds.
    """
    _, batches, qc, orders = _data()
    orders = orders[::-1]
    folds = assign_qc_folds(
        batches, qc, 3, 13, strategy="blocked", order_array=orders
    )
    assert (folds[~qc] == -1).all()
    for batch in pd.unique(batches):
        indices = np.flatnonzero((batches == batch) & qc)
        indices = indices[np.argsort(orders[indices])]
        assert (np.diff(folds[indices]) >= 0).all()
        assert set(folds[indices]) == {0, 1, 2}
    np.testing.assert_array_equal(
        folds,
        assign_qc_folds(
            batches, qc, 3, 99, strategy="blocked", order_array=orders
        ),
    )


def test_blocked_requires_aligned_finite_orders():
    """Require aligned, finite injection orders for blocked QC validation."""
    _, batches, qc, orders = _data()
    with pytest.raises(ValueError, match="aligned orders"):
        assign_qc_folds(batches, qc, 3, 0, strategy="blocked")
    orders[np.flatnonzero(qc)[0]] = np.nan
    with pytest.raises(ValueError, match="finite QC orders"):
        assign_qc_folds(
            batches, qc, 3, 0, strategy="blocked", order_array=orders
        )
    with pytest.raises(ValueError, match="strategy"):
        assign_qc_folds(batches, qc, 3, 0, strategy="unknown")


def test_native_blocked_oof_really_refits_without_held_out_responses():
    """Ensure held-out responses cannot alter their fitted correction
    factors.
    """
    data, batches, qc, orders = _data()
    config = dict(
        n_estimators=5,
        cv_folds=3,
        n_corr_features=2,
        random_state=13,
        n_jobs=1,
        cv_strategy="blocked",
    )
    engine = SERRFCorrector(**config)
    folds = assign_qc_folds(
        batches, qc, 3, 13, strategy="blocked", order_array=orders
    )
    before = engine.fit_transform(data, batches, qc, orders, fold_ids=folds)[
        "SERRF"
    ]
    changed = data.copy()
    changed.loc[0, folds == 0] *= np.linspace(0.1, 10, (folds == 0).sum())
    after = SERRFCorrector(**config).fit_transform(
        changed, batches, qc, orders, fold_ids=folds
    )["SERRF"]
    np.testing.assert_allclose(
        before[1].loc[0, folds == 0] / data.loc[0, folds == 0],
        after[1].loc[0, folds == 0] / changed.loc[0, folds == 0],
        rtol=1e-12,
    )
    assert engine.diagnostics["cv_strategy"] == "blocked"
    random_folds = assign_qc_folds(
        batches, qc, 3, 13, strategy="random", order_array=orders
    )
    random_full = SERRFCorrector(
        **{**config, "cv_strategy": "random"}
    ).fit_transform(data, batches, qc, orders, fold_ids=random_folds)["SERRF"][
        0
    ]
    np.testing.assert_allclose(before[0], random_full, rtol=0, atol=0)
