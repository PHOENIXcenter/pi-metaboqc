"""Check native LOESS smoothing, GCV selection and SVR support."""

import numpy as np
import pandas as pd
from pimqc.processing.correction.loess_gcv import (
    loess_smoother,
    loess_gcv,
    fit_loess_gcv_batch,
)


def test_direct_smoother_reproduces_quadratic_and_trace_definition():
    """Check a fitted quadratic and the exact trace of its smoothing matrix."""
    x = np.arange(1.0, 17.0)
    y = 100 + 2 * x + 0.1 * x * x
    matrix = loess_smoother(x, x, 0.75, 2)
    score, fitted, trace = loess_gcv(x, y, 0.75, 2)
    np.testing.assert_allclose(fitted, y, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(matrix.sum(axis=1), 1, atol=1e-12)
    assert np.isclose(trace, np.trace(matrix))
    assert score < 1e-20


def test_gcv_fits_only_training_qc_and_does_not_reclassify_missing_qc():
    """Restrict GCV to observed training QC values with their original
    labels.
    """
    order = np.arange(1.0, 33.0)
    qc = np.arange(32) % 2 == 0
    values = 100 + 0.1 * order + np.sin(order)
    values[4] = np.nan
    original = np.vstack([values, values * 2])
    output, diagnostic = fit_loess_gcv_batch(original, qc, order)
    changed = original.copy()
    changed[:, ~qc] = 1e9
    other, _ = fit_loess_gcv_batch(changed, qc, order)
    np.testing.assert_allclose(output, other, equal_nan=True)
    assert diagnostic["features"][0]["training_qc_count"] == 15
    assert diagnostic["features"][0]["status"] == "ok"


def test_regression_svr_uses_median_anchor_and_masks_extrapolation(monkeypatch):
    """Use the median anchor and mask predictions beyond the QC-supported
    range.
    """
    from pimqc.processing.correction.regression import RegressionCorrector

    values = pd.DataFrame([[2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 100.0]])
    qc = np.array([1, 1, 0, 1, 0, 1, 0, 1], bool)
    engine = RegressionCorrector("QC-SVR", n_jobs=1)
    monkeypatch.setattr(
        engine,
        "_fit_batch_baseline",
        lambda frame, *args: (np.ones(frame.shape), {}),
    )
    full, _ = engine.fit_transform(
        values, np.zeros(8), qc, np.arange(8.0), fold_ids=np.full(8, -1)
    )["Intra-batch corrected"]
    np.testing.assert_allclose(
        full, np.median(values.to_numpy()[:, qc]) * values
    )
    real = RegressionCorrector("QC-SVR", n_jobs=1)
    training = np.array([0, 1, 0, 1, 0, 1, 1, 0], bool)
    prediction = real._fit_feature_baseline(
        values.iloc[0].to_numpy(), training, np.arange(8.0)
    )
    assert np.isnan(prediction[[0, 7]]).all()
    assert np.isfinite(prediction[1:7]).all()
