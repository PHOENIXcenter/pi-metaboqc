"""Regression Full fits remain available when OOF preparation fails."""

import numpy as np

from pimqc.processing.correction.algorithms import (
    fit_predict_intra_batch_safely,
)
from pimqc.processing.correction.regression import RegressionCorrector
from tests.correction_checks import _invalid_fold_input as _fixture
from tests.correction_checks import (
    check_invalid_fold_plan as _check_invalid_fold_plan,
)


def test_all_negative_fold_ids_disable_oof_without_refitting(monkeypatch):
    """Skip held-out fitting when the plan assigns no QC to a fold."""
    frame, batches, qc, order = _fixture()
    engine = RegressionCorrector("QC-SVR")
    calls = []

    def baseline(data, training_qc, *args):
        calls.append(training_qc.copy())
        return np.full(data.shape, 100.0), {}

    monkeypatch.setattr(engine, "_fit_batch_baseline", baseline)
    full, oof = engine.fit_transform(
        frame,
        batches,
        qc,
        order,
        fold_ids=np.full(frame.shape[1], -1, dtype=int),
    )["Intra-batch corrected"]
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0], qc)
    assert np.isfinite(full.to_numpy()).all()
    assert oof is None
    assert engine.diagnostics["execution"]["oof_status"] == "unavailable"
    assert engine.diagnostics["execution"]["folds"] == []


def test_invalid_explicit_fold_plan_preserves_full(monkeypatch):
    """Keep the native Full fit when an invalid fold plan disables
    validation.
    """
    _check_invalid_fold_plan(monkeypatch, "python")


def test_too_few_folds_do_not_report_training_predictions_as_oof():
    """Two requested folds are unavailable under the three-fold policy."""
    from sklearn.linear_model import LinearRegression

    x = np.arange(3).reshape(-1, 1)
    full, oof = fit_predict_intra_batch_safely(
        LinearRegression(), x, np.arange(3) + 1.0, x, cv_folds=2
    )
    assert np.isfinite(full).all()
    assert np.isnan(oof).all()
