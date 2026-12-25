"""Full output survives failed shared folds without silent refitting."""

import numpy as np
import pandas as pd
import pytest

from pimqc.processing.correction.execution import (
    CorrectionFoldPlan,
    execute_oof_folds,
    run_correction_validation,
    run_full_fit,
)
from pimqc.processing.correction.regression import RegressionCorrector
from tests.correction_fixtures import regression_fold_input as _fixture


def test_full_errors_propagate_but_fold_errors_are_isolated():
    """Expose Full fit errors and retain successful folds after a held-out fit
    fails.
    """
    diagnostics = {}
    with pytest.raises(RuntimeError, match="missing package"):
        run_full_fit(
            lambda: (_ for _ in ()).throw(RuntimeError("missing package")),
            diagnostics,
        )
    assert diagnostics["full_status"] == "failed"
    full = run_full_fit(lambda: np.array([42.0]), diagnostics)
    predictions = {}

    def predict(fold):
        if fold == 1:
            raise ValueError("unsupported fold")
        return fold + 10

    records = execute_oof_folds(
        np.array([0, 1, 2]),
        predict,
        accept_fold=lambda fold, value: predictions.update({fold: value}),
        diagnostics=diagnostics,
    )
    np.testing.assert_array_equal(full, [42])
    assert predictions == {0: 10, 2: 12}
    assert [r["status"] for r in records] == ["ok", "failed", "ok"]
    assert diagnostics["oof_status"] == "partial"


def test_python_fits_full_once_and_one_shared_oof_set(monkeypatch):
    """Count one Full fit and one Python fit for each shared fold."""
    data, batches, qc, order, folds = _fixture()
    fits = []

    class Model:
        def fit(self, x, y):
            fits.append(x[:, 0].copy())
            return self

        def predict(self, x):
            return np.full(len(x), 100.0)

    engine = RegressionCorrector(
        "QC-SVR", n_jobs=1, regression_backend="threading"
    )
    monkeypatch.setattr(engine, "_build_correction_pipeline", lambda: Model())
    engine.fit_transform(data, batches, qc, order, fold_ids=folds)
    assert len(fits) == 4
    np.testing.assert_array_equal(fits[0], order[qc])
    for i, fold in enumerate([0, 1, 2], 1):
        np.testing.assert_array_equal(fits[i], order[qc & (folds != fold)])


def test_full_does_not_depend_on_fold_ids():
    """Compare Full outputs under two different held-out assignments."""
    data, batches, qc, order, folds = _fixture()
    params = dict(n_jobs=1, regression_backend="threading", svr_c=1.0)
    first = RegressionCorrector("QC-SVR", **params).fit_transform(
        data, batches, qc, order, fold_ids=folds
    )
    changed = folds.copy()
    changed[qc] = [2, 0, 0, 1, 1, 2]
    second = RegressionCorrector("QC-SVR", **params).fit_transform(
        data, batches, qc, order, fold_ids=changed
    )
    pd.testing.assert_frame_equal(
        first["Intra-batch corrected"][0], second["Intra-batch corrected"][0]
    )


def test_oof_support_excludes_unsupported_blocks_and_failed_folds():
    """Input-unsupported blocks pass through; failed held-out QC stays
    missing.
    """
    columns = ["qc0", "s1", "qc2", "s3", "qc4"]
    frame = pd.DataFrame(
        [[10.0, 11.0, 12.0, 13.0, 14.0], [20.0, 21.0, 22.0, 23.0, 24.0]],
        index=["supported", "unsupported"],
        columns=columns,
    )
    qc = np.array([True, False, True, False, True])
    folds = np.array([0, -1, 1, -1, 2], dtype=int)
    support = np.array([[True] * 5, [False] * 5], dtype=bool)
    plan = CorrectionFoldPlan.from_arrays(
        qc_mask=qc,
        fold_ids=folds,
        blank_mask=np.zeros(5, dtype=bool),
        sample_ids=columns,
        full_support_mask=support,
        oof_support_mask=support,
    )

    def fit_predict(context):
        if context.fold_id == 1:
            raise RuntimeError("fold-local backend failure")
        offset = 100.0 if context.is_full else 200.0
        return {"Corrected": frame + offset}

    diagnostics = {}
    result = run_correction_validation(
        frame,
        fit_predict,
        plan=plan,
        diagnostics=diagnostics,
    )["Corrected"]
    full, oof = result

    # The unsupported feature-Batch is an input passthrough in both outputs.
    np.testing.assert_array_equal(
        full.loc["unsupported"], frame.loc["unsupported"]
    )
    np.testing.assert_array_equal(
        oof.loc["unsupported"], frame.loc["unsupported"]
    )
    # Supported held-out fold 0/2 is predicted; failed fold 1 remains NaN.
    assert np.isfinite(oof.loc["supported", "qc0"])
    assert np.isnan(oof.loc["supported", "qc2"])
    assert np.isfinite(oof.loc["supported", "qc4"])
    assert diagnostics["oof_status"] == "partial"


@pytest.mark.parametrize("qc_variant", [False, True])
def test_ruv_fold_setup_failure_cannot_discard_full(monkeypatch, qc_variant):
    """Return the completed RUV fit when held-out setup fails."""
    from pimqc.processing.correction.ruv import QCRUVCorrector
    from pimqc.processing.correction.ruv_original import OriginalRUVIIICorrector

    engine = (QCRUVCorrector if qc_variant else OriginalRUVIIICorrector)(k=1)
    frame, _, qc, _, _ = _fixture()
    monkeypatch.setattr(engine, "fit", lambda *args, **kwargs: engine)
    monkeypatch.setattr(
        engine, "transform", lambda *args, **kwargs: frame.copy()
    )
    full, oof = next(
        iter(
            engine.fit_transform(
                frame,
                qc,
                frame.index.tolist(),
                fold_ids=np.array(["invalid"] * 12),
            ).values()
        )
    )
    pd.testing.assert_frame_equal(full, frame)
    assert oof is None
    assert engine.diagnostics["execution"]["full_status"] == "ok"
    assert engine.diagnostics["execution"]["oof_status"] == "failed"
