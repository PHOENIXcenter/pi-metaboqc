"""Verify regression adapters, shared folds and R prediction boundaries."""

import numpy as np
import pandas as pd
import pytest

from pimqc.processing.correction import (
    RegressionCorrector,
    SignalCorrector,
    regression,
)
from pimqc.processing.correction.regression_reference import (
    _complete_masscleaner_input,
    predict_r_regression,
)
from tests.correction_checks import (
    check_invalid_fold_plan as _check_invalid_fold_plan,
)
from tests.correction_checks import (
    check_rfsc_boundary_blanks as _check_rfsc_boundary_blanks,
)
from tests.correction_fixtures import global_rfsc_frame as _global_rfsc_frame
from tests.correction_fixtures import metanorm_rloess_input as _fixture
from tests.correction_fixtures import regression_fold_input as _fold_fixture
from tests.datasets import regression_dataset as _dataset


def test_r_uses_actual_shared_qc_sample_positions_and_preserves_full(
    monkeypatch,
):
    """Use the planned QC positions in the R adapter and retain its Full
    output.
    """
    data, batches, qc, order, folds = _fold_fixture()
    masks = []
    monkeypatch.setattr(regression, "require_r_functions", lambda *_: None)

    def reference(frame, batch, orders, train_qc, blank, method, params):
        masks.append(train_qc.copy())
        if len(masks) == 3:
            raise ValueError("fold-only R failure")
        return pd.DataFrame(100.0, index=frame.index, columns=frame.columns), {
            "package": "stub"
        }

    monkeypatch.setattr(regression, "predict_r_regression", reference)
    engine = RegressionCorrector("QC-SVR", implementation="r", cv_folds=3)
    full, oof = engine.fit_transform(data, batches, qc, order, fold_ids=folds)[
        "Intra-batch corrected"
    ]
    assert len(masks) == 4  # One Full call and exactly the three shared folds.
    np.testing.assert_array_equal(masks[0], qc)
    for i, fold in enumerate([0, 1, 2], 1):
        np.testing.assert_array_equal(masks[i], qc & (folds != fold))
    assert np.isfinite(full.to_numpy()).all()
    assert oof.loc[:, folds == 1].isna().all().all()
    assert engine.diagnostics["execution"]["oof_status"] == "partial"


def test_knn_placeholder_keeps_training_identity_and_excludes_heldout_donors():
    """Exclude held-out values from the training donors used for
    placeholders.
    """
    frame = pd.DataFrame(
        [[10, 12, np.nan, 11, 1, 14], [20, 24, 22, np.nan, 2, 28]],
        index=["a", "b"],
    )
    original_qc = np.array([1, 1, 1, 0, 0, 1], bool)
    train = np.array([1, 1, 0, 0, 0, 1], bool)
    blank = np.array([0, 0, 0, 0, 1, 0], bool)
    filled, mask = _complete_masscleaner_input(
        frame, np.zeros(6), train, blank, original_qc
    )
    changed = frame.copy()
    changed.iloc[1, 2] = 1e9
    changed.iloc[:, 4] = 1e10
    other, other_mask = _complete_masscleaner_input(
        changed, np.zeros(6), train, blank, original_qc
    )
    assert np.isfinite(filled.to_numpy()).all()
    assert not mask[:, 2].any() and not mask[:, 4].any()
    np.testing.assert_array_equal(mask, other_mask)
    # The missing real-sample target uses only training QC/real-sample donors.
    assert filled.iloc[1, 3] == other.iloc[1, 3]
    np.testing.assert_allclose(filled.iloc[:, train], frame.iloc[:, train])


def test_masscleaner_rejects_unexposed_parameters_instead_of_ignoring():
    """Reject solver settings that the massCleaner adapter cannot forward."""
    with pytest.raises(ValueError, match="unsupported overrides"):
        predict_r_regression(
            pd.DataFrame([[1.0, 2.0, 3.0, 4.0, 5.0]]),
            np.zeros(5),
            np.arange(5),
            np.ones(5, bool),
            np.zeros(5, bool),
            "QC-SVR",
            {"svr_c": 10},
        )


@pytest.mark.parametrize("method", ["QC-RLSC", "QC-SVR"])
def test_direct_r_request_uses_the_declared_reference_regressor(
    method, monkeypatch
):
    """R-backed regression requests execute the declared reference kernel."""
    calls = []
    monkeypatch.setattr(
        "pimqc.processing.correction.regression.require_r_functions",
        lambda *_: {},
    )

    def reference(
        frame, batches, orders, train_qc, blank, actual_method, params
    ):
        calls.append(actual_method)
        return frame.copy(), {"package": "test_reference"}

    monkeypatch.setattr(
        "pimqc.processing.correction.regression.predict_r_regression", reference
    )
    result = RegressionCorrector(
        method, robust=False, implementation="r", n_jobs=1
    ).fit_transform(*_fixture())
    assert result
    full, oof = next(iter(result.values()))
    assert full is not None
    assert oof is None
    assert calls and set(calls) == {method}


def test_r_auto_routes_reference_regressions_to_r():
    """R requests use the pinned reference implementations consistently."""
    engine = SignalCorrector(_dataset(), implementation="r")
    assert engine._candidate_implementation("QC-RLSC", {}) == "r"
    assert engine._candidate_implementation("MetaNorm-rLOESS", {}) == "r"
    assert engine._candidate_implementation("QC-SVR") == "r"


def test_r_rfsc_seed_reset_scope_matches_python_batch_orchestration(
    monkeypatch,
):
    """The production R boundary receives one seed per Full/fold Batch fit."""
    from pimqc.processing.correction import regression

    calls = []
    monkeypatch.setattr(regression, "require_r_functions", lambda *args: None)

    def reference(frame, batch, orders, training_qc, blanks, method, params):
        calls.append(
            (frame.index.tolist(), training_qc.copy(), params["model_seed"])
        )
        return frame.copy(), {"implementation": "r", "package": "statTarget"}

    monkeypatch.setattr(regression, "predict_r_regression", reference)
    frame = pd.DataFrame(
        np.arange(1.0, 33.0).reshape(2, 16), index=["F1", "F2"]
    )
    engine = RegressionCorrector(
        "QC-RFSC",
        implementation="r",
        model_seed=31,
        global_seed=999,
        cv_folds=2,
    )
    engine.fit_transform(
        frame,
        np.repeat(["B1", "B2"], 8),
        np.ones(16, bool),
        np.tile(np.arange(8.0), 2),
        fold_ids=np.tile([0, 1], 8),
    )
    assert len(calls) == 6
    assert all(
        features == ["F1", "F2"] and seed == 31 for features, _, seed in calls
    )
    assert [int(qc.sum()) for _, qc, _ in calls] == [8, 8, 4, 4, 4, 4]


def test_invalid_explicit_fold_plan_preserves_full(monkeypatch):
    """Keep the R Full fit when an invalid fold plan disables validation."""

    monkeypatch.setattr(regression, "require_r_functions", lambda *_: None)
    _check_invalid_fold_plan(monkeypatch, "r")


def test_global_rfsc_trims_only_boundary_blanks_and_restores_values(
    monkeypatch,
):
    """Pass only the trimmed RFSC sequence to the R adapter."""

    seen = []
    monkeypatch.setattr(regression, "require_r_functions", lambda *args: None)

    def reference(data, batch, orders, training_qc, blanks, method, params):
        seen.append((data.copy(), training_qc.copy(), blanks.copy()))
        return pd.DataFrame(100.0, index=data.index, columns=data.columns), {
            "package": "stub"
        }

    monkeypatch.setattr(regression, "predict_r_regression", reference)

    frame, blank = _check_rfsc_boundary_blanks("r")
    assert len(seen) == 2
    assert all(call[0].columns.equals(frame.columns) for call in seen)
    assert all(call[2].tolist() == blank.tolist() for call in seen)


def test_global_rfsc_never_trims_biological_sample_endpoint(monkeypatch):
    """Reject an out-of-range biological sample at an RFSC sequence boundary."""

    monkeypatch.setattr(regression, "require_r_functions", lambda *args: None)
    monkeypatch.setattr(
        regression,
        "predict_r_regression",
        lambda *args: pytest.fail("Invalid sample envelope must fail before R"),
    )
    frame, batches, qc, order, blank = _global_rfsc_frame()
    qc[0] = False
    with pytest.raises(ValueError, match="bracketed by QC"):
        RegressionCorrector(
            "QC-RFSC", implementation="r", rfsc_mode="statTarget-global"
        ).fit_transform(
            frame,
            batches,
            qc,
            order,
            blank_mask=blank,
        )
