"""Validate native QC-RSC fitting, QC holdouts and Blank preservation."""

import numpy as np
import pandas as pd
import pytest

from pimqc.processing.correction.execution import CorrectionFoldPlan
from pimqc.processing.correction.qcrsc import QCRSCCorrector
from tests.correction_fixtures import qc_rsc_full as _full
from tests.correction_fixtures import qc_rsc_inputs as _inputs


def test_python_qcrsc_preserves_blank_missing_and_sample_identity():
    """Preserve Blank intensities, missing cells and labels through QC-RSC."""
    frame, batch, qc, orders, blank = _inputs()
    corrected = _full(QCRSCCorrector(), frame, batch, qc, orders, blank)

    pd.testing.assert_frame_equal(corrected.loc[:, blank], frame.loc[:, blank])
    assert np.isnan(corrected.loc["f2", "s2"])
    assert corrected.index.equals(frame.index)
    assert corrected.columns.equals(frame.columns)
    assert np.isfinite(corrected.loc["f1", "q3"])


def test_python_qcrsc_blank_values_do_not_change_fitted_nonblank_matrix():
    """Vary Blank intensities and compare fitted non-Blank predictions."""
    frame, batch, qc, orders, blank = _inputs()
    baseline = _full(QCRSCCorrector(), frame, batch, qc, orders, blank)
    changed = frame.copy()
    changed.loc[:, blank] *= 1e6
    changed_result = _full(QCRSCCorrector(), changed, batch, qc, orders, blank)

    np.testing.assert_allclose(
        baseline.loc[:, ~blank].to_numpy(),
        changed_result.loc[:, ~blank].to_numpy(),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_python_qcrsc_fits_each_batch_without_mixing_batch_columns():
    """Fit each batch against its own QC measurements."""
    columns = [f"q{i}" for i in range(12)] + ["s1", "s2"]
    qc = np.array([True] * 12 + [False, False])
    blank = np.zeros(len(columns), dtype=bool)
    batch = np.array(["B1"] * 6 + ["B2"] * 6 + ["B1", "B2"])
    order = np.tile(np.arange(1, 7, dtype=float), 2).tolist() + [7.0, 7.0]
    values = np.vstack(
        [
            np.array(
                [100, 105, 110, 115, 120, 125] * 2 + [130, 140], dtype=float
            ),
            np.array(
                [200, 202, 204, 206, 208, 210] * 2 + [220, 240], dtype=float
            ),
        ]
    )
    frame = pd.DataFrame(values, index=["f1", "f2"], columns=columns)

    corrected = _full(
        QCRSCCorrector(),
        frame,
        batch,
        qc,
        np.asarray(order),
        blank,
    )

    assert np.isfinite(corrected.to_numpy()).all()
    assert corrected.loc[:, batch == "B1"].shape[1] == 7
    assert corrected.loc[:, batch == "B2"].shape[1] == 7


def test_python_qcrsc_full_fit_diagnostics_are_summarized_by_feature_position():
    """Map native Full fit diagnostics back to the correct feature positions."""
    from pimqc.processing.correction.full_blocks import summarize_full_blocks

    frame, batch, qc, orders, blank = _inputs()
    corrector = QCRSCCorrector()
    corrected = _full(corrector, frame, batch, qc, orders, blank)
    eligibility = pd.DataFrame(True, index=frame.index, columns=["B1"])

    result = summarize_full_blocks(
        frame,
        corrected,
        batch,
        blank,
        eligibility,
        method="QC-RSC",
        implementation="python",
        diagnostics=corrector.diagnostics,
        fit_scope="feature_batch",
    )

    assert result["status"] == "ok"
    assert result["by_batch"][0]["fitted_blocks_with_native_evidence"] == 2


def test_python_qcrsc_oof_anchor_and_fit_exclude_heldout_qc():
    """Perturb held-out QCs and compare their fitted correction factors."""
    frame, batch, qc, orders, blank = _inputs()
    folds = np.full(frame.shape[1], -1, dtype=int)
    folds[:8] = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    plan = CorrectionFoldPlan.from_arrays(qc, folds, blank, frame.columns)
    first = QCRSCCorrector().fit_transform(
        frame,
        batch,
        qc,
        orders,
        blank_mask=blank,
        plan=plan,
    )["QC-RSC corrected"][1]
    changed = frame.copy()
    changed.loc[:, ["q1", "q3", "q5", "q7"]] *= 100.0
    second = QCRSCCorrector().fit_transform(
        changed,
        batch,
        qc,
        orders,
        blank_mask=blank,
        plan=plan,
    )["QC-RSC corrected"][1]

    held = np.array(
        [
            False,
            True,
            False,
            True,
            False,
            True,
            False,
            True,
            False,
            False,
            False,
            False,
            False,
        ]
    )
    first_ratio = first.to_numpy()[:, held] / frame.to_numpy()[:, held]
    second_ratio = second.to_numpy()[:, held] / changed.to_numpy()[:, held]
    np.testing.assert_allclose(
        first_ratio, second_ratio, rtol=1e-10, atol=1e-10
    )
    pd.testing.assert_frame_equal(first.loc[:, blank], frame.loc[:, blank])


def test_python_qcrsc_requires_aligned_roles():
    """Reject a batch vector that does not align with the intensity columns."""
    frame, batch, qc, orders, blank = _inputs()
    with pytest.raises(ValueError, match="align with the input matrix"):
        QCRSCCorrector().fit_transform(
            frame,
            batch[:-1],
            qc,
            orders,
            blank_mask=blank,
        )
