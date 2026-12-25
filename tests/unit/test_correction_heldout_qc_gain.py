"""Fold-held-out QC gain uses fixed input support and reports coverage."""

import numpy as np
import pandas as pd

from pimqc.processing.correction.oof_consistency import (
    featurewise_heldout_qc_gain,
)
from pimqc.processing.correction.qc_validation import assign_qc_folds


def _example():
    columns = [f"qc_{index}" for index in range(6)]
    original = pd.DataFrame(
        [[10, 12, 14, 20, 22, 24], [100, 90, 110, 80, 100, 120]],
        index=["feature_a", "feature_b"],
        columns=columns,
        dtype=float,
    )
    folds = np.array([0, 0, 0, 1, 1, 1], dtype=int)
    qc = np.ones(6, dtype=bool)
    batches = np.array(["batch_1"] * 6)
    expected = pd.DataFrame(
        True, index=original.index, columns=original.columns
    )
    return original, folds, qc, batches, expected


def test_heldout_gain_scores_each_fold_separately_and_bootstraps_features():
    """Score each fold separately and resample features for the gain
    interval.
    """
    original, folds, qc, batches, expected = _example()
    heldout = original.copy()
    # Fold-specific anchors differ substantially. Each fold is evaluated on
    # its own held-out QC values, never pooled across the two scales.
    heldout.iloc[0, :3] = [50, 50, 50]
    heldout.iloc[0, 3:] = [500, 500, 500]
    heldout.iloc[1, :3] = [200, 200, 200]
    heldout.iloc[1, 3:] = [20, 20, 20]

    result = featurewise_heldout_qc_gain(
        original,
        heldout,
        expected,
        batches,
        qc,
        folds,
        seed=7,
        n_bootstrap=250,
    )

    assert result["status"] == "available"
    assert result["score"] == 1.0
    assert result["ci95"] == [1.0, 1.0]
    assert result["expected_unit_count"] == 4
    assert result["scored_unit_count"] == 4
    assert result["prediction_coverage"] == 1.0
    assert {row["fold_id"] for row in result["feature_evidence"]} == {0, 1}


def test_incomplete_holdouts_score_zero_with_fixed_denominator():
    """Count unsupported predictions as zero against the planned denominator."""
    original, folds, qc, batches, expected = _example()
    heldout = original.copy()
    heldout.iloc[0, :3] = [50, 50, 50]
    heldout.iloc[0, 3:] = [60, 60, 60]
    heldout.iloc[1, :3] = [80, 80, 80]
    heldout.iloc[1, 3:] = [70, 70, 70]
    heldout.iloc[0, :3] = np.nan

    result = featurewise_heldout_qc_gain(
        original,
        heldout,
        expected,
        batches,
        qc,
        folds,
        seed=3,
    )

    assert result["expected_unit_count"] == 4
    assert result["scored_unit_count"] == 3
    assert result["score"] == 0.75
    assert result["prediction_coverage"] == 0.75
    missing = [
        row
        for row in result["feature_evidence"]
        if row["feature_id"] == "feature_a" and row["fold_id"] == 0
    ]
    assert len(missing) == 1 and missing[0]["gain_score"] == 0


def test_no_output_still_reports_input_supported_holdout_units():
    """Retain eligible input units in the audit even when no output is
    available.
    """
    original, folds, qc, batches, expected = _example()
    result = featurewise_heldout_qc_gain(
        original,
        None,
        expected,
        batches,
        qc,
        folds,
    )
    assert result["status"] == "unavailable"
    assert result["expected_unit_count"] == 4
    assert result["score"] == 0.0


def test_shared_fold_plan_preserves_minimum_heldout_qcs_for_rsd_scoring():
    """Reserve enough held-out QCs per fold to estimate dispersion."""
    eight_qcs = assign_qc_folds(
        np.repeat("B1", 8),
        np.ones(8, dtype=bool),
        5,
        19,
        order_array=np.arange(8, dtype=float),
        min_heldout_qc=3,
    )
    labels, counts = np.unique(eight_qcs[eight_qcs >= 0], return_counts=True)
    assert len(labels) == 2
    assert counts.tolist() == [4, 4]

    five_qcs = assign_qc_folds(
        np.repeat("B1", 5),
        np.ones(5, dtype=bool),
        5,
        19,
        order_array=np.arange(5, dtype=float),
        min_heldout_qc=3,
    )
    assert (five_qcs == -1).all()
