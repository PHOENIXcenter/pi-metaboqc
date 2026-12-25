"""Shared observation, numerical and frozen-selection contracts."""

import numpy as np
import pandas as pd
import pytest

from pimqc.processing.correction import SignalCorrector
from pimqc.statistics import reweight_scorecard


def metric_frame(qc, subjects, batch="B1"):
    """Build a single-feature fixture with labelled QC and Subject
    observations.
    """
    values = [*qc, *subjects]
    columns = pd.MultiIndex.from_arrays(
        [
            [f"{batch}_{i}" for i in range(len(values))],
            ["QC"] * len(qc) + ["Sample"] * len(subjects),
            [batch] * len(values),
        ],
        names=["Sample", "Sample Type", "Batch"],
    )
    return pd.DataFrame([values], index=["F"], columns=columns, dtype=float)


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e290])
def test_stage_d_ratio_and_rsd_are_intensity_unit_invariant(scale):
    """Rescale intensities and verify unchanged D-ratio and QC-RSD metrics."""
    before = metric_frame([10, 20, 30, 40], [10, 40, 80, 120]) * scale
    after = metric_frame([20, 23, 27, 30], [10, 40, 80, 120]) * scale
    result = SignalCorrector.calculate_featurewise_d_ratio(before, after)
    reference = SignalCorrector.calculate_featurewise_d_ratio(
        before / scale, after / scale
    )
    assert result["current_median"] == pytest.approx(
        reference["current_median"]
    )
    assert result["score"] == pytest.approx(reference["score"])
    assert SignalCorrector.calculate_median_qc_rsd(after) == pytest.approx(
        SignalCorrector.calculate_median_qc_rsd(after / scale)
    )


def test_metric_support_cannot_pool_inadequate_batches():
    """Require within-batch observations before pooling feature metrics."""
    frame = pd.concat(
        [
            metric_frame([10, 20], [10, 20, 30], "B1"),
            metric_frame([10, 20], [10, 20, 30], "B2"),
        ],
        axis=1,
    )
    assert SignalCorrector.extract_qc_rsd_series(frame).empty
    assert (
        SignalCorrector.calculate_featurewise_d_ratio(frame, frame)[
            "support_count"
        ]
        == 0
    )


def test_missing_candidate_block_keeps_original_score_denominator():
    """Keep unsupported candidate outputs in the input-defined denominator."""
    before = pd.concat(
        [
            metric_frame([10, 20, 30, 40], [10, 20, 30, 40], "B1"),
            metric_frame([10, 40, 80, 100], [10, 20, 30, 40], "B2"),
        ],
        axis=1,
    )
    after = before.copy()
    after.iloc[:, :4] = 25
    after.iloc[:, 8:12] = np.nan
    result = SignalCorrector.calculate_featurewise_d_ratio(before, after)
    assert result["support_count"] == 1
    assert result["evaluated_count"] == 0
    assert result["score"] == 0
    assert (
        SignalCorrector.calculate_featurewise_qc_rsd_improvement(before, after)[
            "score"
        ]
        == 0
    )
    assert (
        SignalCorrector.calculate_featurewise_qc_rsd_improvement(before, after)[
            "median_score"
        ]
        == 0
    )


def test_saturated_projection_cannot_get_perfect_d_score():
    """Mark a saturated projection ineligible for D-ratio improvement credit."""
    before = metric_frame([10, 20, 30, 40], [10, 20, 30, 40])
    after = metric_frame([1e-14] * 4, [1e-14, 2e-14, 3e-14, 4e-14])
    after.attrs["degenerate_projection"] = {"feature_ids": ["F"]}
    result = SignalCorrector.calculate_featurewise_d_ratio(before, after)
    assert result["support_count"] == 1
    assert result["evaluated_count"] == 0
    assert np.isnan(result["current_median"])
    assert result["score"] == 0


def test_correction_reweight_matches_exact_scores_with_unsupported_components():
    """Reweight on supported components and match the production score
    exactly.
    """
    from pimqc.statistics import build_scorecard

    values = {
        "qc_performance": 0.37,
        "heldout_qc_gain": 0.42,
        "sample_structure": np.nan,
        "oof_consistency": 0.91,
    }
    weights = {
        "qc_performance": 7,
        "heldout_qc_gain": 3,
        "sample_structure": 8,
        "oof_consistency": 11,
    }
    supported = {key: key != "sample_structure" for key in weights}
    score = SignalCorrector._correction_auto_score(
        values,
        supported,
        score_weights=weights,
    )
    canonical_weights = {
        key: weights[key]
        for key in (
            "qc_performance",
            "heldout_qc_gain",
            "oof_consistency",
            "sample_structure",
        )
    }
    card = build_scorecard(
        pd.DataFrame([{"method": "A", **values}]),
        stage="correction",
        profile="oof_scored",
        weights=canonical_weights,
        supported_components=supported,
    )
    assert reweight_scorecard(card)["candidates"][0]["score"] == score
