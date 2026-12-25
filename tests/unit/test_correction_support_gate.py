"""Shared correction support controls fallback and paired score evidence."""

import numpy as np
import pandas as pd
import pytest

from pimqc.processing.correction import SignalCorrector
from tests.datasets import correction_dataset as _supported_dataset


def test_full_block_delivery_separates_identity_passthrough_and_failures(
    monkeypatch,
):
    """Distinguish unchanged fits from unsupported blocks and fitting
    failures.
    """
    from pimqc.processing.correction import analysis

    class Provider:
        def __init__(self, **kwargs):
            pass

        def fit_transform(self, intensity_df, **kwargs):
            full = intensity_df.copy()
            full.loc["F0"] = np.nan
            full.loc["F1", full.columns[1]] = np.nan
            return {"Corrected": (full, None)}

    monkeypatch.setattr(analysis, "RegressionCorrector", Provider)
    data = _supported_dataset(4)
    raw = data.intensity.copy()
    raw.loc["F2", raw.columns[0]] = np.nan  # Three QC observations remain.
    raw.loc["F3"] = np.nan
    dataset = type(data).from_tables(
        raw,
        data.sample_metadata,
        data.feature_metadata,
        schema=data.schema,
        context=data.context,
    )
    result = SignalCorrector(dataset, base_est="QC-SVR").run_signal_correction()
    batch = result.audit.metrics["selection"]["full_blocks"]["by_batch"][0]
    assert (
        batch["applied_blocks"],
        batch["partial_output_blocks"],
        batch["failed_output_blocks"],
        batch["unsupported_passthrough_blocks"],
        batch["no_observed_input_blocks"],
    ) == (17, 1, 1, 1, 1)
    assert batch["fitted_blocks_with_native_evidence"] is None
    pd.testing.assert_series_equal(
        result.data["Corrected"].intensity.loc["F2"], raw.loc["F2"]
    )


def test_runtime_qc_thresholds_refresh_shared_support_policy():
    """Apply call-time QC gates when constructing support and metric rules."""
    data = _supported_dataset(3)
    engine = SignalCorrector(data)
    result = engine.run_signal_correction(
        base_est="QC-SVR",
        min_qc_for_correction=3,
        min_qc_for_oof=5,
        min_distinct_orders=3,
    )
    policy = result.audit.metrics["selection"]["qc_support_policy"]
    assert engine.support_policy.min_qc_for_correction == 3
    assert policy["min_qc_for_correction"] == 3
    assert engine.config["feature_batch_qc_support"]["policy"] == policy
    assert engine.config["oof_support"]["common_evidence"] is False


def test_common_support_requires_four_distinct_orders_in_full_and_each_fold():
    """Check the four-order training requirement separately for Full and OOF
    fits.
    """
    from pimqc.processing.correction.qc_validation import (
        build_feature_batch_qc_support,
    )

    values = pd.DataFrame([[10.0, 11.0, 12.0, 13.0, 14.0]])
    batch, qc = np.repeat("B1", 5), np.ones(5, dtype=bool)
    full_bad = build_feature_batch_qc_support(
        values, batch, qc, np.array([0.0, 1.0, 2.0, 2.0, 2.0])
    )
    assert not full_bad["full_eligible"].iloc[0, 0]
    assert full_bad["records"][0]["reason"] == "feature_qc_orders_not_distinct"
    fold_bad = build_feature_batch_qc_support(
        values,
        batch,
        qc,
        np.array([0.0, 1.0, 2.0, 2.0, 3.0]),
        fold_ids=np.arange(5),
    )
    assert fold_bad["full_eligible"].iloc[0, 0]
    assert not fold_bad["oof_eligible"].iloc[0, 0]
    assert (
        fold_bad["records"][0]["reason"] == "oof_training_orders_not_distinct"
    )


def test_explicit_all_negative_fold_vector_disables_oof_without_redraw():
    """Full-fallback uses an explicit sentinel vector, never a fresh split."""
    from pimqc.processing.correction.qc_validation import resolve_qc_folds

    batches = np.repeat(["B1", "B2"], 5)
    qc = np.ones(10, dtype=bool)
    disabled = np.full(10, -1, dtype=int)
    resolved = resolve_qc_folds(
        batches,
        qc,
        cv_folds=5,
        random_state=917,
        fold_ids=disabled,
        order_array=np.arange(10, dtype=float),
    )
    assert np.array_equal(resolved, disabled)


def test_featurewise_rsd_masks_before_and_after_on_same_support():
    """Compute before and after QC-RSD on the same eligible cells."""
    columns = pd.MultiIndex.from_arrays(
        [["QC"] * 8, ["B1"] * 4 + ["B2"] * 4], names=["Sample Type", "Batch"]
    )
    before = pd.DataFrame(
        [[10.0, 20.0, 30.0, 40.0, 1.0, 100.0, 1.0, 100.0]],
        index=["F"],
        columns=columns,
    )
    after = before.copy()
    after.iloc[:, :4] = 25.0
    support = pd.DataFrame(
        [[True] * 4 + [False] * 4], index=before.index, columns=columns
    )
    after.attrs["evaluation_support_mask"] = support
    result = SignalCorrector.calculate_featurewise_qc_rsd_improvement(
        before, after
    )
    assert result["score"] == pytest.approx(1.0)
    assert result["support_count"] == result["evaluated_count"] == 1


def test_oof_paired_d_ratio_excludes_feature_batch_ineligible_cells(
    monkeypatch,
):
    """Exclude ineligible feature-batch cells from paired OOF D-ratios."""
    from pimqc.processing.correction import analysis

    class Provider:
        def __init__(self, *args, **kwargs):
            pass

        def fit_transform(self, intensity_df, **kwargs):
            return {"Corrected": (intensity_df.copy(), intensity_df.copy())}

    monkeypatch.setattr(analysis, "RegressionCorrector", Provider)
    first, second = _supported_dataset(8), _supported_dataset(4)
    first_values = first.intensity.copy()
    qc_names = first.sample_metadata.index[
        first.sample_metadata["Sample Type"] == "QC"
    ]
    first_values.loc["F0", qc_names[2:6]] = np.nan
    second_values = second.intensity.copy()
    second_values.columns = [f"B2_{x}" for x in second_values.columns]
    second_meta = second.sample_metadata.copy()
    second_meta.index = second_values.columns
    second_meta["Batch"] = "B2"
    data = type(first).from_tables(
        pd.concat([first_values, second_values], axis=1),
        pd.concat([first.sample_metadata, second_meta]),
        first.feature_metadata,
        schema=first.schema,
        context=first.context,
    )
    result = SignalCorrector(
        data, base_est="QC-SVR", cv_folds=5
    ).run_signal_correction()
    constraint = result.audit.candidate_results["QC-SVR"]["oof_constraint"]
    assert (
        constraint["paired_feature_count"]
        == constraint["expected_feature_count"]
        == 19
    )
    assert (
        constraint["paired_qc_count"]
        == constraint["expected_qc_count"]
        == 19 * 8
    )
    assert all(
        row["feature_id"] != "F0" and row["paired_qc_count"] == 8
        for row in constraint["feature_evidence"]
    )
    assert constraint["score"] == 1.0


def test_featurewise_oof_zero_no_evidence_and_partial_coverage():
    """Distinguish zero agreement, missing measurements, and partial feature
    coverage.
    """
    from pimqc.processing.correction.oof_consistency import (
        original_oof_support,
        featurewise_oof_consistency,
    )

    frame = pd.DataFrame(
        [
            [10.0, 10.0, 10.0, 10.0, 10.0, 20.0, 30.0],
            [10.0, 12.0, 13.0, 15.0, 20.0, 25.0, 50.0],
        ],
        index=["A", "B"],
    )
    qc = np.array([True] * 4 + [False] * 3)
    batches = np.repeat("B1", len(qc))
    folds = np.array([-1, 0, 1, 2, -1, -1, -1])
    expected = original_oof_support(frame, batches, qc, ~qc, folds, None)
    assert qc.tolist() == [True] * 4 + [False] * 3

    def score(oof):
        return featurewise_oof_consistency(
            frame, frame, oof, expected, batches, qc, ~qc
        )

    identity = score(frame)
    assert identity["score"] == 0.5
    assert identity["conditional_score"] == 1.0
    assert identity["expected_qc_count"] == 6
    assert identity["feature_evidence"][0]["full_d_ratio"] == 0
    assert identity["feature_evidence"][0]["double_zero_d_ratio"]
    assert identity["feature_evidence"][0]["agreement"] is None
    assert identity["double_zero_feature_count"] == 1

    partial = frame.copy()
    partial.iloc[0, 1:4] = np.nan
    evidence = score(partial)
    assert evidence["conditional_score"] == 1
    assert (
        evidence["score"]
        == evidence["feature_coverage"]
        == evidence["coverage"]
        == 0.5
    )
    assert evidence["feature_evidence"][0]["agreement"] is None
    partial.iloc[1, 1:4] = np.nan
    partial.iloc[0, 1:4] = 10.0
    assert score(partial)["score"] is None
    partial.iloc[0, 1:4] = [8.0, 10.0, 12.0]
    zero = score(partial)
    assert zero["status"] == "available"
    assert zero["conditional_score"] == zero["score"] == 0.0
    assert zero["feature_evidence"][0]["full_qc_rsd"] == 0
    assert zero["feature_evidence"][0]["oof_qc_rsd"] == pytest.approx(0.2)
    assert zero["directional_deltas"]["qc_rsd"]["median"] == pytest.approx(20.0)
    assert score(None)["score"] is None
    assert score(None)["coverage"] == 0


def test_oof_agreement_detects_swapped_features_with_identical_metric_medians():
    """Detect opposing feature-level shifts even when aggregate medians
    coincide.
    """
    from pimqc.processing.correction.oof_consistency import (
        original_oof_support,
        featurewise_oof_consistency,
    )

    full = pd.DataFrame(
        [[9.0, 10.0, 11.0, 1.0, 3.0, 5.0], [1.0, 10.0, 19.0, 1.0, 3.0, 5.0]]
    )
    held_out = full.iloc[::-1].set_axis(full.index)
    qc = np.array([True] * 3 + [False] * 3)
    batch = np.repeat(1, len(qc))
    expected = original_oof_support(
        full, batch, qc, ~qc, np.array([0, 1, 2, -1, -1, -1]), None
    )
    score = featurewise_oof_consistency(
        full, full, held_out, expected, batch, qc, ~qc
    )
    assert score["full_rsd_on_oof_support"] == score["oof_rsd_on_oof_support"]
    assert (
        score["full_d_ratio_on_oof_support"]
        == score["oof_d_ratio_on_oof_support"]
    )
    assert 0 < score["score"] < 1
    np.testing.assert_allclose(
        [
            score["directional_deltas"]["qc_rsd"][key]
            for key in ("q10", "q25", "median", "q75", "q90")
        ],
        [-64, -40, 0, 40, 64],
    )
