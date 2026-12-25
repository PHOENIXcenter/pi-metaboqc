"""One original-observation policy for fitting and post-output evaluation."""

from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd
import pytest

from pimqc.processing.correction.execution import (
    CorrectionFoldPlan,
    run_correction_validation,
)
from pimqc.processing.correction.qc_validation import (
    QC_SUPPORT_POLICY,
    QCSupportPolicy,
    assign_qc_folds,
    build_feature_batch_evaluation_support,
    build_feature_batch_qc_support,
)


def test_shared_policy_is_immutable_and_audit_copy_is_detached():
    """Check that editing an audit copy cannot alter the shared QC policy."""
    with pytest.raises(FrozenInstanceError):
        QC_SUPPORT_POLICY.min_qc_for_correction = 1
    with pytest.raises(ValueError):
        QCSupportPolicy(min_qc_for_correction=1)
    metadata = QC_SUPPORT_POLICY.as_dict()
    metadata["min_qc_for_metric"] = 1
    assert QC_SUPPORT_POLICY.min_qc_for_metric == 3


@pytest.mark.parametrize("valid_count", range(6))
def test_original_support_thresholds_for_zero_through_five_qcs(valid_count):
    """Check fitting and evaluation gates across zero to five observed QCs."""
    values = np.full((1, 5), np.nan)
    values[:, :valid_count] = np.arange(valid_count) + 1.0
    before = pd.DataFrame(values)
    qc = np.ones(5, dtype=bool)
    fit = build_feature_batch_qc_support(
        before,
        None,
        qc,
        np.arange(5.0),
        fold_ids=np.arange(5),
    )
    assert bool(fit["full_eligible"].iat[0, 0]) == (valid_count >= 4)
    assert bool(fit["oof_eligible"].iat[0, 0]) == (valid_count >= 5)
    # Completing the output never turns missing original QCs into evidence.
    evaluation = build_feature_batch_evaluation_support(
        before,
        before.fillna(20.0),
        None,
        qc,
    )
    assert bool(evaluation["qc_eligible"].iat[0, 0]) == (valid_count >= 3)
    assert evaluation["records"][0]["paired_qc_count"] == valid_count


@pytest.mark.parametrize("strategy", ["random", "blocked"])
@pytest.mark.parametrize("requested_folds", [2, 3, 5])
@pytest.mark.parametrize("reserve_anchors", [False, True])
def test_five_qcs_increase_folds_to_retain_four_training_observations(
    strategy,
    requested_folds,
    reserve_anchors,
):
    """Keep four training QCs per fold under each anchor policy and split
    strategy.
    """
    qc = np.ones(5, dtype=bool)
    orders = np.arange(5.0)
    folds = assign_qc_folds(
        None,
        qc,
        requested_folds,
        11,
        strategy=strategy,
        order_array=orders,
        reserve_boundary_anchors=reserve_anchors,
    )
    assert np.unique(folds[folds >= 0]).size == (3 if reserve_anchors else 5)
    for fold in np.unique(folds[folds >= 0]):
        assert np.sum(folds != fold) == 4
    if reserve_anchors:
        assert folds[0] == folds[-1] == -1
    result = build_feature_batch_qc_support(
        pd.DataFrame([[1.0, 2.0, 3.0, 4.0, 5.0]]),
        None,
        qc,
        orders,
        fold_ids=folds,
    )
    assert result["oof_eligible"].iat[0, 0]


def test_impossible_distinct_training_orders_disable_batch_folds():
    """Disable folds when training order requirements cannot be met."""
    folds = assign_qc_folds(
        None,
        np.ones(5, dtype=bool),
        3,
        11,
        order_array=np.array([0.0, 1.0, 2.0, 3.0, 3.0]),
    )
    np.testing.assert_array_equal(folds, np.full(5, -1))


def test_configured_policy_allows_three_qc_full_support_without_oof():
    """Honor configurable Full support while retaining a separate OOF gate."""
    policy = QCSupportPolicy(
        min_qc_for_correction=3,
        min_qc_for_oof=5,
        min_distinct_orders=3,
    )
    frame = pd.DataFrame([[1.0, 2.0, 3.0]])
    qc = np.ones(3, dtype=bool)
    folds = assign_qc_folds(
        None,
        qc,
        3,
        11,
        order_array=np.arange(3.0),
        support_policy=policy,
    )
    np.testing.assert_array_equal(folds, np.full(3, -1))
    support = build_feature_batch_qc_support(
        frame,
        None,
        qc,
        np.arange(3.0),
        fold_ids=folds,
        support_policy=policy,
    )
    assert support["full_eligible"].iat[0, 0]
    assert not support["oof_eligible"].iat[0, 0]
    assert support["records"][0]["reason"] == "feature_oof_qc_below_minimum"
    assert support["policy"] == policy.as_dict()


@pytest.mark.parametrize(
    "values",
    [
        {"min_qc_for_correction": 0},
        {"min_qc_for_correction": True},
        {"min_qc_for_correction": 3, "min_qc_for_oof": 2},
        {"min_qc_for_correction": 3, "min_distinct_orders": 4},
    ],
)
def test_policy_rejects_inconsistent_thresholds(values):
    """Reject unsupported or internally inconsistent support policies."""
    with pytest.raises(ValueError):
        QCSupportPolicy(**values)


def test_metric_support_is_per_feature_and_batch_before_pooling():
    """Check within-batch observation counts for each feature before
    aggregation.
    """
    before = pd.DataFrame(
        [
            [10.0, 20.0, np.nan, 40.0, 50.0, np.nan],
            [10.0, 20.0, 30.0, 40.0, 50.0, np.nan],
        ],
        index=["two_per_batch", "first_batch_valid"],
    )
    qc = np.ones(6, dtype=bool)
    result = build_feature_batch_evaluation_support(
        before,
        before.fillna(100.0),
        np.repeat(["B1", "B2"], 3),
        qc,
    )
    support = result["evaluation_support_mask"]
    assert not support.loc["two_per_batch"].any()
    np.testing.assert_array_equal(
        support.loc["first_batch_valid"],
        [True, True, True, False, False, False],
    )


@pytest.mark.parametrize("valid_subjects", range(4))
def test_d_ratio_requires_three_original_subjects_in_each_batch(valid_subjects):
    """Require three observed Subjects wherever D-ratio contributes evidence."""
    before = pd.DataFrame([[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]])
    before.iloc[:, 3 + valid_subjects :] = np.nan
    qc = np.array([True, True, True, False, False, False])
    result = build_feature_batch_evaluation_support(
        before,
        before.fillna(99.0),
        None,
        qc,
        ~qc,
        require_subject=True,
    )
    assert bool(result["qc_eligible"].iat[0, 0])
    assert bool(result["d_ratio_eligible"].iat[0, 0]) == (valid_subjects == 3)
    assert result["original_support_mask"].to_numpy().any() == (
        valid_subjects == 3
    )


def test_failed_output_keeps_fixed_original_score_support():
    """Preserve the input-defined denominator when correction loses
    observations.
    """
    before = pd.DataFrame([[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]])
    after = before.copy()
    after.iat[0, 0] = np.nan
    qc = np.array([True, True, True, False, False, False])
    failed = build_feature_batch_evaluation_support(
        before,
        after,
        None,
        qc,
        ~qc,
        require_subject=True,
    )
    healthy = build_feature_batch_evaluation_support(
        before,
        before,
        None,
        qc,
        ~qc,
        require_subject=True,
    )
    assert failed["original_support_mask"].to_numpy().all()
    assert not failed["evaluation_support_mask"].to_numpy().any()
    assert failed["records"][0]["reason"] == "output_qc_below_metric_minimum"
    assert healthy["evaluation_support_mask"].to_numpy().all()
    pd.testing.assert_frame_equal(
        failed["original_support_mask"], healthy["original_support_mask"]
    )


def test_oof_metric_minimum_applies_to_pooled_singleton_folds_and_not_anchors():
    """Count held-out QCs across folds and exclude training-only anchors."""
    before = pd.DataFrame([[10.0, 20.0, 30.0, 40.0, 50.0]])
    folds = np.array([-1, 0, 1, 2, -1])
    qc = np.ones(5, dtype=bool)
    result = build_feature_batch_evaluation_support(
        before,
        before,
        None,
        qc,
        fold_ids=folds,
        is_oof=True,
    )
    assert result["records"][0]["paired_qc_count"] == 3
    np.testing.assert_array_equal(
        result["qc_support_mask"].iloc[0], [False, True, True, True, False]
    )
    after = before.copy()
    after.iat[0, 2] = np.nan
    failed = build_feature_batch_evaluation_support(
        before,
        after,
        None,
        qc,
        fold_ids=folds,
        is_oof=True,
    )
    assert not failed["evaluation_support_mask"].to_numpy().any()
    assert failed["original_support_mask"].to_numpy().sum() == 3


def test_input_support_mask_remains_authoritative_after_output_completion():
    """Limit evaluation to input-supported cells even when all outputs are
    finite.
    """
    before = pd.DataFrame([[10.0, 20.0, 30.0, 40.0, 50.0]])
    support = pd.DataFrame([[True, True, False, False, False]])
    result = build_feature_batch_evaluation_support(
        before,
        before,
        None,
        np.ones(5, dtype=bool),
        support_mask=support,
    )
    assert result["records"][0]["paired_qc_count"] == 2
    assert not result["evaluation_support_mask"].to_numpy().any()


def test_aligned_repeated_type_batch_labels_preserve_original_column_order():
    """Keep aligned duplicate labels in place and reject ambiguous
    realignment.
    """
    columns = pd.MultiIndex.from_arrays(
        [["QC"] * 6, ["B1"] * 3 + ["B2"] * 3],
        names=["Sample Type", "Batch"],
    )
    before = pd.DataFrame(
        [[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]], columns=columns
    )
    support = pd.DataFrame([[True] * 3 + [False] * 3], columns=columns)
    result = build_feature_batch_evaluation_support(
        before,
        before.copy(),
        columns.get_level_values("Batch"),
        np.ones(6, dtype=bool),
        support_mask=support,
    )
    pd.testing.assert_frame_equal(result["evaluation_support_mask"], support)
    with pytest.raises(ValueError, match="Realigning"):
        build_feature_batch_evaluation_support(
            before,
            before.iloc[:, ::-1],
            columns.get_level_values("Batch"),
            np.ones(6, dtype=bool),
        )


def test_runner_preserves_partial_output_and_publishes_shared_policy():
    """Keep successful folds and record the shared QC policy after a partial
    failure.
    """
    before = pd.DataFrame([[10.0, 20.0, 30.0, 40.0, 50.0]])
    qc = np.ones(5, dtype=bool)
    folds = assign_qc_folds(None, qc, 3, 11, order_array=np.arange(5.0))
    plan = CorrectionFoldPlan.from_arrays(qc, folds, sample_ids=before.columns)

    def predict(context):
        if context.fold_id == 0:
            raise RuntimeError("candidate-local fold failure")
        return {"Corrected": before.copy()}

    diagnostics = {}
    full, oof = run_correction_validation(
        before,
        predict,
        plan=plan,
        diagnostics=diagnostics,
    )["Corrected"]
    pd.testing.assert_frame_equal(full, before)
    assert diagnostics["oof_status"] == "partial"
    assert diagnostics["qc_support_policy"] == QC_SUPPORT_POLICY.as_dict()
    assert oof.iloc[:, folds == 0].isna().all().all()
    result = build_feature_batch_evaluation_support(
        before,
        oof,
        None,
        qc,
        fold_ids=folds,
        is_oof=True,
    )
    assert result["records"][0]["paired_qc_count"] == 4
    assert result["qc_eligible"].iat[0, 0]
