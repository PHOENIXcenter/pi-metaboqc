"""Tests for the correction support-domain and sequence contracts."""

import numpy as np
import pytest

from pimqc.processing.correction.qc_validation import (
    assign_qc_folds,
    build_fold_manifest,
    serialize_inject_order,
    validate_qc_sample_envelope,
    validate_fold_manifest,
    build_feature_batch_qc_support,
)


def _panel():
    batches = np.array(["B1"] * 10 + ["B2"] * 10)
    # Leading Blank, five QCs interleaved with Samples, terminal QC in each
    # batch.  The two boundary QCs remain training anchors.
    orders = np.arange(1, 21, dtype=float)
    qc = np.array(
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
            True,
            False,
            True,
            False,
            True,
            False,
            True,
            False,
            True,
            False,
            True,
        ]
    )
    sample = ~qc
    blank = np.zeros_like(qc)
    blank[[0, 10]] = True
    sample &= ~blank
    return batches, qc, sample, blank, orders


def test_sample_envelope_allows_boundary_blank_and_returns_trim_mask():
    """Identify boundary Blanks that can be trimmed to the QC envelope."""
    batches, qc, sample, blank, orders = _panel()
    result = validate_qc_sample_envelope(batches, qc, sample, blank, orders)
    np.testing.assert_array_equal(
        np.flatnonzero(result["boundary_blank_mask"]), [0, 10]
    )
    assert result["envelopes"]["B1"]["qc_count"] == 5


def test_sample_envelope_rejects_sample_outside_qc():
    """Reject a biological sample that would require extrapolation beyond
    QCs.
    """
    batches, qc, sample, blank, orders = _panel()
    sample[0] = True
    blank[0] = False
    with pytest.raises(ValueError, match="bracketed by QC"):
        validate_qc_sample_envelope(batches, qc, sample, blank, orders)


def test_serialized_order_restarts_by_batch_and_preserves_trimmed_positions():
    """Check per-batch order and position mapping after trimming boundary
    Blanks.
    """
    batches, qc, sample, blank, orders = _panel()
    active = np.ones(orders.size, dtype=bool)
    active[[0, 10]] = False
    serialized = serialize_inject_order(orders, batches, active_mask=active)
    assert serialized[0] == -1
    np.testing.assert_array_equal(serialized[1:10], np.arange(1, 10))
    np.testing.assert_array_equal(serialized[11:], np.arange(1, 10))


def test_anchor_aware_folds_keep_first_and_last_qc_in_training():
    """Reserve boundary QCs for training across all anchor-aware folds."""
    batches, qc, sample, blank, orders = _panel()
    folds = assign_qc_folds(
        batches,
        qc,
        cv_folds=3,
        random_state=11,
        order_array=orders,
        reserve_boundary_anchors=True,
    )
    for batch in np.unique(batches):
        idx = np.flatnonzero((batches == batch) & qc)
        idx = idx[np.argsort(orders[idx], kind="stable")]
        assert folds[idx[0]] == -1
        assert folds[idx[-1]] == -1
        assert set(folds[idx[1:-1]]) == {0, 1, 2}


def test_fold_manifest_round_trips_by_sample_id_not_column_position():
    """Resolve saved folds by sample ID after the input columns are
    reordered.
    """
    batches, qc, sample, blank, orders = _panel()
    ids = np.array([f"S{i}" for i in range(len(qc))])
    folds = assign_qc_folds(
        batches,
        qc,
        cv_folds=3,
        random_state=11,
        order_array=orders,
        reserve_boundary_anchors=True,
    )
    manifest = build_fold_manifest(ids, batches, qc, orders, folds)
    permuted = ids[
        [4, 1, 9, 0, 7, 2, 5, 3, 8, 6, 14, 11, 19, 10, 18, 12, 16, 13, 17, 15]
    ]
    index = {value: i for i, value in enumerate(ids)}
    take = np.array([index[value] for value in permuted])
    aligned = validate_fold_manifest(
        manifest, permuted, batches[take], qc[take], orders[take]
    )
    np.testing.assert_array_equal(aligned, folds[take])


def test_common_support_requires_four_real_training_qcs_per_fold():
    """Use original observed QCs for each fold's four-observation support
    gate.
    """
    import pandas as pd

    frame = pd.DataFrame([[1.0, 2.0, 3.0, 4.0, 5.0]])
    batches = np.repeat("B", 5)
    qc = np.ones(5, dtype=bool)
    orders = np.arange(5.0)
    bad = build_feature_batch_qc_support(
        frame,
        batches,
        qc,
        orders,
        fold_ids=np.array([0, 0, 1, 2, 3]),
    )
    assert bad["full_eligible"].iloc[0, 0]
    assert not bad["oof_eligible"].iloc[0, 0]
    assert bad["records"][0]["reason"] == "oof_training_qc_below_minimum"
    good = build_feature_batch_qc_support(
        frame,
        batches,
        qc,
        orders,
        fold_ids=np.arange(5),
    )
    assert good["oof_eligible"].iloc[0, 0]
    disabled = build_feature_batch_qc_support(
        frame,
        batches,
        qc,
        orders,
        fold_ids=np.full(5, -1),
    )
    assert not disabled["oof_eligible"].iloc[0, 0]


def test_common_fold_builder_does_not_split_insufficient_qcs():
    """Keep QCs unassigned when the common split cannot meet training
    support.
    """
    folds = assign_qc_folds(np.repeat("B", 4), np.ones(4, bool), 5, 123)
    np.testing.assert_array_equal(folds, [-1, -1, -1, -1])
