"""Use paired Subject tests to route original gaps in the primary matrix."""

import numpy as np
import pandas as pd
import pytest

from pimqc.core import MetaboDataset
from pimqc.processing.imputation import MissingValueImputer
from tests.imputation_fixtures import role_aware_design as _design


@pytest.mark.parametrize("legacy_columns", [False, True])
def test_paired_tests_change_actions_with_identical_quality_and_support(
    legacy_columns,
):
    """Change paired test results while keeping quality and support fixed."""
    raw, meta, features = _design()
    raw.loc[:, "aa"] = np.nan
    raw.loc["G", ["ab", "qa", "aa2"]] = np.nan
    features["quality_route"] = "R-route"
    features["correction_missing_samples"] = [(), ("ab",), (), (), (), ()]
    features["subject_test_group"] = [
        "dual_rejection",
        "dual_nonrejection",
        "ks_only",
        "cucconi_only",
        "undetermined",
        "undetermined",
    ]
    features["Subject_Missingness_Evidence"] = [
        "dual_reference_rejection",
        "dual_reference_not_rejected",
        "discordant",
        "discordant",
        "insufficient_evidence",
        "no_detected_missingness_dependence",
    ]
    features["Subject_KS_q_bh"] = [0.01, 0.3, 0.01, 0.5, np.nan, np.nan]
    features["Subject_Cucconi_q_bh"] = [0.02, 0.6, 0.9, 0.05, np.nan, np.nan]
    if legacy_columns:
        features = features.drop(columns="subject_test_group")
    # G has observed support for both groups and batches. Origin, role,
    # matched evidence, and the paired tests decide its four different gaps.
    raw.loc["G", "aa"] = 7
    raw.loc["G", "ba"] = np.nan
    evidence = [
        dict(feature="G", role="Subject", batch="two", source="dilution series")
    ]
    result = MissingValueImputer(
        MetaboDataset.from_tables(raw, meta, features),
        r_route_method="Median",
        s_route_method="Row-wise",
        imputation_policy="joint_tests",
        censoring_evidence=evidence,
    ).transform_imputation()

    rows = result.audit.route_entries.set_index(["feature", "sample"])
    assert rows.at[("F", "aa"), "reason"] == "joint_tests_dual_rejection"
    assert rows.at[("G", "ba"), "action"] == "retained_na"
    assert rows.at[("G", "ba"), "reason"] == "joint_tests_dual_nonrejection"
    assert rows.at[("G", "ab"), "reason"] == "correction_gap"
    assert rows.at[("G", "qa"), "reason"] == "supported_reconstruction"
    assert rows.at[("G", "aa2"), "action"] == "left_censored"
    assert rows.at[("G", "aa2"), "evidence_source"] == "dilution series"
    for feature, test in [("H", "ks"), ("I", "cucconi")]:
        reason = rows.at[(feature, "aa"), "reason"]
        assert reason == f"joint_tests_{test}_only"
        assert pd.isna(result.data.intensity.loc[feature, "aa"])
    for feature in ["J", "K"]:
        cell = rows.loc[(feature, "aa")]
        assert cell.reason == "joint_tests_undetermined"
        assert (
            cell.subject_evidence
            == features.at[feature, "Subject_Missingness_Evidence"]
        )
        assert pd.isna(result.data.intensity.loc[feature, "aa"])
    observed = raw.notna()
    assert np.allclose(
        result.data.intensity.to_numpy()[observed.to_numpy()],
        raw.to_numpy()[observed.to_numpy()],
    )
    metrics = result.audit.metrics["missingness_routing"]
    reason_counts = metrics["reason_counts"]
    assert reason_counts["joint_tests_undetermined"] == 2
    actions = metrics["subject_original_by_pattern"]
    assert actions["dual_nonrejection"] == {
        "retained_na": 1,
        "left_censored": 1,
    }
    assert metrics["counts"] == {
        "reconstruction": 3,
        "left_censored": 1,
        "retained_na": 5,
    }
    assert result.audit.metrics["imputation_status"] == "Partial"


def test_standalone_joint_policy_handles_missing_evidence_and_no_support():
    """Handle missing evidence and absent donors in standalone imputation."""
    raw, meta, features = _design()
    features = features[["quality_route"]].copy()
    raw.loc["F", ["qa", "qb"]] = np.nan
    raw.loc["G", ["ba", "bb", "bb2"]] = np.nan
    raw.loc["H", "aa"] = np.nan
    data = MetaboDataset.from_tables(raw, meta, features)
    result = MissingValueImputer(
        data,
        imputation_policy="joint_tests",
        r_route_method="Median",
    ).transform_imputation()
    rows = result.audit.route_entries.set_index(["feature", "sample"])
    assert rows.loc["F", "reason"].eq("supported_reconstruction").all()
    np.testing.assert_allclose(
        result.data.intensity.loc["F", ["qa", "qb"]],
        raw.at["F", "q2"],
        rtol=1e-12,
    )
    assert rows.loc["G", "reason"].eq("no_subject_group_observations").all()
    assert rows.at[("H", "aa"), "subject_evidence"] == "not_evaluated"
    reason = rows.at[("H", "aa"), "reason"]
    assert reason == "joint_tests_undetermined"
    assert pd.isna(result.data.intensity.at["H", "aa"])
    sensitivity = MissingValueImputer(
        data,
        imputation_policy="role_aware",
        r_route_method="Median",
    ).transform_imputation()
    expected = np.median(raw.loc["H", ["ab", "ba", "bb", "aa2", "bb2"]])
    assert sensitivity.data.intensity.at["H", "aa"] == pytest.approx(expected)


def test_empty_role_mask_has_zero_count_and_undefined_reconstruction_error():
    """Report zero masked cells and undefined error for an empty role."""
    frame = pd.DataFrame(index=["feature"])
    metrics, observed, predicted = MissingValueImputer.compute_stratified_nrmse(
        frame, frame, frame.astype(bool)
    )
    assert observed.size == predicted.size == 0
    assert metrics["Count_Low"] == metrics["Count_High"] == 0
    assert np.isnan(metrics["NRMSE_Total"])


def test_stratified_nrmse_rejects_misaligned_inputs():
    """Reject mismatched labels, shapes, and non-boolean evaluation masks."""
    truth = pd.DataFrame([[1.0, 3.0]], index=["feature"], columns=["s1", "s2"])
    prediction = truth.loc[:, ["s2", "s1"]]
    mask = pd.DataFrame(True, index=truth.index, columns=truth.columns)
    with pytest.raises(ValueError, match="column indexes"):
        MissingValueImputer.compute_stratified_nrmse(truth, prediction, mask)

    row_prediction = pd.DataFrame(
        [[1.0], [3.0]], index=["feature_b", "feature_a"], columns=["s1"]
    )
    row_truth = pd.DataFrame(
        [[1.0], [3.0]], index=["feature_a", "feature_b"], columns=["s1"]
    )
    row_mask = pd.DataFrame(
        True, index=row_truth.index, columns=row_truth.columns
    )
    with pytest.raises(ValueError, match="row indexes"):
        MissingValueImputer.compute_stratified_nrmse(
            row_truth, row_prediction, row_mask
        )

    mask_rows = row_mask.iloc[::-1]
    with pytest.raises(ValueError, match="row indexes"):
        MissingValueImputer.compute_stratified_nrmse(
            row_truth, row_truth, mask_rows
        )

    mask_columns = mask.loc[:, ["s2", "s1"]]
    with pytest.raises(ValueError, match="column indexes"):
        MissingValueImputer.compute_stratified_nrmse(truth, truth, mask_columns)

    with pytest.raises(ValueError, match="identical shapes"):
        MissingValueImputer.compute_stratified_nrmse(
            truth, truth.iloc[:, :1], mask
        )

    with pytest.raises(TypeError, match="boolean"):
        MissingValueImputer.compute_stratified_nrmse(
            truth, truth, mask.astype(int)
        )
