"""Feature grouping and quality gates for the paired Subject workflow."""

import numpy as np
import pandas as pd
import pytest

from pimqc.config.schema import PipelineConfig
from pimqc.dataset import build_dataset
from pimqc.plotting.filtering import FilteringPlotter
from pimqc.processing.filtering import (
    FeatureMissingValueFilter,
    FeatureQualityFilter,
)
from pimqc.processing.filtering.missingness_diagnostics import (
    subject_evidence_summary,
)
from pimqc.processing.filtering.runner import (
    QualityFilteringStageRunner,
    feature_filtering_decisions,
)


def _dataset():
    ids = [f"S{i}" for i in range(13)]
    samples = pd.DataFrame(
        {
            "Sample Name": ids,
            "Sample Type": ["QC"] * 4 + ["Sample"] * 8 + ["Blank"],
            "Batch": "B1",
            "Inject Order": range(13),
            "Bio Group": ["QC"] * 4 + ["A"] * 4 + ["B"] * 4 + ["Blank"],
        }
    )
    rescue_subjects = [np.nan] * 4 + [100.0] * 4
    features = {
        "complete": [100.0] * 12 + [1.0],
        "rescued_high_rsd": [1.0, 1.0, 1.0, 100.0] + rescue_subjects + [0.0],
        "rescued_one_qc": [np.nan] * 3 + [100.0] + rescue_subjects + [0.0],
        "rescued_blank_fail": [np.nan] * 3
        + [100.0]
        + rescue_subjects
        + [100.0],
        "standard_one_qc": [np.nan] * 3 + [200.0] + [100.0] * 8 + [0.0],
        "too_sparse": [np.nan] * 12 + [1.0],
    }
    return build_dataset(
        samples,
        pd.DataFrame.from_dict(features, orient="index", columns=ids),
        PipelineConfig().model_dump(),
    )


def test_joint_filter_run_override_enables_paired_subject_profile():
    """Apply the paired sample tests when the run requests the joint policy."""
    result = FeatureMissingValueFilter(
        _dataset()
    ).run_filter_features_by_missingness(joint_test_routing=True)
    diagnostics = result.audit.tables["missingness_distribution_diagnostics"]
    assert set(diagnostics.profile) == {"metabimpute_legacy"}
    assert set(diagnostics.test) == {"truncated_KS", "Cucconi"}


def test_step02_exports_one_dashboard_and_aligned_subject_trace(
    tmp_path, monkeypatch
):
    """Check the filtering dashboard and the matching per-feature sample
    trace.
    """
    from pimqc.processing.filtering.missingness_diagnostics import (
        subject_test_counts,
    )

    rendered = []
    monkeypatch.setattr(
        FilteringPlotter,
        "save_and_show_pw",
        lambda self, pw_obj, file_path: rendered.append((pw_obj, file_path)),
    )
    for suffix in ("svg", "pdf"):
        (tmp_path / f"MV_Threshold_Diagnostics.{suffix}").touch()
    stage = FeatureMissingValueFilter(_dataset())
    result = stage.run_filter_features_by_missingness(
        output_dir=tmp_path, joint_test_routing=True
    )
    assert len(rendered) == 1 and rendered[0][1].endswith(
        "MV_Classification_Dashboard.svg"
    )
    assert {"flowchart", "s1", "s2", "s3"} <= set(rendered[0][0].bricks_dict)
    assert "subject_route_evidence" not in rendered[0][0].bricks_dict
    assert not list(tmp_path.glob("MV_Threshold_Diagnostics.*"))

    tracking = pd.read_csv(
        tmp_path / "Filtering_Tracking_MV_Features.csv", index_col=0
    )
    summary_file = tmp_path / "Subject_Test_Summary.csv"
    summary = pd.read_csv(summary_file, index_col=0)
    pd.testing.assert_frame_equal(
        summary, subject_test_counts(tracking), check_names=False
    )
    assert summary.at["Total", "Total"] == len(_dataset().feature_ids)
    assert summary.at["Excluded", "Undetermined"] == 1
    detail = result.audit.tables["missingness_distribution_diagnostics"]
    for name, test in (("KS", "truncated_KS"), ("Cucconi", "Cucconi")):
        rows = (
            detail.loc[detail.test.eq(test)]
            .set_index("feature")
            .loc[tracking.index]
        )
        for field in ("status", "reason", "requested_replicates"):
            pd.testing.assert_series_equal(
                tracking[f"Subject_{name}_{field}"],
                rows[field],
                check_names=False,
            )
    assert (
        tracking.at["complete", "Subject_KS_reason"]
        == "All subject values observed."
    )
    assert tracking.at["too_sparse", "Subject_Prescreen"] == "excluded_ge_0.80"

    plain = stage.run_filter_features_by_missingness(
        output_dir=tmp_path, joint_test_routing=False
    )
    assert "subject_test_summary" not in plain.audit.tables
    assert not summary_file.exists()


def test_pair_groups_require_two_valid_adjusted_results():
    """Require two valid adjusted results to classify a feature by the test
    pair.
    """
    expected = {
        "both": "dual_rejection",
        "neither": "dual_nonrejection",
        "ks": "ks_only",
        "cu": "cucconi_only",
        "failed": "undetermined",
        "incomplete_pair": "undetermined",
        "pre": "undetermined",
        "complete": "subject_complete",
    }
    rows = []
    for feature, pair in zip(
        expected,
        [
            (0.05, 0.03),
            (0.3, 0.6),
            (0.05, 0.6),
            (0.3, 0.05),
            (0.008, None),
            (None, 0.003),
            (None, None),
            (None, None),
        ],
    ):
        for test, q in zip(("truncated_KS", "Cucconi"), pair):
            if feature == "incomplete_pair" and test == "truncated_KS":
                continue
            rows.append(
                {
                    "feature": feature,
                    "test": test,
                    "status": "ok" if q is not None else "failed",
                    "p_value": q,
                    "q_bh": q,
                    "statistic": 1 if q is not None else None,
                    "reason": None if q is not None else "test unavailable",
                    "legacy_pretest": "no_missing_subject"
                    if feature == "complete"
                    else "not_selected_by_missingness_correlation"
                    if feature == "pre"
                    else "MAR_MNAR_candidate",
                }
            )
    summary = subject_evidence_summary(pd.DataFrame(rows))
    assert summary.subject_test_group.to_dict() == expected
    assert summary.at["failed", "Subject_Cucconi_reason"] == "test unavailable"


def test_no_actual_samples_preserves_reason_for_both_tests():
    """Explain both unavailable tests when there are no actual samples."""
    dataset = _dataset()
    sample_ids = dataset.sample_metadata.index[
        dataset.sample_metadata["Sample Type"].eq("QC")
    ]
    result = FeatureMissingValueFilter(
        dataset.with_intensity(dataset.intensity.loc[:, sample_ids]),
        joint_test_routing=True,
    ).filter_features_by_missingness()
    tracking = result.audit.feature_tracking
    assert tracking["subject_test_group"].eq("undetermined").all()
    assert tracking["Subject_Prescreen"].eq("no_subject_samples").all()
    for test in ("KS", "Cucconi"):
        assert tracking[f"Subject_{test}_status"].eq("not_applicable").all()
        assert (
            tracking[f"Subject_{test}_reason"]
            .eq("No actual samples available for this test.")
            .all()
        )
        assert tracking[f"Subject_{test}_q_bh"].isna().all()


@pytest.mark.parametrize("joint", [False, True])
def test_joint_policy_preserves_mv_screen_and_checks_rescue_precision(joint):
    """Preserve missingness screening and check precision for rescued
    features.
    """
    data = _dataset()
    feature = FeatureMissingValueFilter(
        data,
        {"FeatureFilter": {"joint_test_routing": joint}},
    ).filter_features_by_missingness()
    tracking = feature.audit.feature_tracking
    assert tracking.at["too_sparse", "Stage1_Status"] == "INVALID"
    assert str(tracking.subject_test_group.dtype) == "category"
    assert tracking.subject_test_group.dropna().index.equals(tracking.index)
    assert "too_sparse" not in feature.data.feature_ids
    md = feature.data.feature_metadata
    assert md.at["complete", "subject_test_group"] == "subject_complete"
    assert md.at["complete", "quality_route"] == "R-route"
    assert md.at["rescued_high_rsd", "quality_route"] == "S-route"
    if joint:
        assert set(
            feature.audit.tables["missingness_distribution_diagnostics"].profile
        ) == {"metabimpute_legacy"}
        for col in (
            "subject_test_group",
            "Subject_KS_q_bh",
            "Subject_Cucconi_q_bh",
            "Subject_Missingness_Evidence",
            "Subject_Cucconi_reason",
        ):
            pd.testing.assert_series_equal(
                md[col], tracking[col].reindex(md.index), check_names=False
            )

    # Reconstruct an independent quality stage with the opposite config.
    result = FeatureQualityFilter(
        feature.data,
        {"FeatureFilter": {"joint_test_routing": not joint}},
    ).filter_features_by_quality()
    quality = result.audit.feature_tracking
    assert quality.at["standard_one_qc", "Stage2_Status"] == "Drop"
    assert quality.at["rescued_blank_fail", "Ratio_Check"] == "Failed"
    assert quality.at["rescued_blank_fail", "RSD_Check"] == "Skipped"
    assert quality.at["rescued_one_qc", "Stage2_Status"] == "Keep"
    if joint:
        assert quality.at["rescued_high_rsd", "RSD_Check"] == "Failed"
        assert (
            quality.at["rescued_one_qc", "RSD_Check"] == "precision_unverified"
        )
        assert result.data.feature_metadata.at[
            "rescued_one_qc", "precision_unverified"
        ]
        assert result.audit.metrics["precision_unverified_count"] == 1
    else:
        assert quality.at["rescued_high_rsd", "Stage2_Status"] == "Keep"
        assert (
            quality.at["rescued_high_rsd", "RSD_Check"] == "Exempted (S-route)"
        )


@pytest.mark.parametrize(
    "joint,policy", [(False, "evaluate"), (True, "exempt")]
)
def test_explicit_rescued_precision_rule_is_independent_of_subject_tests(
    joint, policy
):
    """Apply the configured rescue rule independently of sample test results."""
    feature = FeatureMissingValueFilter(
        _dataset(), {"FeatureFilter": {"joint_test_routing": joint}}
    ).filter_features_by_missingness()
    result = FeatureQualityFilter(
        feature.data, rescued_qc_rsd_policy=policy
    ).filter_features_by_quality()
    assert result.audit.metrics["rescued_qc_rsd_policy"] == policy
    assert result.audit.metrics["joint_test_routing"] == joint
    expected = "Failed" if policy == "evaluate" else "Exempted (S-route)"
    assert (
        result.audit.feature_tracking.at["rescued_high_rsd", "RSD_Check"]
        == expected
    )


def test_joined_quality_audit_covers_all_input_features(tmp_path):
    """Retain all input features in the combined filtering audit."""
    feature = FeatureMissingValueFilter(
        _dataset(),
        {"FeatureFilter": {"joint_test_routing": True}},
    ).filter_features_by_missingness()
    upstream = feature.audit.feature_tracking
    runner = QualityFilteringStageRunner(
        FeatureQualityFilter(feature.data),
        tmp_path,
        idx_mar=None,
        idx_mnar=None,
        missingness_tracking=upstream,
    )
    result = runner.compute()
    runner.export(result)
    output = tmp_path / "Feature_Filtering_Decisions.csv"
    decisions = pd.read_csv(output, index_col=0)
    assert decisions.index.equals(upstream.index)
    assert decisions.final_decision.to_dict() == {
        "complete": "retained",
        "rescued_high_rsd": "removed_qc_rsd",
        "rescued_one_qc": "retained",
        "rescued_blank_fail": "removed_blank_qc",
        "standard_one_qc": "removed_qc_rsd",
        "too_sparse": "removed_missingness",
    }
    assert decisions.at["rescued_one_qc", "RSD_Check"] == "precision_unverified"
    assert (
        decisions.at["rescued_one_qc", "Quality-filtering status"] == "Retained"
    )
    assert "Stage2_Status" not in decisions
    assert "Zero_Detection_Batches" in decisions
    assert (
        decisions.at["too_sparse", "Quality-filtering status"] == "Not reached"
    )
    assert pd.notna(decisions.at["too_sparse", "exclusion_reason"])
    assert pd.isna(decisions.at["complete", "exclusion_reason"])
    summary = pd.read_csv(
        tmp_path / "Quality_Filtering_Summary.csv", index_col=0
    )
    pd.testing.assert_frame_equal(
        summary, result.audit.tables["quality_filtering_summary"]
    )
    assert summary["All features"].to_dict() == {
        "Retained": 2,
        "Excluded by Blank/QC gate": 1,
        "Excluded by QC-RSD gate": 2,
        "Entered quality filtering": 5,
    }
    with pytest.raises(ValueError, match="Step 04 IDs"):
        feature_filtering_decisions(
            upstream, result.audit.feature_tracking.iloc[1:]
        )
    runner.missingness_tracking = None
    runner.export(result)
    assert not output.exists()
