"""Regression tests for independently runnable filtering actions."""

import numpy as np
import pandas as pd
import pytest

from pimqc.core import MetaboDataset
from pimqc.dataset import MetaboDatasetBuilder
from pimqc.processing.filtering import (
    FeatureMissingValueFilter,
    FeatureQualityFilter,
    FilteringOrchestrator,
    SampleMissingValueFilter,
)
from pimqc.processing.imputation import MissingValueImputer
from tests.datasets import regression_dataset
from tests.filtering_fixtures import _quality_dataset


@pytest.mark.parametrize(
    "policy, excluded", [("exclude", True), ("flag", False)]
)
def test_batch_absence_tracks_retained_analytical_roles(policy, excluded):
    """Measure batch absence against the analytical roles retained by
    filtering.
    """
    columns = ["s1", "q1", "blank1", "s2", "q2", "s3"]
    metadata = pd.DataFrame(
        {
            "Batch": ["B1", "B1", "B1", "B2", "B2", "B3"],
            "Sample Type": ["Sample", "QC", "Blank", "Sample", "QC", "Sample"],
            "Bio Group": ["A", None, None, "B", None, "A"],
            "Inject Order": list(range(1, 7)),
        },
        index=columns,
    )
    frame = pd.DataFrame(
        [
            [np.nan, np.nan, 1.0, 2.0, 4.0, np.nan],
            [3.0, np.nan, 1.0, 2.0, 4.0, np.nan],
            [np.nan, 3.0, 1.0, 2.0, 4.0, np.nan],
        ],
        index=["absent", "subject_only", "qc_only"],
        columns=columns,
    )
    data = MetaboDataset.from_tables(frame, metadata)
    sample_result = SampleMissingValueFilter(
        data, sample_mv_tol=0.8
    ).filter_samples_by_missingness()
    result = FeatureMissingValueFilter(
        sample_result.data, batch_absence_policy=policy
    ).filter_features_by_missingness(sample_result=sample_result)
    trace = result.audit.feature_tracking
    assert trace.loc["absent", "Zero_Detection_Batches"] == "B1"
    assert result.audit.tables["batch_absence_evidence"].to_dict("records") == [
        {
            "Feature_ID": "absent",
            "Batch": "B1",
            "QC detected / retained": "0/1",
            "Study detected / retained": "0/1",
            "Batch gate decision": "Excluded" if excluded else "Flagged",
        }
    ]
    if excluded:
        assert "B1" in trace.loc["absent", "Reference_Basis"]
    assert bool(trace.loc["absent", "Batch_Absence_Excluded"]) == excluded
    assert set(trace.index[trace["Batch_Absence_Flag"]]) == {"absent"}
    assert ("absent" not in result.data.intensity.index) == excluded
    assert trace.loc["subject_only", "Batch_Subject_Detected[B1]"] == 1
    assert trace.loc["qc_only", "Batch_QC_Detected[B1]"] == 1
    assert (trace[["Batch_Subject_N[B3]", "Batch_QC_N[B3]"]] == 0).all().all()
    assert result.audit.metric_values["feature_wise"]["batch_detection"] == {
        "policy": policy,
        "flagged_features": 1,
        "excluded_features": int(excluded),
        "unevaluable_batches": ["B3"],
    }


def test_quality_filter_without_upstream_result_is_quality_only(
    monkeypatch,
) -> None:
    """Do not infer MAR/MNAR when a quality action runs by itself."""
    dataset = _quality_dataset()

    def fail_if_classified(self):  # pragma: no cover - failure path only
        raise AssertionError("quality-only mode must not classify missingness")

    monkeypatch.setattr(
        "pimqc.processing.filtering.analysis.FeatureFilter.classify_missing_types",
        fail_if_classified,
    )

    result = FeatureQualityFilter(
        dataset,
        qc_rsd_tol=0.3,
        blank_qc_ratio_tol=0.2,
    ).filter_features_by_quality()

    assert result.audit.metrics["filtering_mode"] == "quality_only"
    assert result.audit.metrics["missingness_classified"] is False
    assert result.audit.metrics["feature_retention"]["pre_stage2"] == {
        "total": 3,
        "mar_count": 0,
        "mnar_count": 0,
        "unclassified_count": 3,
    }
    assert result.data.feature_ids.tolist() == ["f_stable", "f_other"]
    assert set(result.audit.feature_tracking["Base_Type"]) == {"UNCLASSIFIED"}
    assert (
        result.audit.feature_tracking.loc["f_unstable", "RSD_Check"] == "Failed"
    )


def test_blank_audit_distinguishes_absent_injections_and_undetected_signal():
    """Keep unevaluated background measurements out of the measured pass
    count.
    """
    source = _quality_dataset()
    for has_blanks in (True, False):
        frame = source.intensity.copy()
        if has_blanks:
            frame.loc["f_stable", ["B1", "B2"]] = np.nan
        else:
            frame = frame.drop(columns=["B1", "B2"])
        dataset = MetaboDataset.from_tables(
            frame,
            source.sample_metadata.loc[frame.columns],
            source.feature_metadata,
        )
        result = FeatureQualityFilter(dataset).filter_features_by_quality()
        feature = result.audit.feature_tracking.loc["f_stable"]
        assert feature["Stage2_Status"] == "Keep"
        assert feature["Ratio_Check"] == (
            "Blank undetected (treated as zero)"
            if has_blanks
            else "Skipped (no Blank samples)"
        )
        assert pd.isna(feature["Ratio_Value"])


def test_imputation_without_missing_values_is_skipped() -> None:
    """Propagate complete target data without selecting an imputer."""
    dataset = _quality_dataset()
    result = MissingValueImputer(dataset).transform_imputation()

    assert result.audit.skipped is True
    assert result.audit.selected_method == "Not required"
    assert result.audit.plot_payload is None
    pd.testing.assert_frame_equal(result.data.intensity, dataset.intensity)


def test_quality_filter_uses_explicit_missingness_labels_when_present() -> None:
    """MNAR labels supplied by the previous action retain RSD exemption."""
    dataset = _quality_dataset()
    dataset = dataset.with_intensity(
        dataset.intensity,
        feature_metadata=pd.DataFrame(
            {
                "missingness_type": ["MAR", "MNAR", "MAR"],
            },
            index=["f_stable", "f_unstable", "f_other"],
        ),
    )

    result = FeatureQualityFilter(
        dataset,
        qc_rsd_tol=0.3,
        blank_qc_ratio_tol=0.2,
    ).filter_features_by_quality()

    assert result.audit.metrics["filtering_mode"] == "missingness_aware"
    assert set(result.data.feature_ids) == {
        "f_stable",
        "f_unstable",
        "f_other",
    }
    assert (
        result.audit.feature_tracking.loc["f_unstable", "RSD_Check"]
        == "Exempted (S-route)"
    )


def test_orchestrator_quality_action_does_not_auto_run_missingness() -> None:
    """Calling only ``run_quality`` produces a quality-only result."""
    result = FilteringOrchestrator(_quality_dataset()).run_quality()

    assert result.sample_result is None
    assert result.feature_result is None
    assert result.quality_result is not None
    assert (
        result.quality_result.audit.metrics["filtering_mode"] == "quality_only"
    )


def test_feature_mv_filter_reports_missing_qc_as_precondition_error() -> None:
    """Do not silently convert a missing-QC input into an empty result."""
    source = _quality_dataset()
    keep_samples = source.sample_metadata["Sample Type"] != "QC"
    metadata = source.sample_metadata.loc[keep_samples].copy()
    intensity = source.intensity.loc[:, metadata.index]
    intensity.iloc[0, 0] = np.nan
    dataset = MetaboDataset.from_tables(
        intensity,
        metadata,
        source.feature_metadata,
    )

    with pytest.raises(ValueError, match="Missing-value classification failed"):
        FeatureMissingValueFilter(dataset).filter_features_by_missingness()


def test_sample_ids_and_threshold_follow_upstream_audit():
    """Track actual identities and the executed sample tolerance."""
    data = regression_dataset(missing=True)
    sample = SampleMissingValueFilter(
        data, sample_mv_tol=0.23
    ).run_filter_samples_by_missingness()
    assert set(sample.audit.sample_tracking.index) == set(
        data.sample_metadata.index
    )
    feature = FeatureMissingValueFilter(
        sample.data, sample_result=sample
    ).run_filter_features_by_missingness()
    assert feature.audit.metrics["sample_wise"]["thresholds"] == {
        "sample_mv_tol": 0.23
    }


@pytest.mark.parametrize(
    "group_a_size", [3, 1, None], ids=["balanced", "skewed", "absent"]
)
def test_group_rescue_requires_observed_group_labels(group_a_size):
    """Use QC filtering when the sample table supplies no biological groups."""
    names = [f"S{i}" for i in range(10)]
    metadata = pd.DataFrame(
        {
            "Sample Name": names,
            "Sample Type": ["QC"] * 4 + ["Sample"] * 6,
            "Batch": ["B1"] * 10,
            "Inject Order": range(1, 11),
        }
    )
    grouped = group_a_size is not None
    if grouped:
        metadata["Bio Group"] = (
            [None] * 4 + ["A"] * group_a_size + ["B"] * (6 - group_a_size)
        )
    frame = pd.DataFrame(
        100.0, columns=names, index=["target", "stable", "extra"]
    )
    # The unlabelled and balanced inputs have exactly the same observations.
    frame.loc["target", names[4 : 4 + (group_a_size or 3)]] = np.nan
    params = {"Dataset": {"bio_group": "Bio Group" if grouped else None}}
    data = MetaboDatasetBuilder(metadata, frame, params).run_build().data
    result = FeatureMissingValueFilter(
        data
    ).run_filter_features_by_missingness()
    audit = result.audit
    metrics = audit.metrics["feature_wise"]
    assert metrics["filtering_level"] == ("Group" if grouped else "QC")
    assert audit.plot_payload.biological_groups_available is grouped
    assert set(audit.valid_biological_groups) == (
        {"A", "B"} if grouped else set()
    )
    key = "mv_group_tol" if grouped else "mv_qc_tol"
    assert (
        audit.plot_payload.active_base_tolerance == metrics["thresholds"][key]
    )
    assert metrics["missing_classification"]["mnar_group"] == int(grouped)
    target = result.data.feature_metadata.loc["target"]
    assert bool(target["mnar_group_rescued"]) == grouped
    assert target["quality_route"] == ("S-route" if grouped else "R-route")
    assert not target["mnar_qc_rescued"]
