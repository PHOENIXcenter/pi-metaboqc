"""Optional evidence never changes feature retention or operational routes."""

import sys

import numpy as np
import pandas as pd
import pytest

from pimqc.config.schema import FeatureFilterConfig, PipelineConfig
from pimqc.dataset import build_dataset
from pimqc.processing.filtering import FeatureMissingValueFilter


def make_dataset():
    """Build a two-feature dataset with separate missing QC and Subject
    cells.
    """
    ids = [f"S{i}" for i in range(18)]
    metadata = pd.DataFrame(
        {
            "Sample Name": ids,
            "Sample Type": ["QC"] * 6 + ["Sample"] * 10 + ["Blank"] * 2,
            "Batch": "B1",
            "Inject Order": np.arange(18),
            "Bio Group": ["QC"] * 6 + ["A"] * 10 + ["Blank"] * 2,
        }
    )
    values = np.exp2(np.linspace(1, 3, 18))[None, :] * np.array([[1], [2]])
    values[0, 2] = np.nan
    values[1, 8] = np.nan
    params = PipelineConfig().model_dump()
    return build_dataset(
        metadata, pd.DataFrame(values, index=["f1", "f2"], columns=ids), params
    )


def test_enabled_diagnostics_keep_routes_and_intensities_and_need_no_r():
    """Check that optional Python diagnostics preserve the filtering results."""
    dataset = make_dataset()
    before = set(sys.modules)
    plain = FeatureMissingValueFilter(dataset).filter_features_by_missingness()
    diagnostic = FeatureMissingValueFilter(
        dataset,
        missingness_diagnostics=True,
        missingness_diagnostic_min_observed=3,
    ).filter_features_by_missingness()
    pd.testing.assert_frame_equal(
        plain.data.intensity, diagnostic.data.intensity
    )
    pd.testing.assert_frame_equal(
        plain.data.feature_metadata, diagnostic.data.feature_metadata
    )
    table = diagnostic.audit.tables["missingness_distribution_diagnostics"]
    assert set(table.sample_type) == {"QC", "Sample"}
    assert set(table.status) == {"reference_required"}
    assert not table.route_changed.any()
    assert not any(
        name.startswith("rpy2") for name in set(sys.modules) - before
    )


def test_explicit_independent_references_run_and_match_feature_order():
    """Align calibrated distribution tests with feature IDs under input
    reordering.
    """
    reference = {
        "feature": "f1",
        "batch": "B1",
        "sample_type": "Sample",
        "group": "A",
        "scale": "log2",
        "mean": 2.0,
        "sd": 1.0,
        "values": [1.0, 1.4, 1.8, 2.0, 2.1, 2.5, 3.0],
        "source": "independent reference fixture",
    }
    kwargs = dict(
        missingness_diagnostics=True,
        missingness_diagnostic_references=[reference],
        missingness_diagnostic_min_observed=3,
        missingness_diagnostic_ks_sim=13,
        missingness_diagnostic_permutations=23,
    )
    engine = FeatureMissingValueFilter(make_dataset(), **kwargs)
    result = engine.filter_features_by_missingness()
    table = result.audit.tables["missingness_distribution_diagnostics"]
    actual = table.loc[table.status.eq("ok")]
    assert set(actual.test) == {"truncated_KS", "Cucconi"}
    assert actual.p_value.notna().all() and actual.q_bh.notna().all()
    assert set(actual.interpretation) <= {
        "deviation_detected",
        "deviation_not_detected",
    }
    engine._engine._replace_frame(engine.frame.iloc[::-1])
    from pimqc.processing.filtering.missingness_diagnostics import (
        missingness_distribution_diagnostics,
    )

    reversed_table = missingness_distribution_diagnostics(
        engine.frame,
        engine.config,
        pd.Series("R-route", index=engine.frame.index),
    )
    cols = ["feature", "batch", "sample_type", "test"]
    a = table.set_index(cols).sort_index()
    b = reversed_table.set_index(cols).sort_index()
    pd.testing.assert_series_equal(a.p_value, b.p_value)
    pd.testing.assert_series_equal(a.seed, b.seed)


def test_same_data_reference_is_not_misreported_as_calibrated_p():
    """Require calibration before reporting p-values from same-data
    references.
    """
    result = FeatureMissingValueFilter(
        make_dataset(),
        missingness_diagnostics=True,
        missingness_diagnostic_min_observed=3,
        missingness_diagnostic_references=[
            {
                "feature": "f1",
                "batch": "B1",
                "sample_type": "QC",
                "mean": 3.0,
                "sd": 1.0,
                "estimated_from_input": True,
            }
        ],
    ).filter_features_by_missingness()
    table = result.audit.tables["missingness_distribution_diagnostics"]
    subset = table.loc[table.feature.eq("f1") & table.sample_type.eq("QC")]
    assert set(subset.status) == {"calibration_required"}
    assert subset.p_value.isna().all()


def test_metabimpute_legacy_profile_is_subject_only_and_keeps_routes():
    """Compute the legacy profile on Subjects while retaining the filtering
    routes.
    """
    baseline = FeatureMissingValueFilter(
        make_dataset()
    ).filter_features_by_missingness()
    result = FeatureMissingValueFilter(
        make_dataset(),
        missingness_diagnostics=True,
        missingness_diagnostic_profile="metabimpute_legacy",
        missingness_diagnostic_min_observed=3,
        missingness_diagnostic_ks_sim=11,
        missingness_diagnostic_permutations=17,
    ).filter_features_by_missingness()
    table = result.audit.tables["missingness_distribution_diagnostics"]
    assert set(table.profile) == {"metabimpute_legacy"}
    assert set(table.sample_type) == {"Sample"}
    assert set(table.batch) == {"all_subjects"}
    assert table.legacy_scope.str.contains("QC and Blank excluded").all()
    assert not table.route_changed.any()
    pd.testing.assert_frame_equal(
        baseline.data.intensity, result.data.intensity
    )
    pd.testing.assert_series_equal(
        baseline.audit.feature_tracking.quality_route,
        result.audit.feature_tracking.quality_route,
    )
    assert table.loc[table.feature.eq("f1"), "package_label"].eq("NONE").all()
    assert table.loc[table.feature.eq("f2"), "package_label"].eq("MCAR").all()
    metrics = result.audit.metrics["feature_wise"]
    assert metrics["subject_evidence_profile"] == "metabimpute_legacy"
    assert metrics["subject_evidence_counts"] == (
        result.audit.feature_tracking.Subject_Missingness_Evidence.value_counts().to_dict()
    )


def test_subject_complete_correlate_is_not_a_candidate():
    """Exclude complete and poorly observed Subject features from mechanism
    assignment.
    """
    from pimqc.processing.filtering.missingness_diagnostics import (
        missingness_distribution_diagnostics,
        subject_evidence_summary,
    )

    columns = pd.MultiIndex.from_arrays(
        [["Sample"] * 24], names=["Sample Type"]
    )
    values = np.tile(np.arange(1.0, 25.0), (3, 1))
    values[0, 12:] += 100
    values[1, 12:] = np.nan
    values[2, 4:] = np.nan
    frame = pd.DataFrame(
        values, columns=columns, index=["complete", "candidate", "too_sparse"]
    )
    detail = missingness_distribution_diagnostics(
        frame,
        {
            "missingness_diagnostic_profile": "metabimpute_legacy",
            "missingness_diagnostic_ks_sim": 5,
            "missingness_diagnostic_permutations": 7,
        },
        {},
    )
    expected = detail.groupby("feature").legacy_candidate.first().to_dict()
    assert expected == {
        "complete": False,
        "candidate": True,
        "too_sparse": False,
    }
    summary = subject_evidence_summary(detail)
    assert (
        summary.at["complete", "Subject_Missingness_Evidence"]
        == "no_missing_subject"
    )
    assert (
        summary.at["too_sparse", "Subject_Mechanism_Hypothesis"]
        == "undetermined"
    )


def test_metabimpute_labels_apply_rounded_thresholds_before_decision():
    """Reproduce package label precedence independently of paired test
    evidence.
    """
    from pimqc.processing.filtering.missingness_diagnostics import (
        missingness_distribution_diagnostics,
        subject_evidence_summary,
    )

    n = 400
    columns = pd.MultiIndex.from_arrays([["Sample"] * n], names=["Sample Type"])
    values = np.tile(np.linspace(1.0, 100.0, n), (5, 1))
    values[1, -1] = np.nan  # Candidate whose label is overwritten by NONE.
    values[2, 162:] = np.nan  # .595 rounds to the .60 high missingness rule.
    values[3, 82:] = np.nan  # .795 rounds to the .80 exclusion rule.
    values[4, 299:] = np.nan
    # Deliberate correlation with an otherwise rare missingness indicator.
    values[0, -1] += 100_000
    frame = pd.DataFrame(
        values,
        columns=columns,
        index=["complete", "rounded_complete", "high", "excluded", "tested"],
    )
    details = missingness_distribution_diagnostics(
        frame,
        {
            "missingness_diagnostic_profile": "metabimpute_legacy",
            "missingness_diagnostic_ks_sim": 6,
            "missingness_diagnostic_permutations": 15,
        },
        {},
    )
    labels = details.pivot(
        index="feature", columns="test", values="package_label"
    )
    sources = details.pivot(
        index="feature", columns="test", values="package_label_source"
    )
    assert labels.loc["complete"].eq("NONE").all()
    assert labels.loc["rounded_complete"].eq("NONE").all()
    assert labels.loc["high"].eq("MNAR").all()
    assert sources.loc["high"].eq("high_missing_rule").all()
    assert labels.loc["excluded"].eq("EX").all()
    assert sources.loc["tested"].eq("goodness_of_fit").all()
    assert (
        details.loc[details.feature.eq("rounded_complete"), "q_bh"]
        .notna()
        .all()
    )
    assert subject_evidence_summary(details).at[
        "rounded_complete", "subject_test_group"
    ] == ("undetermined")


def test_subject_consensus_requires_both_valid_tests():
    """Require both valid distribution tests to support a consensus label."""
    from pimqc.processing.filtering.missingness_diagnostics import (
        subject_evidence_summary,
    )

    rows = []
    for feature, q_pair in {
        "both": (0.05, 0.01),
        "one": (0.01, 0.8),
        "neither": (0.8, 0.2),
        "failed": (np.nan, 0.07),
    }.items():
        for test, q in zip(("truncated_KS", "Cucconi"), q_pair):
            rows.append(
                {
                    "feature": feature,
                    "test": test,
                    "status": "ok" if np.isfinite(q) else "failed",
                    "q_bh": q,
                    "statistic": 1.0,
                    "p_value": q,
                    "legacy_pretest": "MAR_MNAR_candidate",
                }
            )
    summary = subject_evidence_summary(pd.DataFrame(rows))
    assert summary.Subject_Missingness_Evidence.to_dict() == {
        "both": "dual_reference_rejection",
        "one": "discordant",
        "neither": "dual_reference_not_rejected",
        "failed": "insufficient_evidence",
    }
    assert summary.at["one", "Subject_Mechanism_Hypothesis"] == "undetermined"


def test_feature_audit_keeps_independent_overlapping_rescue_flags():
    """QC and group rescue annotations retain their overlap explicitly."""
    ids = [f"S{i}" for i in range(14)]
    metadata = pd.DataFrame(
        {
            "Sample Name": ids,
            "Sample Type": ["QC"] * 6 + ["Sample"] * 8,
            "Batch": ["B1"] * 14,
            "Inject Order": np.arange(14),
            "Bio Group": ["A"] * 6 + ["A"] * 4 + ["B"] * 4,
        }
    )
    intensity = pd.DataFrame(
        [
            [
                np.nan,
                np.nan,
                1,
                1,
                1,
                1,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                5,
                5,
                5,
                5,
            ],
            [1000] * 14,
        ],
        index=["dual", "healthy"],
        columns=ids,
    )
    dataset = build_dataset(metadata, intensity, PipelineConfig().model_dump())

    result = FeatureMissingValueFilter(dataset).filter_features_by_missingness()
    tracking = result.audit.feature_tracking

    assert tracking.at["dual", "Stage1_Status"] == "S-route (Group & QC)"
    assert tracking.at["dual", "Subject_Group_MV_Pct[A]"] == 100.0
    assert tracking.at["dual", "Subject_Group_N[A]"] == 4
    assert tracking.at["dual", "Group_Rescue_Flag"]
    assert tracking.at["dual", "QC_Rescue_Flag"]
    assert tracking.at["healthy", "Stage1_Status"] == "R-route"
    assert not tracking.at["healthy", "Group_Rescue_Flag"]
    assert not tracking.at["healthy", "QC_Rescue_Flag"]


def test_switching_subject_diagnostics_off_drops_prior_run_evidence():
    """A reused processor must export only the evidence for this execution."""
    stage = FeatureMissingValueFilter(
        make_dataset(),
        missingness_diagnostics=True,
        missingness_diagnostic_profile="metabimpute_legacy",
    )
    first = stage.run_filter_features_by_missingness()
    second = stage.run_filter_features_by_missingness(
        missingness_diagnostics=False
    )
    assert "subject_evidence_counts" in first.audit.metrics["feature_wise"]
    pd.testing.assert_series_equal(
        first.data.feature_metadata["Subject_Missingness_Evidence"],
        first.audit.feature_tracking["Subject_Missingness_Evidence"].reindex(
            first.data.feature_ids
        ),
        check_names=False,
    )
    assert (
        second.data.feature_metadata["Subject_Missingness_Evidence"]
        .eq("not_evaluated")
        .all()
    )
    assert "subject_evidence_counts" not in second.audit.metrics["feature_wise"]
    assert "missingness_distribution_diagnostics" not in second.audit.tables


def test_reference_configuration_rejects_missing_sd_and_nonfinite_values():
    """Reject incomplete normal parameters and nonfinite reference values."""
    ref = {"feature": "a", "batch": "b", "sample_type": "QC", "mean": 1}
    with pytest.raises(ValueError, match="together"):
        FeatureFilterConfig(missingness_diagnostic_references=[ref])
    ref.update(sd=1, values=[np.nan])
    with pytest.raises(ValueError, match="finite"):
        FeatureFilterConfig(missingness_diagnostic_references=[ref])
