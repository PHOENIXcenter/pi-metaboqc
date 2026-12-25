"""Exercise complete pipeline orchestration in memory and with artifacts.

The synthetic and bundled-data scenarios traverse all processing stages while
patching expensive file writers. These are deliberately slow integration tests
because their purpose is to validate stage composition, result contracts, and
artifact dispatch rather than individual numerical kernels.
"""

from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest

from pimqc.core import MetaboDataset
from pimqc.pipeline import PipelineResult, run_pipeline
from pimqc.plotting.payloads import (
    AssessmentPlotPayload,
    CorrectionPlotPayload,
    DatasetPlotPayload,
    FilteringPlotPayload,
    ImputationPlotPayload,
    NormalizationPlotPayload,
)
from pimqc.processing.audit import (
    AssessQualityAuditPayload,
    CorrectionAuditPayload,
    DatasetAuditPayload,
    ImputationAuditPayload,
    MissingValueFilterAuditPayload,
    NormalizationAuditPayload,
    QualityFilterAuditPayload,
)
from pimqc.serialization import read_audit_payload, write_audit_payload

PipelineData = tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]


@pytest.mark.slow
def test_complete_pipeline_without_missing_values(synthetic_pipeline_data):
    """Preserve the no-MV route through correction, imputation, and reports."""
    metadata, intensity, parameters = synthetic_pipeline_data
    filled = intensity.T.fillna(intensity.median(axis=1)).T.astype(float)
    result = run_pipeline(metadata, filled, parameters)
    assert (
        result.stage_results["high_mv_feature_filtering"].audit.execution_status
        == "skipped"
    )
    assert result.stage_results["missing_value_imputation"].audit.skipped
    assert (
        result.stage_tables["high_mv_filtered"]
        .feature_metadata["quality_route"]
        .eq("R-route")
        .all()
    )
    assert result.data is result.stage_tables["normalized"]
    assert np.isfinite(result.data.intensity.to_numpy()).all()
    assert all(
        pd.api.types.is_numeric_dtype(dtype)
        for dtype in result.data.intensity.dtypes
    )


@pytest.mark.slow
def test_unsupported_subject_group_reaches_report_with_na(
    synthetic_pipeline_data, tmp_path
):
    """Keep an undetected group visible in the actual final matrix and
    reports.
    """
    from pimqc.reporting import NarrativeStatsReporter

    metadata, intensity, parameters = synthetic_pipeline_data
    target = metadata.loc[metadata["Bio Group"].eq("GroupA"), "Sample Name"]
    intensity.loc["Feature_001", target] = float("nan")
    parameters["MissingValueImputer"]["completion_policy"] = "retain"
    with patch("pimqc.pipeline.DataNormalizer") as normalizer:
        result = run_pipeline(metadata, intensity, parameters)
        normalizer.assert_not_called()
    assert result.data is result.stage_tables["imputed"]
    assert result.data.intensity.loc["Feature_001", target].isna().all()
    assert "normalization" not in result.stage_results
    assert "normalization" not in result.assessments
    assert "normalized" not in result.stage_tables
    metrics = result.pipeline_metrics
    assert metrics["missing_value_imputation"]["imputation_status"] == "Partial"
    assert metrics["normalization"]["execution_status"] == "not_run"
    assert "missing_value_imputation" in result.assessments
    NarrativeStatsReporter(base_dir=str(tmp_path)).generate_markdown(
        result.report_input
    )
    for name in ("Report_Comprehensive.md", "Report_Brief.md"):
        report = next(tmp_path.rglob(name)).read_text(encoding="utf-8")
        assert metrics["normalization"]["reason"] in report
        assert "06_Normalized_Data/" not in report
        remaining = int(
            result.data.intensity.loc["Feature_001", target].isna().sum()
        )
        if name == "Report_Comprehensive.md":
            assert "Retained NA" in report
            actual = next(
                line
                for line in report.splitlines()
                if line.startswith("| Actual sample |")
            )
            assert int(actual.strip("|").split("|")[-1]) == remaining
        else:
            assert f"{remaining} gaps remain in the final matrix." in report
        assert "Original missing cells on S-route features" not in report


@pytest.mark.slow
def test_complete_delivery_excludes_unsupported_feature_and_normalizes(
    synthetic_pipeline_data,
):
    """Exclude the unsupported feature before normalizing a complete matrix."""
    metadata, intensity, parameters = synthetic_pipeline_data
    target = metadata.loc[metadata["Bio Group"].eq("GroupA"), "Sample Name"]
    intensity.loc["Feature_001", target] = float("nan")
    parameters["MissingValueImputer"]["completion_policy"] = "complete"
    result = run_pipeline(metadata, intensity, parameters)
    imputed = result.stage_tables["imputed"]
    targets = imputed.role_sample_ids("actual").union(
        imputed.role_sample_ids("qc")
    )
    assert not imputed.intensity.loc[:, targets].isna().any().any()
    assert "Feature_001" not in imputed.feature_ids
    assert "normalized" in result.stage_tables
    audit = result.stage_results["missing_value_imputation"].audit
    entries = audit.route_entries
    excluded = entries.loc[entries["feature"].eq("Feature_001")]
    assert (
        not excluded.empty
        and excluded["delivery_action"].eq("excluded_feature").all()
    )
    assert excluded["reason"].eq("no_subject_group_observations").all()
    assert (
        excluded["delivery_reason"].eq("feature_has_unsupported_target").all()
    )


@patch("pimqc.pipeline.ensure_directory")
@patch("pandas.DataFrame.to_csv")
@patch("pimqc.plotting.base.BasePlotter.save_and_close_fig")
@patch("pimqc.plotting.base.BasePlotter.save_and_show_pw")
@patch("pimqc.pipeline.ru.NarrativeStatsReporter")
@patch("pimqc.pipeline.ru.VisualAssetReporter")
@pytest.mark.slow
def test_run_pipeline_with_artifact_dispatch(
    mock_visual_reporter: Mock,
    mock_narrative_reporter: Mock,
    mock_save_dashboard: Mock,
    mock_save_figure: Mock,
    mock_to_csv: Mock,
    mock_ensure_directory: Mock,
    synthetic_pipeline_data: PipelineData,
    tmp_path: Path,
) -> None:
    """Return structured results and dispatch every artifact category."""
    metadata, intensity, parameters = synthetic_pipeline_data
    mock_ensure_directory.side_effect = lambda path: Path(path)

    # The layout suite covers the QA panels. Here each stage must still
    # supply real diagnostic inputs and send its dashboard to the writer.
    with patch(
        "pimqc.plotting.assessment.AssessmentPlotter.plot_assessment_dashboard",
        autospec=True,
    ) as build_dashboard:
        result = run_pipeline(
            meta_df=metadata,
            int_df=intensity,
            params=parameters,
            output_dir=str(tmp_path / "synthetic_pipeline"),
        )

    active = [
        v.audit for v in result.assessments.values() if not v.audit.skipped
    ]
    assert build_dashboard.call_count == len(active) > 0
    assert all(
        call.kwargs["corr_mat"] is audit.qc_correlation
        for call, audit in zip(build_dashboard.call_args_list, active)
    )
    assert isinstance(result, PipelineResult)
    assert result.data is result.stage_tables["normalized"]
    assert result.stage_results["normalization"].data is result.data
    assert result.assessments["normalization"].audit.metrics
    assert (
        result.pipeline_metrics["normalization"]
        is result.stage_results["normalization"].audit.metrics
    )
    assert result.report_input.pipeline_metrics is result.pipeline_metrics
    assert mock_to_csv.call_count > 0
    assert not any(
        Path(call.kwargs["file_path"]).name.endswith("_Legend")
        for call in mock_save_figure.call_args_list
    )
    assert mock_narrative_reporter.called
    assert mock_visual_reporter.called
    compile_report = mock_visual_reporter.return_value.compile_assessor_report
    report_audits = compile_report.call_args.kwargs["audits"]
    assert len(report_audits) == sum(
        not item.audit.skipped for item in result.assessments.values()
    )
    assert list(report_audits.values()) == [
        item.audit
        for item in result.assessments.values()
        if not item.audit.skipped
    ]
    assert any(
        Path(call.kwargs["file_path"]).name == "QA_Summary_Dashboard.svg"
        for call in mock_save_dashboard.call_args_list
    )


@patch("pimqc.pipeline.ensure_directory")
@patch("pandas.DataFrame.to_csv")
@patch("pimqc.plotting.base.BasePlotter.save_and_close_fig")
@patch("pimqc.plotting.base.BasePlotter.save_and_show_pw")
@patch("pimqc.pipeline.ru.NarrativeStatsReporter")
@patch("pimqc.pipeline.ru.VisualAssetReporter")
@pytest.mark.slow
def test_run_pipeline_in_memory_has_no_artifact_side_effects(
    mock_visual_reporter: Mock,
    mock_narrative_reporter: Mock,
    mock_save_dashboard: Mock,
    mock_save_figure: Mock,
    mock_to_csv: Mock,
    mock_ensure_directory: Mock,
    synthetic_pipeline_data: PipelineData,
    tmp_path: Path,
) -> None:
    """Return all pipeline products without creating filesystem artifacts."""
    metadata, intensity, parameters = synthetic_pipeline_data

    result = run_pipeline(
        meta_df=metadata,
        int_df=intensity,
        params=parameters,
        output_dir=None,
    )

    screened = result.stage_tables["high_mv_filtered"]
    assert "Feature_024" not in screened.feature_ids
    routes = screened.feature_metadata["quality_route"]
    assert routes.at["Feature_022"] == "R-route"
    assert routes.at["Feature_023"] == "S-route"
    quality = result.stage_results["low_quality_feature_filtering"].audit
    tracking = quality.feature_tracking
    assert tracking.at["Feature_020", "Ratio_Check"] == "Failed"
    assert tracking.at["Feature_021", "RSD_Check"] == "Failed"
    assert {"Feature_020", "Feature_021"}.isdisjoint(result.data.feature_ids)
    for feature in ("Feature_022", "Feature_023"):
        assert screened.intensity.loc[feature].isna().any()
        assert np.isfinite(result.data.intensity.loc[feature]).all()

    assert isinstance(result, PipelineResult)
    assert set(result.stage_results) == {
        "raw_dataset",
        "sample_missing_value_filtering",
        "high_mv_feature_filtering",
        "signal_correction",
        "low_quality_feature_filtering",
        "missing_value_imputation",
        "normalization",
    }
    assert {
        "raw_dataset",
        "high_mv_feature_filtering",
        "low_quality_feature_filtering",
        "missing_value_imputation",
        "normalization",
    }.issubset(result.assessments)
    assert any(
        key.startswith("signal_correction/") for key in result.assessments
    )
    assert {
        "raw",
        "high_mv_filtered",
        "quality_filtered",
        "imputed",
        "normalized",
    }.issubset(result.stage_tables)
    assert any(key.startswith("corrected/") for key in result.stage_tables)
    assert result.output_dir is None
    assert result.report_generated is False
    assert result.data is result.stage_tables["normalized"]
    assert result.assessments["raw_dataset"].data.qc_correlation.size > 0
    expected_audits = {
        "raw_dataset": DatasetAuditPayload,
        "high_mv_feature_filtering": MissingValueFilterAuditPayload,
        "signal_correction": CorrectionAuditPayload,
        "low_quality_feature_filtering": QualityFilterAuditPayload,
        "missing_value_imputation": ImputationAuditPayload,
        "normalization": NormalizationAuditPayload,
    }
    for stage_name, audit_type in expected_audits.items():
        assert isinstance(result.stage_results[stage_name].audit, audit_type)
    assert all(
        isinstance(assessment.audit, AssessQualityAuditPayload)
        for assessment in result.assessments.values()
    )
    expected_plot_payloads = {
        "raw_dataset": DatasetPlotPayload,
        "high_mv_feature_filtering": FilteringPlotPayload,
        "signal_correction": CorrectionPlotPayload,
        "low_quality_feature_filtering": FilteringPlotPayload,
        "missing_value_imputation": ImputationPlotPayload,
        "normalization": NormalizationPlotPayload,
    }
    for stage_name, payload_type in expected_plot_payloads.items():
        audit = result.stage_results[stage_name].audit
        if isinstance(audit, ImputationAuditPayload) and audit.skipped:
            assert audit.plot_payload is None
            continue
        assert isinstance(audit.plot_payload, payload_type)
        assert type(audit.plot_payload.primary_dataset) is MetaboDataset
        assert type(audit.plot_payload.primary_data) is pd.DataFrame
    for assessment in result.assessments.values():
        assert isinstance(assessment.audit.plot_payload, AssessmentPlotPayload)
        assert (
            type(assessment.audit.plot_payload.primary_dataset) is MetaboDataset
        )
        assert type(assessment.audit.plot_payload.primary_data) is pd.DataFrame
    assert all(
        type(dataset) is MetaboDataset
        for dataset in result.stage_tables.values()
    )
    all_audits = {
        **{
            f"stage-{name}": stage_result.audit
            for name, stage_result in result.stage_results.items()
        },
        **{
            f"assessment-{name}": assessment.audit
            for name, assessment in result.assessments.items()
        },
    }
    for audit_name, audit in all_audits.items():
        artifact = tmp_path / f"{audit_name.replace('/', '__')}.pimqc"
        write_audit_payload(audit, artifact)
        restored = read_audit_payload(artifact)
        assert type(restored) is type(audit)
        assert restored.contract_identity() == audit.contract_identity()
    assert result.report_input.asset_manifest == {}
    mock_ensure_directory.assert_not_called()
    mock_to_csv.assert_not_called()
    mock_save_figure.assert_not_called()
    mock_save_dashboard.assert_not_called()
    mock_visual_reporter.assert_not_called()
    mock_narrative_reporter.assert_not_called()


@patch("pimqc.pipeline.ensure_directory")
@patch("pandas.DataFrame.to_csv")
@patch("pimqc.plotting.base.BasePlotter.save_and_close_fig")
@patch("pimqc.plotting.base.BasePlotter.save_and_show_pw")
@patch("pimqc.pipeline.ru.NarrativeStatsReporter")
@patch("pimqc.pipeline.ru.VisualAssetReporter")
@pytest.mark.slow
@pytest.mark.packaged_data
def test_run_pipeline_with_bundled_project_data(
    mock_visual_reporter: Mock,
    mock_narrative_reporter: Mock,
    mock_save_dashboard: Mock,
    mock_save_figure: Mock,
    mock_to_csv: Mock,
    mock_ensure_directory: Mock,
    real_project_data: PipelineData,
    tmp_path: Path,
) -> None:
    """Confirm the complete pipeline accepts the distributed demo dataset."""
    metadata, intensity, parameters = real_project_data
    mock_ensure_directory.side_effect = lambda path: Path(path)

    result = run_pipeline(
        meta_df=metadata,
        int_df=intensity,
        params=parameters,
        output_dir=str(tmp_path / "real_pipeline"),
    )

    assert isinstance(result, PipelineResult)
    routing = result.pipeline_metrics["missing_value_imputation"][
        "missingness_routing"
    ]
    assert routing["policy"] == "role_aware"
    assert routing["retained_target_na_count"] == 0
    assert routing["completion"]["policy"] == "complete"
    # AUTO candidates and their fit settings determine quality-stage attrition.
    quality_data = result.stage_tables["quality_filtered"]
    quality_tracking = result.stage_results[
        "low_quality_feature_filtering"
    ].audit.feature_tracking
    retained_ids = quality_tracking.index[
        quality_tracking["Stage2_Status"].eq("Keep")
    ]
    assert len(retained_ids) > 0
    pd.testing.assert_index_equal(
        quality_data.feature_ids.sort_values(),
        retained_ids.sort_values(),
        check_names=False,
    )
    assert (
        result.pipeline_metrics["low_quality_feature_filtering"][
            "rescued_qc_rsd_policy"
        ]
        == "evaluate"
    )
    assert result.data is result.stage_tables["normalized"]
    assert mock_to_csv.call_count > 0
    assert mock_narrative_reporter.called
    assert mock_visual_reporter.called
    assert not any(
        Path(call.kwargs["file_path"]).name.endswith("_Legend")
        for call in mock_save_figure.call_args_list
    )
    assert mock_save_dashboard.call_count > 0
    assert (
        result.pipeline_metrics["missing_value_imputation"]["selection"][
            "requested_method"
        ]
        == "Auto"
    )
    selected_method = result.pipeline_metrics["missing_value_imputation"][
        "selection"
    ]["selected_method"]
    candidate_results = result.pipeline_metrics["missing_value_imputation"][
        "selection"
    ]["candidate_results"]
    selected_result = next(
        candidate
        for candidate in candidate_results
        if candidate["method"] == selected_method
    )
    assert "jsd_total" in selected_result
    assert "wasserstein_normalized" in selected_result
