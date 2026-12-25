"""Regression tests for independently runnable filtering actions."""

from pimqc.plotting.filtering import FilteringPlotter
from pimqc.processing.filtering import (
    FeatureMissingValueFilter,
    FilteringOrchestrator,
    SampleMissingValueFilter,
)


from tests.filtering_fixtures import _missingness_layout_dataset


def test_sample_mv_action_exports_audit_without_a_standalone_dashboard(
    tmp_path,
) -> None:
    """Sample MV output is tabular; its panel is composed by Feature MV."""
    result = SampleMissingValueFilter(
        _missingness_layout_dataset(
            has_missing_values=True,
            has_biological_groups=True,
        ),
        sample_mv_tol=0.4,
    ).run_filter_samples_by_missingness(output_dir=tmp_path)

    assert result.audit.execution_status == "completed"
    assert (tmp_path / "Filtered_Data_High-MV_Samples.csv").is_file()
    assert (tmp_path / "Filtering_Tracking_High-MV_Samples.csv").is_file()
    assert not (tmp_path / "Sample_MV_Filtering_Dashboard.svg").exists()


def test_orchestrator_groups_missingness_artifacts_in_one_directory(
    tmp_path,
    monkeypatch,
) -> None:
    """Share one Step 02 directory without merging the two stage results."""
    output_dir = tmp_path / "02_MV_Filtered"
    monkeypatch.setattr(
        "pimqc.processing.filtering.runner."
        "FeatureMissingValueFilteringStageRunner.render",
        lambda self, result: None,
    )

    result = FilteringOrchestrator(
        _missingness_layout_dataset(
            has_missing_values=True,
            has_biological_groups=True,
        )
    ).run_missingness(
        output_dir=output_dir,
        sample_overrides={"sample_mv_tol": 0.9},
    )

    assert result.sample_result is not None
    assert result.feature_result is not None
    assert result.sample_result is not result.feature_result
    assert (output_dir / "Filtered_Data_High-MV_Samples.csv").is_file()
    assert (output_dir / "Filtering_Tracking_High-MV_Samples.csv").is_file()
    assert (output_dir / "Filtered_Data_MV_Features.csv").is_file()
    assert (output_dir / "Filtering_Tracking_MV_Features.csv").is_file()
    assert {path.name for path in tmp_path.iterdir()} == {"02_MV_Filtered"}

    sample_csv = output_dir / "Filtered_Data_High-MV_Samples.csv"
    raw_csv = tmp_path / "01_Raw_Data" / "Raw_Data_Intensity.csv"
    raw_csv.parent.mkdir()
    raw_csv.write_bytes(sample_csv.read_bytes())
    FilteringOrchestrator(
        _missingness_layout_dataset(
            has_missing_values=True, has_biological_groups=True
        )
    ).run_missingness(
        output_dir=output_dir, sample_overrides={"sample_mv_tol": 0.9}
    )
    assert not sample_csv.exists()
    assert (output_dir / "Filtering_Tracking_High-MV_Samples.csv").is_file()


def test_feature_mv_action_uses_shared_dashboard_name(
    tmp_path,
    monkeypatch,
) -> None:
    """Use the report-facing filename for the combined MV dashboard."""
    saved_paths = []
    monkeypatch.setattr(
        FilteringPlotter,
        "plot_mv_filtering_dashboard",
        lambda self, **kwargs: object(),
    )
    monkeypatch.setattr(
        FilteringPlotter,
        "save_and_show_pw",
        lambda self, pw_obj, file_path: saved_paths.append(file_path),
    )

    FeatureMissingValueFilter(
        _missingness_layout_dataset(
            has_missing_values=True,
            has_biological_groups=True,
        )
    ).run_filter_features_by_missingness(output_dir=tmp_path)

    assert len(saved_paths) == 1
    assert saved_paths[0].endswith("MV_Classification_Dashboard.svg")
