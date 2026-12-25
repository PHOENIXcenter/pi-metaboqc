"""Regression tests for independently runnable filtering actions."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from pimqc.core import MetaboDataset
from pimqc.plotting.filtering import FilteringPlotter
from pimqc.processing.filtering import (
    FeatureMissingValueFilter,
    FeatureQualityFilter,
    SampleMissingValueFilter,
)


from tests.filtering_fixtures import (
    _missingness_layout_dataset,
    _quality_dataset,
)


def test_sample_filter_exposes_standalone_plot_payload() -> None:
    """Keep sample attrition data and its resolved threshold renderable."""
    result = SampleMissingValueFilter(
        _quality_dataset(),
        sample_mv_tol=0.4,
    ).filter_samples_by_missingness()

    payload = result.audit.plot_payload
    assert payload is not None
    assert payload.sample_mv_tolerance == 0.4
    pd.testing.assert_frame_equal(
        payload.audit_tables["sample_tracking"],
        result.audit.sample_tracking,
    )


def test_quality_dashboard_uses_explicit_feature_mv_history() -> None:
    """Render Raw and High-MV counts when the upstream audit is supplied."""
    tracking = pd.DataFrame(
        {
            "Stage1_Status": ["MAR", "MNAR (QC)", "MAR", "INVALID"],
        },
        index=["f_stable", "f_unstable", "f_other", "f_invalid"],
    )
    result = FeatureQualityFilter(
        _quality_dataset(),
        missingness_metadata=tracking,
        qc_rsd_tol=0.3,
        blank_qc_ratio_tol=0.2,
    ).filter_features_by_quality()

    counts = result.audit.plot_payload.audit_tables["feature_counts"]
    assert counts["raw"] == 4
    assert counts["post_stage1"] == 3

    figure = FilteringPlotter(
        result.audit.plot_payload
    )._plot_retained_count_steps()
    axis = figure.axes[0]
    assert [label.get_text() for label in axis.get_xticklabels()] == [
        "Raw\nData",
        "High-MV\nCheck",
        "QC/Blank\nCheck",
        "QC RSD\nCheck",
    ]


def test_quality_dashboard_marks_audited_feature_mv_noop() -> None:
    """Distinguish a skipped Feature MV action from an unexecuted action."""
    source = _missingness_layout_dataset(
        has_missing_values=False,
        has_biological_groups=True,
    )
    feature_result = FeatureMissingValueFilter(
        source
    ).filter_features_by_missingness()
    quality_result = FeatureQualityFilter(
        feature_result.data,
        missingness_metadata=feature_result.audit.feature_tracking,
    ).filter_features_by_quality()

    payload = quality_result.audit.plot_payload
    assert (
        feature_result.data.feature_metadata["quality_route"]
        .eq("R-route")
        .all()
    )
    assert (
        feature_result.audit.feature_tracking["quality_route"]
        .eq("R-route")
        .all()
    )
    assert (
        quality_result.audit.feature_tracking["Base_Type"].eq("R-route").all()
    )
    assert (
        quality_result.audit.feature_tracking.at["f_unstable", "RSD_Check"]
        == "Failed"
    )
    from_metadata = FeatureQualityFilter(
        feature_result.data
    ).filter_features_by_quality()
    pd.testing.assert_frame_equal(
        from_metadata.audit.feature_tracking,
        quality_result.audit.feature_tracking,
    )
    assert payload.audit_tables["feature_mv_status"] == "skipped"
    counts = payload.audit_tables["feature_counts"]
    assert counts["raw"] == counts["post_stage1"] == 3

    figure = FilteringPlotter(payload)._plot_retained_count_steps()
    labels = [label.get_text() for label in figure.axes[0].get_xticklabels()]
    assert labels[:2] == ["Raw\nData", "High-MV\nSkipped"]


def test_blank_qc_plot_resolves_x_and_y_limits_independently() -> None:
    """A large Blank value must not expand the QC x-axis range."""
    result = FeatureQualityFilter(
        _quality_dataset(),
        qc_rsd_tol=0.3,
        blank_qc_ratio_tol=0.2,
    ).filter_features_by_quality()
    payload = result.audit.plot_payload
    tables = dict(payload.audit_tables)
    tables["blank_mean"] = pd.Series(
        [1000.0, 0.0, 800.0],
        index=["f_stable", "f_unstable", "f_other"],
    )
    tables["qc_mean"] = pd.Series(
        [0.0, 2.0, 3.0],
        index=["f_stable", "f_unstable", "f_other"],
    )
    payload = replace(payload, audit_tables=tables)
    figure = FilteringPlotter(payload)._plot_qc_blank_scatter()
    try:
        axis = figure.axes[0]
        x_lower, x_upper = axis.get_xlim()
        y_lower, y_upper = axis.get_ylim()
        assert x_lower < 0.0
        assert y_lower < 0.0
        assert x_upper < y_upper
    finally:
        import matplotlib.pyplot as plt

        plt.close(figure)


def test_feature_mv_without_sample_result_omits_sample_panel(
    monkeypatch,
) -> None:
    """Do not draw a blank sample panel for an independent feature action."""
    source = _quality_dataset()
    intensity = source.intensity.copy()
    intensity.loc["f_stable", "S1"] = np.nan
    ungrouped = MetaboDataset.from_tables(
        intensity,
        source.sample_metadata.drop(columns="Bio Group"),
        source.feature_metadata,
    )
    result = FeatureMissingValueFilter(
        ungrouped
    ).filter_features_by_missingness()
    audit = result.audit

    assert not audit.valid_biological_groups
    assert audit.sample_tracking.empty
    assert audit.tables["idx_mnar_group"].empty
    assert audit.feature_tracking["Max_Group_MV_Pct"].isna().all()

    plotter = FilteringPlotter(audit.plot_payload)

    def fail_if_sample_panel_is_drawn(*args, **kwargs):
        raise AssertionError("independent Feature MV must omit sample panel")

    monkeypatch.setattr(
        plotter,
        "_plot_sample_mv_stripplot",
        fail_if_sample_panel_is_drawn,
    )
    payload = audit.plot_payload
    dashboard = plotter.plot_mv_filtering_dashboard(
        tracking_df=audit.feature_tracking,
        active_base_tol=payload.active_base_tolerance,
        mnar_group_mv_tol=payload.mnar_group_mv_tolerance,
        mnar_qc_mv_tol=payload.mnar_qc_mv_tolerance,
        mnar_int_threshold=payload.mnar_intensity_threshold,
        mnar_intensity_pct=payload.mnar_intensity_percentile,
    )
    assert dashboard is not None


@pytest.mark.parametrize("sample_filter_run", [False, True])
@pytest.mark.parametrize("has_missing_values", [False, True])
@pytest.mark.parametrize("has_biological_groups", [False, True])
def test_feature_mv_dashboard_composes_all_degradation_states(
    sample_filter_run: bool,
    has_missing_values: bool,
    has_biological_groups: bool,
) -> None:
    """Compose executed states and omit dashboards for skipped MV actions."""
    source = _missingness_layout_dataset(
        has_missing_values=has_missing_values,
        has_biological_groups=has_biological_groups,
    )
    sample_result = (
        SampleMissingValueFilter(
            source,
            sample_mv_tol=0.9,
        ).filter_samples_by_missingness()
        if sample_filter_run
        else None
    )
    feature_input = sample_result.data if sample_result is not None else source
    result = FeatureMissingValueFilter(
        feature_input,
        sample_result=sample_result,
    ).filter_features_by_missingness()
    payload = result.audit.plot_payload
    dashboard = FilteringPlotter(payload).plot_mv_filtering_dashboard(
        tracking_df=result.audit.feature_tracking,
        active_base_tol=payload.active_base_tolerance,
        mnar_group_mv_tol=payload.mnar_group_mv_tolerance,
        mnar_qc_mv_tol=payload.mnar_qc_mv_tolerance,
        mnar_int_threshold=payload.mnar_intensity_threshold,
        mnar_intensity_pct=payload.mnar_intensity_percentile,
    )

    if not has_missing_values:
        assert result.audit.execution_status == "skipped"
        assert result.audit.missing_value_count == 0
        assert dashboard is None
        assert set(result.audit.feature_tracking["Stage1_Status"]) == {
            "NOT_APPLICABLE"
        }
        assert result.data.feature_ids.equals(source.feature_ids)
        return

    labels = (
        set(dashboard.bricks_dict)
        if hasattr(dashboard, "bricks_dict")
        else {dashboard.get_label()}
    )
    visible_labels = {label for label in labels if not label.startswith("ax_")}

    expected = {"flowchart", "s2", "s3"}
    if sample_filter_run:
        expected.add("sample_mv")
    if has_biological_groups:
        expected.add("s1")
    assert result.audit.execution_status == "completed"
    assert visible_labels == expected

    flowchart = dashboard.bricks_dict["flowchart"]
    flow_text = "\n".join(text.get_text() for text in flowchart.texts)
    if has_biological_groups:
        assert "Group Rescue" in flow_text
        assert "R-route Eligibility" in flow_text
    else:
        assert "Group Rescue" not in flow_text
        assert "QC MV Check" in flow_text
        assert "QC MV <=" in flow_text
        qc_rescue_text = "\n".join(
            artist.get_text()
            for artist in dashboard.bricks_dict["s2"].findobj()
            if hasattr(artist, "get_text")
        )
        qc_check_text = "\n".join(
            artist.get_text()
            for artist in dashboard.bricks_dict["s3"].findobj()
            if hasattr(artist, "get_text")
        )
        assert "Min Group MV" not in qc_rescue_text
        assert "Min group MV" not in qc_check_text
        assert "QC MV = 30%" in qc_check_text
