"""Operational routes remain renderable for current and saved legacy audits."""

import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.patches import FancyBboxPatch

from pimqc.plotting.filtering import FilteringPlotter
from pimqc.plotting.payloads import FilteringPlotPayload
from pimqc.reporting import NarrativeStatsReporter
from tests.filtering_fixtures import _quality_dataset
from tests.plot_fixtures import (
    minimal_imputation_payload as _minimal_imputation_payload,
)
from tests.plot_fixtures import (
    minimal_normalization_dataset as _minimal_normalization_dataset,
)
from tests.report_fixtures import _report_input


def _plotter() -> FilteringPlotter:
    """Return a plotter without running filtering or model fitting."""
    return FilteringPlotter(FilteringPlotPayload(data=_quality_dataset()))


def test_route_plotter_accepts_canonical_only_feature_indices():
    """Canonical audit names and legacy rendering access share one index."""
    indices = {
        "idx_r_route": pd.Index(["f_stable", "f_other"]),
        "idx_s_route": pd.Index(["f_unstable"]),
    }
    plotter = FilteringPlotter(
        FilteringPlotPayload(
            data=_quality_dataset(),
            audit_tables=indices,
        )
    )
    pd.testing.assert_index_equal(
        plotter.audit_tables["idx_mar"],
        indices["idx_r_route"],
    )
    pd.testing.assert_index_equal(
        plotter.audit_tables["idx_mnar"],
        indices["idx_s_route"],
    )
    assert set(indices) == {"idx_r_route", "idx_s_route"}


@pytest.mark.parametrize("legacy", [True, False])
def test_route_flowchart_counts_current_and_saved_labels(legacy):
    """Translating display labels must neither drop nor reassign features."""
    statuses = ["MAR", "MNAR (Group)", "MNAR (QC)", "INVALID"]
    tracking = pd.DataFrame({"Stage1_Status": statuses})
    if not legacy:
        tracking = FilteringPlotter._route_tracking(tracking)
    original = tracking.copy(deep=True)
    figure, axis = plt.subplots()
    try:
        _plotter()._plot_mv_filtering_flowchart(
            tracking,
            axis,
            0.8,
            0.2,
            0.5,
            has_group_info=True,
        )
        labels = [artist.get_text() for artist in axis.texts]
        text = "\n".join(labels)
        assert "R-route Eligibility" in text
        assert "R-route" in labels
        assert "S-route Group" in labels
        assert "S-route QC" in labels
        assert labels.count("(n=1)") == 4
        assert not re.search(r"\b(?:MAR|MNAR)\b", text)
        pd.testing.assert_frame_equal(tracking, original)
    finally:
        plt.close(figure)


@pytest.mark.parametrize("grouped", [True, False])
def test_batch_absence_exclusion_is_counted_once_in_flowchart(grouped):
    """Count each batch absence exclusion once in the filtering flowchart."""
    tracking = pd.DataFrame(
        {
            "Stage1_Status": ["INVALID", "INVALID", "R-route"],
            "Batch_Absence_Flag": [True, False, False],
            "Batch_Absence_Excluded": [True, False, False],
            "Batch_Absence_Policy": "exclude",
        }
    )
    figure, axis = plt.subplots()
    try:
        _plotter()._plot_mv_filtering_flowchart(
            tracking,
            axis,
            0.8,
            0.2,
            0.5,
            has_group_info=grouped,
        )
        labels = [item.get_text() for item in axis.texts]
        assert "Batch detection" in labels and "Continue: 2" in labels
        assert "Zero detections" in labels and "in ≥1 batch" in labels
        assert "Excluded: 1" in labels
        assert labels[labels.index("Excluded") + 1] == "(n=1)"
    finally:
        plt.close(figure)


@pytest.mark.parametrize("grouped,joint", [(True, False), (False, True)])
def test_flowchart_sizes_boxes_to_text_and_labels_evidence_use(grouped, joint):
    """Fit the text to each box and label how the evidence was used."""
    tracking = pd.DataFrame(
        {
            "Stage1_Status": ["INVALID", "R-route"],
            "Batch_Absence_Excluded": [True, False],
            "Batch_Absence_Policy": "exclude",
            "Subject_Missingness_Evidence": [
                "undetermined",
                "dual_reference_rejection",
            ],
            "joint_test_routing": joint,
        }
    )
    figure, axis = plt.subplots(figsize=(6.45, 2.35))
    figure.subplots_adjust(left=0, right=1, bottom=0, top=1)
    try:
        _plotter()._plot_mv_filtering_flowchart(
            tracking,
            axis,
            0.8,
            0.2,
            0.5,
            grouped,
            compact=True,
            global_mv_tol=0.7,
        )
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        boxes = [
            patch.get_window_extent(renderer)
            for patch in axis.patches
            if isinstance(patch, FancyBboxPatch)
        ]
        for artist in axis.texts:
            text = artist.get_window_extent(renderer)
            assert any(
                box.contains(text.x0, text.y0)
                and box.contains(text.x1, text.y1)
                for box in boxes
            ), artist.get_text()
        assert all(
            not box.overlaps(other)
            for i, box in enumerate(boxes)
            for other in boxes[i + 1 :]
        )
        assert all(
            axis.bbox.contains(box.x0, box.y0)
            and axis.bbox.contains(box.x1, box.y1)
            for box in boxes
        )
        labels = [text.get_text() for text in axis.texts]
        assert (
            "Joint-test imputation groups"
            if joint
            else "Annotations for review"
        ) in labels
    finally:
        plt.close(figure)


def test_route_flowchart_shows_global_gate_and_overlapping_rescues():
    """Flowchart threshold text and multitag counts match the audit."""
    tracking = pd.DataFrame(
        {
            "Stage1_Status": ["S-route (Group & QC)", "R-route"],
            "Group_Rescue_Flag": [True, False],
            "QC_Rescue_Flag": [True, False],
        }
    )
    figure, axis = plt.subplots()
    try:
        _plotter()._plot_mv_filtering_flowchart(
            tracking,
            axis,
            mnar_group_mv_tol=0.8,
            mnar_qc_mv_tol=0.2,
            active_base_tol=0.5,
            global_mv_tol=0.7,
            has_group_info=True,
            compact=True,
        )
        text = "\n".join(item.get_text() for item in axis.texts)
        assert "Global MV <= 70%" in text
        assert "Group only: 0\nGroup + QC: 1" in text
        assert "S-route QC only\n(n=0)" in text
    finally:
        plt.close(figure)


def test_route_histogram_preserves_legacy_feature_counts():
    """Old status data and palette render the same histogram as new ones."""
    plotter = _plotter()
    tracking = pd.DataFrame(
        {
            "Stage1_Status": ["MAR", "MAR", "INVALID"],
            "MV": [10.0, 20.0, 90.0],
        }
    )
    figure, axes = plt.subplots(1, 2)
    try:
        for axis, source, label in [
            (axes[0], tracking, "MAR"),
            (axes[1], plotter._route_tracking(tracking), "R-route"),
        ]:
            plotter._plot_cutoff_histogram(
                source,
                "MV",
                "Stage1_Status",
                0.5,
                {label: "#8ebad9", "INVALID": "#808080"},
                [label, "INVALID"],
                axis,
                "Eligibility",
                "Missingness (%)",
            )
        heights = [[p.get_height() for p in axis.patches] for axis in axes]
        assert heights[0] == heights[1]
        assert sum(heights[0]) == 3
        for axis in axes:
            labels = "\n".join(
                artist.get_text()
                for artist in axis.findobj()
                if hasattr(artist, "get_text")
            )
            assert "R-route" in labels
            assert not re.search(r"\b(?:MAR|MNAR)\b", labels)
    finally:
        plt.close(figure)


@pytest.mark.parametrize("saved_decisions", [True, False])
def test_blank_scatter_preserves_undetected_and_unmeasurable_statuses(
    monkeypatch, saved_decisions
):
    """Plot saved dispositions and preserve the legacy undetected-Blank
    convention.
    """
    from pimqc.plotting.filtering import diagnostics

    names = ["undetected", "background", "audit_override", "missing_qc"]
    tables = {
        "blank_mean": pd.Series([np.nan, 5.0, 1.0, 1.0], index=names),
        "qc_mean": pd.Series([10.0, 10.0, 10.0, np.nan], index=names),
    }
    if saved_decisions:
        tables["idx_dropped_blank"] = pd.Index(
            ["background", "audit_override", "missing_qc"]
        )
    plotter = FilteringPlotter(
        FilteringPlotPayload(data=_quality_dataset(), audit_tables=tables)
    )
    drawn = {}
    monkeypatch.setattr(
        diagnostics.sns, "scatterplot", lambda **opts: drawn.update(opts)
    )
    figure = plotter._plot_qc_blank_scatter()
    try:
        points = drawn["data"]
        assert points.at["undetected", "Status"] == "Retained"
        assert points.at["undetected", "Blank"] == 0.0
        assert points.at["background", "Status"] == "Filtered"
        assert points.at["audit_override", "Status"] == (
            "Filtered" if saved_decisions else "Retained"
        )
        assert "missing_qc" not in points.index
        assert "Undetected at zero (n=1)" in figure.axes[0].get_ylabel()
        assert "Unplottable pairs omitted (n=1)" in figure.axes[0].get_xlabel()
    finally:
        plt.close(figure)


def test_cross_tab_preserves_complete_unpaired_and_excluded_features():
    """Include complete rows and count unpaired evidence outside the paired
    denominator.
    """
    tracking = pd.DataFrame(
        {
            "quality_route": [
                "R-route",
                "S-route",
                "R-route",
                "INVALID",
                "R-route",
                "S-route",
            ],
            "Subject_Missingness_Evidence": [
                "no_missing_subject",
                "dual_reference_rejection",
                "dual_reference_not_rejected",
                "insufficient_evidence",
                "no_detected_missingness_dependence",
                "discordant",
            ],
        }
    )
    figure, axis = plt.subplots()
    try:
        _plotter()._plot_subject_route_evidence(tracking, axis)
        table = axis.tables[0]
        assert [table[row, 0].get_text().get_text() for row in (1, 2, 3)] == [
            "R-route",
            "S-route",
            "Excluded",
        ]
        assert [table[row, 7].get_text().get_text() for row in (1, 2, 3)] == [
            "3",
            "2",
            "1",
        ]
        assert (
            table[2, 2].get_text().get_text() == "1"
        )  # S-route and both reject
        assert (
            table[3, 5].get_text().get_text() == "1"
        )  # Excluded and insufficient
        note = axis.texts[-1].get_text()
        assert (
            "6 features" in note
            and "5 with actual-sample gaps" in note
            and "3 valid pairs" in note
        )
    finally:
        plt.close(figure)


def test_joint_subject_table_keeps_both_single_test_directions_and_totals():
    """Retain both single-test directions and totals in the paired sample
    table.
    """
    tracking = pd.DataFrame(
        {
            "quality_route": [
                "R-route",
                "S-route",
                "INVALID",
                "S-route",
                "R-route",
                "R-route",
            ],
            "subject_test_group": [
                "subject_complete",
                "dual_rejection",
                "ks_only",
                "cucconi_only",
                "dual_nonrejection",
                "undetermined",
            ],
            "joint_test_routing": True,
        }
    )
    fig, ax = plt.subplots()
    try:
        _plotter()._plot_subject_route_evidence(tracking, ax)
        table = ax.tables[0]
        assert table[3, 3].get_text().get_text() == "1"  # excluded, KS only
        assert table[2, 4].get_text().get_text() == "1"  # S-route, Cucconi only
        assert [table[4, c].get_text().get_text() for c in range(8)] == [
            "Total",
            "1",
            "1",
            "1",
            "1",
            "1",
            "1",
            "6",
        ]
        assert "4 valid KS / Cucconi pairs" in ax.texts[-1].get_text()
    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    "joint, count, label",
    [
        (True, 3, "R- and S-route features"),
        (False, 1, "R-route features"),
    ],
)
def test_qc_precision_histogram_matches_screened_scope(joint, count, label):
    """Use the screened feature set for the QC precision histogram."""
    features = ["regular", "rescue", "failed_rsd", "unverified"]
    tables = {
        "idx_mar": pd.Index(["regular"]),
        "quality_joint_test_routing": joint,
        "qc_rsd_all": pd.Series([0.05, 0.1, 0.5, np.nan], index=features),
    }
    plotter = FilteringPlotter(
        FilteringPlotPayload(data=_quality_dataset(), audit_tables=tables)
    )
    fig, ax = plt.subplots()
    try:
        plotter._plot_rsd_dist(ax=ax)
        assert sum(bar.get_height() for bar in ax.patches) == count
        assert (
            ax.get_legend().get_texts()[0].get_text() == f"{label} (n={count})"
        )
    finally:
        plt.close(fig)


def test_joint_dashboard_separates_subject_actions_from_role_totals():
    """Separate actions on original sample gaps from totals for each role."""
    from dataclasses import replace

    from pimqc.plotting.imputation import ImputationPlotter

    routing = {
        "policy": "joint_tests",
        "by_role": {
            "QC": {"reconstruction": 3, "left_censored": 0, "retained_na": 0},
            "Subject": {
                "reconstruction": 5,
                "left_censored": 1,
                "retained_na": 3,
            },
        },
        "subject_original_by_pattern": {
            "dual_rejection": {"reconstruction": 4},
            "ks_only": {"left_censored": 1},
            "undetermined": {"retained_na": 3},
        },
    }
    plotter = ImputationPlotter(
        replace(_minimal_imputation_payload(), missingness_routing=routing)
    )
    try:
        panels = plotter.plot_imputation_routing_dashboard().bricks_dict
        table = panels["imputation_subject_actions"].tables[0]
        assert [table[r, 4].get_text().get_text() for r in range(1, 6)] == [
            "4",
            "1",
            "0",
            "0",
            "3",
        ]
        assert table[2, 2].get_text().get_text() == "1"
        assert table[5, 3].get_text().get_text() == "3"
        assert (
            "8 original actual-sample gaps"
            in panels["imputation_subject_actions"].texts[-1].get_text()
        )
        assert (
            panels["imputation_routing"].tables[0][1, 4].get_text().get_text()
            == "3"
        )
    finally:
        plt.close("all")


def test_comprehensive_report_distinguishes_subject_test_evidence(tmp_path):
    """Report all Subject outcomes without changing the operational route
    counts.
    """
    data = _report_input()
    metrics = data.pipeline_metrics["high_mv_feature_filtering"]["feature_wise"]
    metrics["subject_evidence_counts"] = {
        "no_missing_subject": 3,
        "dual_reference_rejection": 2,
        "dual_reference_not_rejected": 1,
        "discordant": 4,
        "insufficient_evidence": 5,
        "no_detected_missingness_dependence": 6,
    }
    NarrativeStatsReporter(base_dir=str(tmp_path)).generate_markdown(
        data,
        report_folder="report",
    )
    text = (tmp_path / "report" / "Report_Comprehensive.md").read_text(
        encoding="utf-8"
    )
    for excerpt in (
        "3 features with complete observations",
        "reference for 2 features",
        "neither rejected for 1",
        "tests disagreed for 4",
        "5 had insufficient evidence",
        "no missingness association for 6",
    ):
        assert excerpt in text


@pytest.mark.parametrize("legacy", [True, False])
def test_route_reports_accept_canonical_and_legacy_imputation_stats(
    tmp_path,
    legacy,
):
    """Old audit keys remain readable without exposing mechanism labels."""
    report = _report_input()
    if not legacy:
        feature_filter = report.pipeline_metrics["high_mv_feature_filtering"]
        feature_filter["feature_wise"]["missing_classification"] = {
            "r_route_count": 1,
            "s_route_count": 1,
        }
        imputation = report.pipeline_metrics["missing_value_imputation"]
        imputation["feature_distribution"] = {
            "r_route_count": 1,
            "s_route_count": 1,
        }
        imputation["strategies"] = {
            "s_route_method": "row-wise",
            "s_route_fraction": 0.5,
        }
    NarrativeStatsReporter(base_dir=str(tmp_path)).generate_markdown(
        report,
        report_folder="report",
    )
    for name in ["Report_Comprehensive.md", "Report_Brief.md"]:
        text = (tmp_path / "report" / name).read_text(encoding="utf-8")
        assert "R-route" in text and "S-route" in text
        assert "reconstruction" in text
        assert "special handling" in text or "special-handling" in text
        assert "**row-wise**" in text
        assert "**KNN**" in text
        assert not re.search(r"\b(?:MAR|MNAR)\b", text)
        assert "missing-at-random" not in text
        assert "missing-not-at-random" not in text


def test_mv_dashboard_places_four_diagnostics_below_the_flowchart():
    """Keep sample and feature screening together in a single diagnostic row."""
    from pimqc.processing.filtering import FilteringOrchestrator

    source = _minimal_normalization_dataset()
    values = source.intensity.copy()
    values.iloc[0, 3] = np.nan
    result = (
        FilteringOrchestrator(source.with_intensity(values))
        .run_missingness()
        .feature_result
    )
    dashboard = FilteringPlotter(
        result.audit.plot_payload
    ).plot_mv_filtering_dashboard(
        result.audit.feature_tracking,
        active_base_tol=0.5,
        mnar_group_mv_tol=0.8,
    )
    axes = dashboard.bricks_dict
    diagnostics = [axes[label] for label in ("sample_mv", "s1", "s2", "s3")]
    positions = [axis.get_position() for axis in diagnostics]
    np.testing.assert_allclose(
        [position.y0 for position in positions], positions[0].y0
    )
    assert all(
        left.x1 < right.x0 for left, right in zip(positions, positions[1:])
    )
    flow = axes["flowchart"].get_position()
    assert flow.y0 > positions[0].y1
    assert flow.x0 == pytest.approx(positions[0].x0)
    assert flow.x1 == pytest.approx(positions[-1].x1)
    plt.close("all")
