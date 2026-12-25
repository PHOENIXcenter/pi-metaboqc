"""Regression tests for normalization plotter initialization contracts.

Normalization plotting is assembled from focused plotting components, but the
public plotter must still initialize the shared before/after palette. This test
protects the constructor contract that previously regressed during module
splitting without coupling the suite to private mixin decorators.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from pimqc.plotting import plot_utils as pu
from pimqc.plotting.base import BasePlotter
from pimqc.plotting.normalization import NormalizationPlotter
from pimqc.plotting.payloads import (
    NormalizationPlotPayload,
    snapshot_dataset,
)
from tests.plot_fixtures import (
    minimal_normalization_dataset as _minimal_normalization_dataset,
)


def _auto_selection() -> dict[str, object]:
    """Return an AUTO passport deliberately absent from dataset attributes."""
    candidate_results = [
        {
            "method": "PQN",
            "status": "ok",
            "selected": True,
            "overall_score": 0.75,
            "rle_alignment_change_score": 0.8,
            "variance_stabilization_score": 0.7,
            "qc_structure_change_score": 0.8,
            "sample_structure_score": 0.6,
            "sample_structure_trustworthiness": 0.95,
            "sample_structure_rank_preservation": 0.92,
            "sample_structure_scale_preservation": 0.88,
        },
        {
            "method": "TIC",
            "status": "ok",
            "selected": False,
            "overall_score": 0.65,
            "rle_alignment_change_score": 0.7,
            "variance_stabilization_score": 0.6,
            "qc_structure_change_score": 0.7,
            "sample_structure_score": 0.5,
            "sample_structure_trustworthiness": 0.9,
            "sample_structure_rank_preservation": 0.87,
            "sample_structure_scale_preservation": 0.83,
        },
    ]
    return {
        "requested_method": "Auto",
        "selected_method": "PQN",
        "is_auto": True,
        "candidate_results": candidate_results,
    }


def _saved_diagnostics() -> dict[str, object]:
    """Small saved plot inputs; no normalization or statistics are rerun."""
    qc = {}
    for stage in ("Before Norm", "After Norm"):
        qc[stage] = {
            "rle_records": [
                {
                    "Stage": stage,
                    "Metric": metric,
                    "Value": 0.2,
                    "Q25": 0.1,
                    "Q75": 0.3,
                }
                for metric in ("RLE center offset", "RLE spread")
            ],
            "variance": {
                "feature_stats": pd.DataFrame(
                    {"mean_intensity": [1.0, 2.0, 3.0]}
                ),
                "trend": pd.DataFrame(
                    {
                        "mean_intensity": [1.0, 2.0, 3.0],
                        "dispersion_median": [0.2, 0.3, 0.4],
                        "dispersion_q25": [0.1, 0.2, 0.3],
                        "dispersion_q75": [0.3, 0.4, 0.5],
                    }
                ),
                "mean_variance_abs_rho": 0.5,
                "mean_variance_abs_slope": 0.1,
                "qc_dispersion_median": 0.3,
            },
            "structure": {
                "qc_centroid_distance": pd.Series([0.2, 0.3, 0.4]),
                "qc_pairwise_distance": pd.Series([0.4, 0.5, 0.6]),
            },
        }
    return {
        "qc_diagnostics": qc,
        "sample_structure": {
            "samples": pd.DataFrame(
                {
                    "scale_shift": [-0.05, 0.05],
                    "rank_rho": [0.92, 0.96],
                    "local_trust": [0.95, 0.96],
                }
            ),
            "metrics": {
                "sample_structure_trustworthiness": 0.95,
                "sample_structure_rank_preservation": 0.94,
                "sample_structure_scale_preservation": 0.9,
            },
        },
    }


def test_normalization_plotter_uses_shared_palette_constants() -> None:
    """Initialize split plotting components with the public palette values."""
    raw = snapshot_dataset(_minimal_normalization_dataset())
    normalized = snapshot_dataset(_minimal_normalization_dataset())
    payload = NormalizationPlotPayload(
        raw_data=raw,
        normalized_data=normalized,
        selection={},
        score_component_weights={},
        sample_scale_log_ratio_tolerance=0.25,
        sample_scale_relative_delta_tolerance=0.25,
        global_seed=42,
    )
    plotter = NormalizationPlotter(payload)

    assert plotter.pal == {
        "Before Norm": pu.NEUTRAL_COLOR,
        "After Norm": pu.PRIMARY_ACCENT_COLOR,
    }


def test_standard_format_sizes_special_axis_text_consistently() -> None:
    """Size scientific offsets and logarithmic ticks like ordinary ticks."""
    raw = snapshot_dataset(_minimal_normalization_dataset())
    payload = NormalizationPlotPayload(
        raw_data=raw,
        normalized_data=raw,
        selection={},
        score_component_weights={},
        sample_scale_log_ratio_tolerance=0.25,
        sample_scale_relative_delta_tolerance=0.25,
        global_seed=42,
    )
    plotter = NormalizationPlotter(payload)
    figure, axes = plt.subplots(1, 2)
    scientific_ax, logarithmic_ax = axes
    scientific_ax.plot([1.0, 2.0], [1e-15, 8e-15])
    logarithmic_ax.plot([1.0, 2.0], [1e-5, 1e5])
    logarithmic_ax.set_yscale("log")
    tick_size = 4.5

    for axis in axes:
        plotter._apply_standard_format(
            axis,
            tick_fontsize=tick_size,
            append_stage=False,
        )
    figure.canvas.draw()

    offset = scientific_ax.yaxis.get_offset_text()
    assert offset.get_text()
    assert offset.get_fontsize() == tick_size
    assert offset.get_weight() == pu.DEFAULT_AXIS_TICK_WEIGHT
    assert all(
        label.get_fontsize() == tick_size
        for label in logarithmic_ax.get_yticklabels()
    )
    plt.close(figure)


def test_normalization_auto_dashboard_reads_selection_from_payload() -> None:
    """AUTO dashboard remains available after dataframe attrs are discarded."""
    raw = snapshot_dataset(_minimal_normalization_dataset())
    normalized = snapshot_dataset(_minimal_normalization_dataset())
    selection = _auto_selection()
    selection["qc_rle_reference"] = "heldout_same_material"
    payload = NormalizationPlotPayload(
        raw_data=raw,
        normalized_data=normalized,
        selection=selection,
        score_component_weights={
            "rle_alignment_change_score": 3.0,
            "variance_stabilization_score": 3.0,
            "qc_structure_change_score": 2.0,
            "sample_structure_score": 2.0,
        },
        sample_scale_log_ratio_tolerance=0.25,
        sample_scale_relative_delta_tolerance=0.25,
        global_seed=42,
        **_saved_diagnostics(),
    )
    plotter = NormalizationPlotter(payload)

    dashboard = plotter.plot_normalization_dashboard()
    labels = set(dashboard.bricks_dict)

    assert "auto_norm_stacked_bar" in labels
    from matplotlib.text import Text

    legend = dashboard.bricks_dict["normalization_dashboard_legend"]
    assert "QC repeatability (30%)" in [
        text.get_text() for text in legend.findobj(Text)
    ]
    assert dashboard.bricks_dict[
        "auto_norm_stacked_bar"
    ].get_xlim() == pytest.approx((0, 0.83))
    assert "Norm_Component_Scorecard" in labels
    heat = dashboard.bricks_dict["Norm_Component_Scorecard"]
    assert heat.get_xlabel() == r"QC scores of 0.500 match Robust $\log_2$"
    assert [label.get_text() for label in heat.get_yticklabels()] == [
        "* PQN",
        "TIC",
    ]
    scores = np.ma.column_stack([image.get_array() for image in heat.images])
    np.testing.assert_allclose(
        scores, [[0.8, 0.7, 0.8, 0.6], [0.7, 0.6, 0.7, 0.5]]
    )
    assert "0.500" in [text.get_text() for text in heat.texts]
    assert [
        label.get_text().replace("\n", " ").replace("–", "-")
        for label in heat.get_xticklabels()
    ] == [
        "Held-out QC alignment",
        "QC repeatability",
        "QC compactness",
        "Sample structure preservation",
    ]
    repeatability = dashboard.bricks_dict["QC_Variance"]
    assert repeatability.get_title() == "QC repeatability"
    annotations = " ".join(
        " ".join(text.get_text().split()) for text in repeatability.texts
    )
    assert "Median scaled MAD (75%): 0.300 / 0.300" in annotations
    assert r"Intensity–MAD $|\rho|$ (25%): 0.500 / 0.500" in annotations
    assert "Component score: 0.700" in annotations
    assert "slope" not in annotations
    diagnostics = [
        dashboard.bricks_dict[name]
        for name in (
            "QC_Alignment",
            "QC_Variance",
            "QC_Structure",
            "Sample_Structure",
        )
    ]
    np.testing.assert_allclose(
        [axis.get_position().y0 for axis in diagnostics], 0
    )
    np.testing.assert_allclose(
        [axis.get_position().height for axis in diagnostics],
        diagnostics[0].get_position().height,
    )
    assert heat.get_position().y0 > diagnostics[0].get_position().y1
    alignment = dashboard.bricks_dict["QC_Alignment"]
    assert [
        tick.get_text().replace("\n", " ")
        for tick in alignment.get_xticklabels()
    ] == [
        "Absolute median RLE",
        "Interquartile range of RLE",
    ]
    compactness = dashboard.bricks_dict["QC_Structure"]
    assert [
        tick.get_text().replace("\n", " ")
        for tick in compactness.get_xticklabels()
    ] == [
        "Distance to QC median center",
        "Pairwise QC distance",
    ]
    assert alignment.get_ylim()[0] < 0
    assert len(alignment.containers) == 4  # Before/after points and IQRs.
    assert all(container.has_yerr for container in alignment.containers)
    assert not alignment.patches
    assert [text.get_text() for text in alignment.texts] == [
        "Component score: 0.800"
    ]
    plt.close("all")


def test_fixed_normalization_dashboard_uses_compact_target(
    monkeypatch,
) -> None:
    """Scale fixed-method 2 x 2 exports to two thirds of AUTO width."""
    raw = snapshot_dataset(_minimal_normalization_dataset())
    normalized = snapshot_dataset(_minimal_normalization_dataset())
    payload = NormalizationPlotPayload(
        raw_data=raw,
        normalized_data=normalized,
        selection={
            "requested_method": "VSN",
            "selected_method": "VSN",
            "is_auto": False,
            "candidate_results": [],
        },
        score_component_weights={},
        sample_scale_log_ratio_tolerance=0.25,
        sample_scale_relative_delta_tolerance=0.25,
        global_seed=42,
    )
    plotter = NormalizationPlotter(payload)
    for method_name in (
        "_plot_qc_rle_boxplot",
        "_plot_qc_variance_stabilization",
        "_plot_qc_structure_improvement",
        "_plot_sample_structure_preservation",
    ):
        monkeypatch.setattr(
            plotter, method_name, lambda *a, **k: k.get("ax", k.get("ax_geom"))
        )

    dashboard = plotter.plot_normalization_dashboard()

    assert dashboard is not None
    assert BasePlotter._dashboard_grid_shape(dashboard) == (2, 2)
    assert set(dashboard.bricks_dict) == {
        "QC_Alignment",
        "QC_Variance",
        "QC_Structure",
        "Sample_Structure",
    }
    expected_width = pu.TWO_BY_TWO_DASHBOARD_TARGET_WIDTH_IN / 2.0
    for brick in dashboard.bricks_dict.values():
        assert np.isclose(brick.get_position().width, expected_width)
    plt.close("all")


def test_decorated_fixed_normalization_dashboard_uses_two_by_two_preview() -> (
    None
):
    """Ignore small legend-induced offsets when resolving preview width."""
    raw = snapshot_dataset(_minimal_normalization_dataset())
    normalized = snapshot_dataset(_minimal_normalization_dataset())
    payload = NormalizationPlotPayload(
        raw_data=raw,
        normalized_data=normalized,
        selection={
            "requested_method": "VSN",
            "selected_method": "VSN",
            "is_auto": False,
            "candidate_results": [],
        },
        score_component_weights={},
        sample_scale_log_ratio_tolerance=0.25,
        sample_scale_relative_delta_tolerance=0.25,
        global_seed=42,
        **_saved_diagnostics(),
    )

    dashboard = NormalizationPlotter(payload).plot_normalization_dashboard()

    assert dashboard is not None
    assert BasePlotter._dashboard_grid_shape(dashboard) == (2, 2)
    assert (
        BasePlotter.resolve_dashboard_display_width(dashboard)
        == pu.TWO_BY_TWO_DASHBOARD_DISPLAY_WIDTH
    )
    plt.close("all")


@pytest.mark.parametrize("mode", ["auto", "fixed", "article"])
@pytest.mark.parametrize("trend_missing", ["empty", "nonfinite"])
def test_normalization_omits_unavailable_variance_panel_and_stage_legend(
    mode,
    trend_missing,
):
    """A valid scalar score does not require a drawable binned trend."""
    data = snapshot_dataset(_minimal_normalization_dataset())
    diagnostic = _saved_diagnostics()
    for stage in diagnostic["qc_diagnostics"].values():
        trend = stage["variance"]["trend"]
        stage["variance"]["trend"] = (
            trend.iloc[:0] if trend_missing == "empty" else trend * np.nan
        )
    selection = {} if mode == "fixed" else _auto_selection()
    plotter = NormalizationPlotter(
        NormalizationPlotPayload(
            raw_data=data,
            normalized_data=data,
            selection=selection,
            score_component_weights={
                "rle_alignment_change_score": 0.3,
                "variance_stabilization_score": 0.3,
                "qc_structure_change_score": 0.2,
                "sample_structure_score": 0.2,
            },
            sample_scale_log_ratio_tolerance=0.25,
            sample_scale_relative_delta_tolerance=0.25,
            global_seed=42,
            **diagnostic,
        )
    )
    dashboard = (
        plotter.plot_normalization_article_dashboard()
        if mode == "article"
        else plotter.plot_normalization_dashboard()
    )
    assert dashboard is not None
    assert all(
        "variance" not in label.lower() for label in dashboard.bricks_dict
    )
    assert all(ax.get_visible() for ax in dashboard.bricks_dict.values())
    from matplotlib.text import Text

    text = [
        artist.get_text()
        for ax in dashboard.bricks_dict.values()
        for artist in ax.findobj(Text)
    ]
    assert not any("Insufficient" in t for t in text)
    assert "QC variance stabilization stages" not in text
    if mode != "fixed":
        assert (
            "QC variance stabilization (30%)" in text
        )  # Score legend stays valid.
        assert selection["candidate_results"][0]["overall_score"] == 0.75
    plt.close("all")


def test_normalization_contribution_bars_use_shared_score_support():
    """A missing diagnostic contributes zero while excluded components
    vanish.
    """
    import patchworklib as pw

    data = snapshot_dataset(_minimal_normalization_dataset())
    selection = _auto_selection()
    row = selection["candidate_results"][0]
    row["qc_structure_change_score"] = None
    row["overall_score"] = 0.4
    selection["candidate_results"] = [row]
    selection["scorecard"] = {
        "supported_components": [
            "rle_alignment_change_score",
            "qc_structure_change_score",
        ]
    }
    plotter = NormalizationPlotter(
        NormalizationPlotPayload(
            raw_data=data,
            normalized_data=data,
            selection=selection,
            score_component_weights={
                "rle_alignment_change_score": 0.3,
                "variance_stabilization_score": 0.2,
                "qc_structure_change_score": 0.3,
                "sample_structure_score": 0.2,
            },
            sample_scale_log_ratio_tolerance=0.25,
            sample_scale_relative_delta_tolerance=0.25,
            global_seed=42,
        )
    )
    pw.clear()
    bars = plotter.plot_normalization_score_summary(show_legend=False)
    np.testing.assert_allclose(
        [bar.get_width() for bar in bars.patches], [0.4, 0.0]
    )
    plt.close("all")


@pytest.mark.parametrize(
    "panel",
    [
        "_plot_qc_rle_boxplot",
        "_plot_qc_variance_stabilization",
        "_plot_qc_structure_improvement",
        "_plot_sample_structure_preservation",
    ],
)
def test_empty_normalization_diagnostics_return_none_without_placeholder(panel):
    """Return no placeholder panel when normalization diagnostics are empty."""
    data = snapshot_dataset(_minimal_normalization_dataset())
    plotter = NormalizationPlotter(
        NormalizationPlotPayload(
            raw_data=data,
            normalized_data=data,
            selection={},
            score_component_weights={},
            sample_scale_log_ratio_tolerance=0.25,
            sample_scale_relative_delta_tolerance=0.25,
            global_seed=42,
        )
    )
    assert getattr(plotter, panel)() is None
    assert plotter.plot_normalization_dashboard() is None
    plt.close("all")
