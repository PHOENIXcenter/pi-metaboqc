"""Candidate comparisons show the final distributions used in scoring."""

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import to_rgba
import numpy as np
import pandas as pd
import pytest

from pimqc.core import MetaboDataset
from pimqc.plotting import plot_utils as pu
from pimqc.plotting.correction import CorrectionPlotter
from pimqc.plotting.payloads import CorrectionPlotPayload


RSD_PANEL = "candidate_qc_rsd_comparison"
D_RATIO_PANEL = "candidate_d_ratio_comparison"
METHODS = (
    "SERRF",
    "QC-SVR",
    "QC-RLSC",
    "MetaNorm-rLOESS",
    "RUV-III",
    "WaveICA 2.0",
)


@pytest.fixture
def candidate_dashboard(monkeypatch):
    """Build saved diagnostics directly, without fitting correction models."""
    calls = {}
    original_boxplot = Axes.boxplot

    def record_boxplot(ax, values, *args, **kwargs):
        artists = original_boxplot(ax, values, *args, **kwargs)
        if ax.get_label() in (RSD_PANEL, D_RATIO_PANEL):
            calls[ax.get_label()] = {
                "values": [np.asarray(value).copy() for value in values],
                "positions": np.asarray(kwargs["positions"]),
                "artists": artists,
            }
        return artists

    monkeypatch.setattr(Axes, "boxplot", record_boxplot)

    def build(*, multi_batch=True):
        samples = pd.Index(["Q1", "Q2", "S1", "S2"], name="Sample Name")
        features = pd.Index(["F1", "F2", "F3"], name="Metabolite")
        metadata = pd.DataFrame(
            {
                "Sample Type": ["QC", "QC", "Sample", "Sample"],
                "Batch": ["B1", "B2", "B1", "B2"]
                if multi_batch
                else ["B1"] * 4,
                "Inject Order": [1, 2, 3, 4],
            },
            index=samples,
        )
        source = MetaboDataset.from_tables(
            pd.DataFrame(100.0, index=features, columns=samples), metadata
        )
        frame = source.annotated_frame()
        results = {}
        for index, method in enumerate(METHODS):
            regression = method in {"QC-SVR", "QC-RLSC"}
            stages = (
                ["Intra-batch corrected"]
                if regression
                else [f"{method} corrected"]
            )
            if regression and multi_batch:
                stages.append("Inter-batch corrected")
            full_only = method in {"RUV-III", "WaveICA 2.0"}
            final_full = pd.Series([0.08, 0.10, 0.12]) + index * 0.01
            final_oof = pd.Series([0.18, 0.20, 0.22]) + index * 0.01
            full_rsd = {"Original": pd.Series([0.4, 0.5, 0.6])}
            oof_rsd = {}
            for stage in stages:
                full_rsd[stage] = (
                    final_full
                    if stage == stages[-1]
                    else (pd.Series([0.61, 0.62, 0.63]))
                )
                oof_rsd[stage] = (
                    final_oof
                    if stage == stages[-1]
                    else (pd.Series([0.71, 0.72, 0.73]))
                )
            results[method] = {
                "auto_score": 1.0 - index * 0.1,
                "implementation": "python",
                "candidate_params": {},
                "stage_dfs": {stage: frame for stage in ["Original", *stages]},
                "stage_oof_dfs": {stage: frame for stage in stages},
                "stage_qc_rsd": full_rsd,
                "stage_oof_qc_rsd": oof_rsd,
                "final_rsd_full": float(final_full.median()),
                "final_rsd_oof": float(final_oof.median()),
                "eval_rsd": float(
                    (final_full if full_only else final_oof).median()
                ),
                "validation": {
                    "evaluation_basis": "full_model" if full_only else "oof",
                    "eligible_for_auto": True,
                },
                "d_ratio_baseline": pd.Series([45.0, 50.0, 55.0]),
                "d_ratio_current_full": pd.Series([10.0, 15.0, 20.0]) + index,
                "d_ratio_current_oof": pd.Series([25.0, 30.0, 35.0]) + index,
                "d_ratio_evaluation_basis": (
                    "full_model" if full_only else "oof"
                ),
            }
        plotter = CorrectionPlotter(
            CorrectionPlotPayload(
                source_data=source,
                selected_stages={},
                candidate_results=results,
                selected_prediction=None,
                internal_standard_ids=(),
                boundary_type="IQR",
            )
        )
        return plotter, results, calls

    yield build
    plt.close("all")


def _values_at(call, position):
    matches = np.flatnonzero(np.isclose(call["positions"], position))
    assert len(matches) == 1, "Each evaluated candidate needs one centered box"
    return call["values"][matches[0]]


def test_score_summary_axis_uses_only_drawn_contributions(candidate_dashboard):
    """Keep the zero baseline and leave room after the longest valid score."""
    plotter, results, _ = candidate_dashboard()
    results = {name: results[name] for name in ("SERRF", "QC-SVR")}
    results["SERRF"].update(
        selection_mode="full_fallback",
        auto_score=0.6,
        score_components={
            "qc_performance": {"weight": 0.7, "contribution": 0.4},
            "sample_structure": {"weight": 0.3, "contribution": 0.2},
        },
    )
    results["QC-SVR"].update(status="failed", auto_score=0.99)
    _, ax = plt.subplots()
    plotter.plot_correction_score_summary(
        results, "SERRF", ax, show_legend=False
    )
    assert ax.get_xlim() == pytest.approx((0, 0.68))
    assert "0.600" in {label.get_text() for label in ax.texts}


def test_component_scorecard_order_and_zero_vs_missing(candidate_dashboard):
    """Check axis order and distinguish measured zero from unavailable
    agreement.
    """
    plotter, results, _ = candidate_dashboard()
    for i, result in enumerate(results.values()):
        result["selection_mode"] = "oof_scored"
        result["score_components"] = {
            key: {"score": score, "input_supported": True}
            for key, score in (
                ("qc_performance", 0.6),
                ("heldout_qc_gain", 0.7),
                ("sample_structure", 0.8),
                ("oof_consistency", None if i else 0.0),
            )
        }
    _, ax = plt.subplots()
    plotter.plot_correction_component_scorecard(results, "SERRF", ax)
    assert [
        label.get_text().replace("\n", " ") for label in ax.get_xticklabels()
    ] == [
        "QC precision",
        "Held-out QC gain",
        "Full/OOF agreement",
        "Sample structure preservation",
    ]
    assert {"0.000", "NA"} <= {value.get_text() for value in ax.texts}
    for result in results.values():
        result["selection_mode"] = "full_fallback"
    _, ax = plt.subplots()
    plotter.plot_correction_component_scorecard(results, "SERRF", ax)
    assert [
        label.get_text().replace("\n", " ") for label in ax.get_xticklabels()
    ] == [
        "QC precision",
        "Sample structure preservation",
    ]


def test_paired_oof_panel_uses_saved_delta_quantiles_and_skips_full_fallback(
    candidate_dashboard,
):
    """Plot saved paired OOF quantiles only when validation was available."""
    plotter, results, _ = candidate_dashboard()
    selected = results["SERRF"]
    selected["selection_mode"] = "oof_scored"
    quantiles = {
        "q10": -8.0,
        "q25": -4.0,
        "median": -2.0,
        "q75": 1.0,
        "q90": 3.0,
    }
    selected["oof_constraint"] = {
        "status": "available",
        "paired_feature_count": 2,
        "expected_feature_count": 3,
        "directional_deltas": {
            "qc_rsd": quantiles,
            "d_ratio": dict(quantiles, median=0.0),
        },
    }
    boxes = plotter.paired_oof_box_stats(selected)
    assert [box["med"] for box in boxes] == [-2.0, 0.0]
    for article in (False, True):
        render = (
            plotter.plot_correction_article_dashboard
            if article
            else plotter.plot_correction_dashboard
        )
        panel = (
            "article_correction_oof_agreement"
            if article
            else "selected_correction_oof_agreement"
        )
        axes = render(results, "SERRF").bricks_dict
        assert "2/3 features paired" in axes[panel].get_title()
        assert [tick.get_text() for tick in axes[panel].get_xticklabels()] == [
            "QC-RSD",
            "D-ratio",
        ]
        for box in axes[panel].patches:
            assert box.get_linewidth() == pu.DEFAULT_AXIS_LINEWIDTH
        for line in axes[panel].lines[1:]:
            assert line.get_linewidth() == pu.DEFAULT_AXIS_LINEWIDTH
        selected["selection_mode"] = "full_fallback"
        assert panel not in render(results, "SERRF").bricks_dict
        selected["selection_mode"] = "oof_scored"


def test_correction_summary_height_grows_with_candidate_count(
    candidate_dashboard,
):
    """Keep candidate rows legible while selected-method diagnostics stay
    compact.
    """
    from copy import deepcopy

    plotter, results, _ = candidate_dashboard()
    small = plotter.plot_correction_dashboard(results, "SERRF")
    small_height = (
        small.bricks_dict["correction_eval_summary"].get_position().height
    )
    diagnostic_height = (
        small.bricks_dict["selected_correction_qc_performance"]
        .get_position()
        .height
    )
    for index in range(6):
        results[f"Candidate {index}"] = deepcopy(results["SERRF"])
    large = plotter.plot_correction_dashboard(results, "SERRF")
    summary = large.bricks_dict["correction_eval_summary"].get_position()
    heatmap = large.bricks_dict["correction_component_scorecard"].get_position()
    assert summary.height > small_height
    assert heatmap.height == pytest.approx(summary.height)
    assert large.bricks_dict[
        "selected_correction_qc_performance"
    ].get_position().height == pytest.approx(diagnostic_height)


def test_selected_dashboard_uses_saved_gain_and_matched_pairs(
    candidate_dashboard, tmp_path
):
    """Keep hierarchical weighting, true zeros, and Full-only reflow in the
    plot.
    """
    plotter, results, _ = candidate_dashboard()
    result = results["SERRF"]
    result["selection_mode"] = "oof_scored"
    result["heldout_qc_gain"] = {
        "status": "available",
        "score": 0.375,
        "feature_evidence": [
            {
                "feature_id": "F1",
                "batch": "B1",
                "raw_qc_rsd": 0.10,
                "heldout_qc_rsd": 0.18,
                "complete_prediction": True,
            },
            {
                "feature_id": "F1",
                "batch": "B1",
                "raw_qc_rsd": 0.12,
                "heldout_qc_rsd": 0.0,
                "complete_prediction": True,
            },
            {
                "feature_id": "F1",
                "batch": "B2",
                "raw_qc_rsd": 0.14,
                "heldout_qc_rsd": None,
                "complete_prediction": False,
            },
            {
                "feature_id": "F2",
                "batch": "B1",
                "raw_qc_rsd": 0.10,
                "heldout_qc_rsd": 0.05,
                "complete_prediction": True,
            },
        ],
    }
    result["oof_constraint"] = {
        "status": "available",
        "score": 0.52,
        "paired_feature_count": 2,
        "expected_feature_count": 3,
        "feature_evidence": [
            {
                "paired": True,
                "full_qc_rsd": 0.0,
                "oof_qc_rsd": 0.06,
                "full_d_ratio": 40.0,
                "oof_d_ratio": 50.0,
            },
            {
                "paired": True,
                "full_qc_rsd": 0.02,
                "oof_qc_rsd": 0.0,
                "full_d_ratio": 10.0,
                "oof_d_ratio": 20.0,
            },
            {
                "paired": False,
                "full_qc_rsd": 0.01,
                "oof_qc_rsd": 0.20,
                "full_d_ratio": 15.0,
                "oof_d_ratio": 95.0,
            },
        ],
    }
    pairs, improved, total = plotter.heldout_qc_pairs(result)
    assert total == 4
    np.testing.assert_allclose(pairs, [[10.0, 18.0], [12.0, 0.0], [10.0, 5.0]])
    assert improved == pytest.approx(0.625)
    dashboard = plotter.plot_correction_dashboard(results, "SERRF")
    axes = dashboard.bricks_dict
    assert len(axes) == 7  # Six panels plus the shared legend.
    full_model = axes["selected_correction_qc_performance"]
    assert len(full_model.patches) == 4
    assert [tick.get_text() for tick in full_model.get_xticklabels()] == [
        "QC-RSD",
        "D-ratio",
    ]
    gain = axes["selected_correction_heldout_gain"]
    assert gain.get_xscale() == gain.get_yscale() == "linear"
    assert gain.collections[0].get_array().sum() == 3
    assert "improved = 62.5%" in gain.texts[0].get_text()
    assert "Complete pairs = 3/4" in gain.texts[0].get_text()
    agreement = axes["selected_correction_oof_agreement"]
    assert [tick.get_text() for tick in agreement.get_xticklabels()] == [
        "QC-RSD\nMedian 0.00×\n1/2 defined",
        "D-ratio\nMedian 1.62×",
    ]
    assert len(agreement.patches) == 2
    plotter.save_and_show_pw(
        dashboard,
        file_path=str(tmp_path / "correction_oof.svg"),
        show_plot=False,
    )
    result["selection_mode"] = "full_fallback"
    fallback = plotter.plot_correction_dashboard(results, "SERRF").bricks_dict
    assert set(fallback) == {
        "correction_eval_summary",
        "correction_component_scorecard",
        "correction_dashboard_legend",
        "selected_correction_qc_performance",
        "selected_correction_sample_structure",
    }


def test_heldout_panel_never_infers_observations_from_clipped_gains(
    candidate_dashboard,
):
    """Incomplete evidence and legacy scalar scores cannot supply an OOF
    coordinate.
    """
    plotter, _, _ = candidate_dashboard()
    row = {"feature_id": "F1", "batch": "B1", "gain_score": 0.0}
    result = {
        "heldout_qc_gain": {"status": "available", "feature_evidence": [row]}
    }
    assert plotter.heldout_qc_pairs(result) is None
    row.update(raw_qc_rsd=0.30, heldout_qc_rsd=0.01, complete_prediction=False)
    assert plotter.heldout_qc_pairs(result) is None
    row["complete_prediction"] = True
    _, ax = plt.subplots()
    plotter.plot_heldout_qc_pairs(plotter.heldout_qc_pairs(result), ax)
    assert ax.get_xscale() == ax.get_yscale() == "log"
    assert ax.collections[0].get_array().sum() == 1
    np.testing.assert_allclose(ax.get_xlim(), ax.get_ylim())
    np.testing.assert_allclose(ax.lines[0].get_xdata(), ax.lines[0].get_ydata())


def test_oof_boxplot_handles_undefined_and_extreme_ratios(candidate_dashboard):
    """A zero denominator is undefined. Very small denominators remain in the
    median.
    """
    plotter, _, _ = candidate_dashboard()
    _, ax = plt.subplots()
    full = np.r_[np.ones(4), 1.0e-11]
    values = np.column_stack((full, [1.0, 1.5, 2.0, 2.5, 1.0]))
    plotter.plot_paired_oof_values(
        {"QC-RSD": values, "D-ratio": np.array([[0.0, 100.0]])}, ax
    )
    assert len(ax.patches) == 1
    assert ax.get_ylim()[1] < 10
    assert ax.get_yscale() == "log"
    assert [tick.get_text() for tick in ax.get_xticklabels()] == [
        "QC-RSD\nMedian 2.00×",
        "D-ratio\nUndefined\n0/1 defined",
    ]
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [1.0, 1.0])


def test_correction_evidence_export_separates_unavailable_and_measured_zero(
    tmp_path,
):
    """Retain measured zeros and double-zero exclusions in exported OOF
    evidence.
    """
    from types import SimpleNamespace
    from pimqc.processing.correction.runner import CorrectionStageRunner

    results = {
        "measured": {
            "selection_mode": "oof_scored",
            "validation": {"eligible_for_auto": True},
            "score_components": {"oof_consistency": {"score": 0.0}},
            "oof_constraint": {
                "score": 0.0,
                "conditional_score": 0.0,
                "coverage": 0.8,
                "double_zero_feature_count": 1,
                "directional_deltas": {
                    "qc_rsd": {
                        "q10": -4.0,
                        "q25": -2.0,
                        "median": 1.0,
                        "q75": 3.0,
                        "q90": 5.0,
                    },
                    "d_ratio": {
                        "q10": 0.0,
                        "q25": 1.0,
                        "median": 2.0,
                        "q75": 3.0,
                        "q90": 4.0,
                    },
                },
                "feature_evidence": [
                    {
                        "feature_id": "F",
                        "paired": False,
                        "double_zero_qc_rsd": True,
                    }
                ],
            },
        },
        "unavailable": {"validation": {"eligible_for_auto": False}},
    }
    audit = SimpleNamespace(
        is_auto=True, plot_payload=SimpleNamespace(candidate_results=results)
    )
    runner = CorrectionStageRunner(SimpleNamespace(), tmp_path)
    runner._export_oof_evidence(audit)
    summary = pd.read_csv(
        tmp_path / "Correction_OOF_Consistency.csv"
    ).set_index("method")
    assert summary.loc["measured", "score_in_auto"] == 0
    assert summary.loc["measured", "heldout_qc_cell_coverage"] == 0.8
    assert summary.loc["measured", "double_zero_feature_count"] == 1
    assert summary.loc["measured", "qc_rsd_oof_minus_full_pp_median"] == 1.0
    assert summary.loc["measured", "d_ratio_oof_minus_full_pp_q75"] == 3.0
    assert pd.isna(summary.loc["unavailable", "score_in_auto"])
    features = pd.read_csv(tmp_path / "Correction_OOF_Features.csv")
    assert features.loc[0, "double_zero_qc_rsd"]
    assert not features.loc[0, "paired"]


def test_candidate_dashboard_uses_final_scoring_basis_and_shared_positions(
    candidate_dashboard,
):
    """Render Full-model score components at shared candidate positions."""
    plotter, results, calls = candidate_dashboard()
    dashboard = plotter.plot_correction_candidate_dashboard(results, "SERRF")
    assert set(dashboard.bricks_dict) == {
        RSD_PANEL,
        D_RATIO_PANEL,
        "correction_mode_legend",
    }
    rsd_ax = dashboard.bricks_dict[RSD_PANEL]
    d_ratio_ax = dashboard.bricks_dict[D_RATIO_PANEL]
    positions = rsd_ax.get_yticks()
    assert len(positions) == 7
    np.testing.assert_allclose(positions, d_ratio_ax.get_yticks())
    for name in (RSD_PANEL, D_RATIO_PANEL):
        np.testing.assert_allclose(calls[name]["positions"], positions)
        assert dashboard.bricks_dict[name].get_legend() is None
    np.testing.assert_allclose(
        _values_at(calls[RSD_PANEL], positions[0]), [40.0, 50.0, 60.0]
    )
    np.testing.assert_allclose(
        _values_at(calls[D_RATIO_PANEL], positions[0]), [45.0, 50.0, 55.0]
    )
    for index, method in enumerate(METHODS, start=1):
        result = results[method]
        final_stage = next(reversed(result["stage_dfs"]))
        expected_rsd = result["stage_qc_rsd"][final_stage]
        np.testing.assert_allclose(
            _values_at(calls[RSD_PANEL], positions[index]), expected_rsd * 100
        )
        np.testing.assert_allclose(
            _values_at(calls[D_RATIO_PANEL], positions[index]),
            result["d_ratio_current_full"],
        )
    labels = [tick.get_text() for tick in rsd_ax.get_yticklabels()]
    assert all("OOF" not in label and "Full" not in label for label in labels)
    assert all("Intra" not in label for label in labels)
    assert sum("inter-batch" in label for label in labels) == 2
    assert [label for label in labels if label.startswith("* ")] == ["* SERRF"]
    # Both limits are driven by the displayed observations, not fixed 0/100.
    assert 0 < d_ratio_ax.get_xlim()[0] < 14
    assert 55 < d_ratio_ax.get_xlim()[1] < 100
    assert not d_ratio_ax.get_yticklabels()
    rsd_bounds = rsd_ax.get_position()
    d_ratio_bounds = d_ratio_ax.get_position()
    assert rsd_bounds.x1 < d_ratio_bounds.x0
    assert rsd_bounds.y0 == pytest.approx(d_ratio_bounds.y0)
    assert rsd_bounds.height == pytest.approx(d_ratio_bounds.height)
    legend_ax = dashboard.bricks_dict["correction_mode_legend"]
    assert legend_ax.get_position().y1 < rsd_bounds.y0
    assert legend_ax.get_legend() is not None
    colors = ["tab:gray", *[pu.PRIMARY_ACCENT_COLOR] * len(METHODS)]
    for name in (RSD_PANEL, D_RATIO_PANEL):
        boxes = calls[name]["artists"]["boxes"]
        for index, (patch, color) in enumerate(zip(boxes, colors)):
            np.testing.assert_allclose(
                patch.get_facecolor(),
                to_rgba(pu.get_equivalent_hex(color, alpha=1.0)),
            )
            assert patch.get_linestyle() in {"-", "solid"}


def test_candidate_dashboard_respects_independent_metric_basis(
    candidate_dashboard,
):
    """Keep descriptive candidate metrics independent from the score basis."""
    plotter, results, calls = candidate_dashboard(multi_batch=False)
    result = results["QC-SVR"]
    result["d_ratio_evaluation_basis"] = "full_model"
    dashboard = plotter.plot_correction_candidate_dashboard(results, "SERRF")
    position = dashboard.bricks_dict[RSD_PANEL].get_yticks()[2]
    np.testing.assert_allclose(
        _values_at(calls[RSD_PANEL], position),
        result["stage_qc_rsd"]["Intra-batch corrected"] * 100,
    )
    np.testing.assert_allclose(
        _values_at(calls[D_RATIO_PANEL], position),
        result["d_ratio_current_full"],
    )
    assert calls[RSD_PANEL]["artists"]["boxes"][2].get_linestyle() in {
        "-",
        "solid",
    }
    assert calls[D_RATIO_PANEL]["artists"]["boxes"][2].get_linestyle() in {
        "-",
        "solid",
    }
    for name in (RSD_PANEL, D_RATIO_PANEL):
        labels = [
            tick.get_text()
            for tick in dashboard.bricks_dict[name].get_yticklabels()
        ]
        assert all(
            "Inter" not in label and "Intra" not in label for label in labels
        )


def test_explicit_full_diagnostic_remains_visible_without_auto_eligibility(
    candidate_dashboard,
):
    """Drawing a requested Full result must not grant it AUTO eligibility."""
    plotter, results, calls = candidate_dashboard(multi_batch=False)
    result = results["QC-SVR"]
    result["explicit_selection"] = True
    result["auto_score"] = None
    result["validation"] = {
        "evaluation_basis": "unavailable",
        "eligible_for_auto": False,
    }
    result["d_ratio_evaluation_basis"] = "unavailable"
    dashboard = plotter.plot_correction_candidate_dashboard(
        {"QC-SVR": result}, "QC-SVR"
    )
    position = dashboard.bricks_dict[RSD_PANEL].get_yticks()[1]
    np.testing.assert_allclose(
        _values_at(calls[RSD_PANEL], position),
        result["stage_qc_rsd"]["Intra-batch corrected"] * 100,
    )
    np.testing.assert_allclose(
        _values_at(calls[D_RATIO_PANEL], position),
        result["d_ratio_current_full"],
    )
    assert result["validation"]["eligible_for_auto"] is False
    assert result["validation"]["evaluation_basis"] == "unavailable"
    assert result["auto_score"] is None


def test_candidate_dashboard_marks_selected_method_not_first_rank(
    candidate_dashboard,
):
    """Mark the recorded winner rather than assuming the first plotted row."""
    plotter, results, calls = candidate_dashboard()
    dashboard = plotter.plot_correction_candidate_dashboard(results, "RUV-III")
    for name in (RSD_PANEL, D_RATIO_PANEL):
        marked = [
            tick.get_text()
            for tick in dashboard.bricks_dict[name].get_yticklabels()
            if tick.get_text().startswith("* ")
        ]
        assert marked == (["* RUV-III"] if name == RSD_PANEL else [])


def test_candidate_boxes_share_method_labels_without_count_columns(
    candidate_dashboard,
):
    """Use one legible method axis and the standard compact notebook width."""
    plotter, results, _ = candidate_dashboard()
    results["QC-RUV"] = {
        **results["RUV-III"],
        "d_ratio_current_full": pd.Series([0.0, np.nan, np.inf]),
    }
    dashboard = plotter.plot_correction_candidate_dashboard(
        results, "MetaNorm-rLOESS"
    )
    rsd = dashboard.bricks_dict[RSD_PANEL]
    labels = rsd.get_yticklabels()
    assert len(labels) == 8
    assert any(label.get_text() == "* MetaNorm-rLOESS" for label in labels)
    d_ratio = dashboard.bricks_dict[D_RATIO_PANEL]
    assert d_ratio.get_shared_y_axes().joined(rsd, d_ratio)
    assert rsd.get_ylabel().replace("\u00a0", " ") == "Correction method"
    assert not d_ratio.get_ylabel()
    assert not d_ratio.get_yticklabels()
    assert not rsd.texts and not d_ratio.texts
    assert plotter.resolve_dashboard_display_width(dashboard) in {"40%", "60%"}
    renderer = rsd.figure.canvas.get_renderer()
    extents = [label.get_window_extent(renderer) for label in labels]
    assert all(
        upper.y0 > lower.y1 for upper, lower in zip(extents, extents[1:])
    )


@pytest.mark.parametrize("failure", ["required_oof", "score_none", "score_nan"])
def test_candidate_dashboard_omits_ineligible_and_marks_unscored_as_na(
    candidate_dashboard,
    failure,
    monkeypatch,
):
    """Show ineligible candidates explicitly without inventing scores."""
    from pimqc.plotting.correction import scorecards

    warnings = []
    monkeypatch.setattr(
        scorecards.logger, "warning", lambda *args: warnings.append(args)
    )
    plotter, results, calls = candidate_dashboard()
    method = "MetaNorm-rLOESS"
    result = results[method]
    if failure == "required_oof":
        result["validation"].update(
            evaluation_basis="unavailable", eligible_for_auto=False
        )
        result["stage_oof_qc_rsd"] = {}
        result["final_rsd_oof"] = None
        # This descriptive full-fit D-ratio must not stand in for a score.
        result["d_ratio_evaluation_basis"] = "full_model"
    else:
        result["auto_score"] = None if failure == "score_none" else float("nan")
    dashboard = plotter.plot_correction_candidate_dashboard(results, "SERRF")
    for name in (RSD_PANEL, D_RATIO_PANEL):
        axis = dashboard.bricks_dict[name]
        labels = [
            tick.get_text()
            for tick in dashboard.bricks_dict[RSD_PANEL].get_yticklabels()
        ]
        if failure == "required_oof":
            assert all("MetaNorm" not in label for label in labels)
            assert len(axis.get_yticks()) == 6
            # Plot filtering must preserve the original audit result.
            assert method in results
            continue
        candidate_index = next(
            index for index, label in enumerate(labels) if "MetaNorm" in label
        )
        position = axis.get_yticks()[candidate_index]
        assert len(axis.get_yticks()) == 7
        assert not np.isclose(calls[name]["positions"], position).any()
        assert any(
            text.get_text() == "N/A"
            and np.isclose(text.get_position()[1], position)
            for text in axis.texts
        )

    if failure == "required_oof":
        # Descriptive full-fit preservation must not make the omitted
        # candidate reappear in either scorecard.
        for candidate in results.values():
            candidate.update(
                technical_precision_score=0.6,
                d_ratio_preservation_score=0.7,
                sample_structure_score=0.8,
                sample_structure_metrics={
                    "sample_structure_trustworthiness": 0.8,
                    "sample_structure_rank_preservation": 0.8,
                    "sample_structure_scale_preservation": 0.8,
                },
            )
        for render in (
            plotter.plot_correction_score_summary,
            plotter.plot_correction_preservation_scorecard,
        ):
            _, ax = plt.subplots()
            render(results, "SERRF", ax=ax)
            assert all(
                "MetaNorm" not in t.get_text() for t in ax.get_yticklabels()
            )
            _, empty_ax = plt.subplots()
            render({method: result}, "SERRF", ax=empty_ax)
            assert not empty_ax.axison
        assert len(warnings) == 1
        assert "MetaNorm-rLOESS" in str(warnings[0])
        assert (
            plotter.plot_correction_candidate_dashboard(
                {method: result}, "SERRF"
            )
            is None
        )


def test_candidate_dashboard_does_not_substitute_oof_for_missing_full(
    candidate_dashboard,
):
    """Preserve missing Full values even when OOF predictions exist."""
    plotter, results, calls = candidate_dashboard()
    result = results["QC-SVR"]
    result["stage_qc_rsd"]["Inter-batch corrected"] = pd.Series(dtype=float)
    result["d_ratio_current_full"] = pd.Series([np.nan])
    dashboard = plotter.plot_correction_candidate_dashboard(results, "SERRF")
    position = dashboard.bricks_dict[RSD_PANEL].get_yticks()[2]
    for name in (RSD_PANEL, D_RATIO_PANEL):
        assert not np.isclose(calls[name]["positions"], position).any()
        assert any(
            text.get_text() == "N/A"
            and np.isclose(text.get_position()[1], position)
            for text in dashboard.bricks_dict[name].texts
        )
