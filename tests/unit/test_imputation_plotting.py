"""Regression tests for imputation dashboard visualization geometry."""

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from pimqc.plotting import plot_utils as pu
from pimqc.plotting.base import BasePlotter
from pimqc.plotting.imputation import ImputationPlotter
from pimqc.statistics.metrics import _jsd_density_grid
from tests.plot_fixtures import (
    minimal_imputation_payload as _minimal_imputation_payload,
)


def test_fixed_imputation_dashboard_uses_three_panels_with_density_legend(
    monkeypatch,
) -> None:
    """Place the fixed-method density legend inside its diagnostic panel."""
    plotter = ImputationPlotter(_minimal_imputation_payload())
    density_kwargs = {}
    monkeypatch.setattr(plotter, "_plot_nrmse_scatter", lambda *a, **k: None)
    monkeypatch.setattr(
        plotter,
        "_plot_masked_distribution_fidelity",
        lambda *a, **kwargs: density_kwargs.update(kwargs),
    )

    dashboard = plotter.plot_imputation_method_dashboard(
        metrics={},
        true_vals=np.array([1.0, 2.0]),
        pred_vals=np.array([1.1, 1.9]),
        method_name="KNN",
    )

    assert dashboard is not None
    assert BasePlotter._dashboard_grid_shape(dashboard) == (1, 3)
    assert set(dashboard.bricks_dict) == {
        "method_nrmse_scatter",
        "method_masked_density",
        "method_sample_structure_preservation",
    }
    assert density_kwargs["show_legend"] is True
    expected_width = pu.DASHBOARD_TARGET_WIDTH_IN / 3.0
    for brick in dashboard.bricks_dict.values():
        assert np.isclose(brick.get_position().width, expected_width)
    plt.close("all")


def test_mask_support_panel_reports_abundance_specific_rates():
    """Display mask rates and eligible counts by role and abundance."""
    plotter = ImputationPlotter(_minimal_imputation_payload())
    figure, axis = plt.subplots()

    plotter._plot_mask_support_by_abundance(axis)

    assert (
        axis.get_xlabel().replace("–", "-")
        == "QC + actual-sample feature medians\nMasked / observed cells"
    )
    assert axis.get_ylabel() == "Observed cells withheld (%)"
    assert [label.get_text() for label in axis.get_xticklabels()] == [
        "≤Q25\n3/12",
        ">Q25\n9/18",
    ]
    assert [bar.get_height() for bar in axis.patches] == [25.0, 50.0]
    assert [annotation.get_text() for annotation in axis.texts] == [
        "25.00%",
        "50.00%",
    ]
    plt.close(figure)


def test_role_outcomes_dashboard_reports_original_missing_cells():
    """A no-benchmark run can report original QC and Subject gaps, including
    retained NA.
    """
    payload = replace(
        _minimal_imputation_payload(),
        missingness_routing={
            "by_role": {
                "QC": {
                    "reconstruction": 5,
                    "left_censored": 0,
                    "retained_na": 1,
                },
                "Subject": {
                    "reconstruction": 3,
                    "left_censored": 7,
                    "retained_na": 2,
                },
            }
        },
    )
    ax = ImputationPlotter(payload).plot_imputation_routing_dashboard()
    table = ax.tables[0]
    assert [table[1, col].get_text().get_text() for col in range(5)] == [
        "QC",
        "5",
        "0",
        "1",
        "6",
    ]
    assert [table[2, col].get_text().get_text() for col in range(5)] == [
        "Actual sample",
        "3",
        "7",
        "2",
        "12",
    ]
    plt.close("all")


def test_imputation_heatmap_and_contributions_match_controls_and_failures():
    """Align control and failure labels across contribution and heatmap
    panels.
    """
    components = {
        "reconstruction": 0.4,
        "distribution": 0.4,
        "sample_structure": 0.2,
    }
    payload = replace(
        _minimal_imputation_payload(),
        scorecard={
            "default_weights": components,
            "supported_components": list(components),
        },
    )
    plotter = ImputationPlotter(payload)
    results = {}
    for method in ("KNN", "LLS", "BPCA", "MEDIAN", "QRILC", "MINPROB"):
        result = {
            "Auto_Score": 0.5,
            "NRMSE_Total": 0.25,
            "Reconstruction_Score": 0.5,
            "Distribution_Preservation_Score": 0.5,
            "Sample_Structure_Score": 0.5,
        }
        if method in ("QRILC", "MINPROB"):
            result["benchmark_role"] = "control"
        if method == "BPCA":
            result["status"] = "failed"
        if method == "LLS":
            result["status"] = "unsupported_holdout"
        results[method] = (result, [], [])
    fig, (bars, heat) = plt.subplots(1, 2)
    try:
        plotter.plot_imputation_score_summary(results, "KNN", ax=bars)
        plotter.plot_imputation_component_scorecard(results, "KNN", ax=heat)
        labels = [tick.get_text() for tick in heat.get_yticklabels()]
        assert [tick.get_text() for tick in bars.get_yticklabels()] == labels
        assert {"MinProb (control)", "QRILC (control)", "* KNN"} <= set(labels)
        np.testing.assert_allclose(heat.images[0].get_array()[:-2], 0.5)
        assert sum(item.get_text() == "0.500" for item in heat.texts) == 12
        assert np.ma.getmaskarray(heat.images[0].get_array())[-2:].all()
        assert labels[-2:] == ["BPCA", "LLS"]
        assert {"0.10", "0.20", "0.500", "failed", "incomplete holdout"} <= {
            item.get_text() for item in bars.texts
        }
    finally:
        plt.close(fig)


def test_auto_imputation_dashboard_keeps_combined_legend(monkeypatch) -> None:
    """Keep AUTO density keys in its existing shared legend brick."""
    plotter = ImputationPlotter(_minimal_imputation_payload())
    density_kwargs = {}
    legend_calls = []
    monkeypatch.setattr(
        plotter,
        "plot_imputation_score_summary",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(
        plotter,
        "plot_imputation_component_scorecard",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(
        plotter,
        "plot_imputation_dashboard_legend",
        lambda *a, **kwargs: legend_calls.append(kwargs),
    )
    monkeypatch.setattr(plotter, "_plot_nrmse_scatter", lambda *a, **k: None)
    monkeypatch.setattr(
        plotter,
        "_plot_masked_distribution_fidelity",
        lambda *a, **kwargs: density_kwargs.update(kwargs),
    )
    values = np.array([1.0, 2.0])
    results = {
        "KNN": (
            {
                "Auto_Score": 0.9,
                "NRMSE_Total": 0.1,
                "Trustworthiness": 0.8,
                "Distance_Rank_Preservation": 0.6,
                "Distance_Scale_Preservation": 0.9,
            },
            values,
            values,
        )
    }

    dashboard = plotter.plot_imputation_auto_dashboard(
        results,
        selected_method="KNN",
    )

    assert dashboard is not None
    assert "imputation_dashboard_legend" in dashboard.bricks_dict
    assert len(legend_calls) == 1
    assert density_kwargs.get("show_legend", False) is False
    assert "imputation_mask_support" not in dashboard.bricks_dict
    holdout = dashboard.bricks_dict["imputation_sample_structure_preservation"]
    # Scores alone cannot reconstruct the held-out study-sample distances.
    assert not holdout.collections
    assert [text.get_text() for text in holdout.texts] == [
        "No sample distances available"
    ]
    assert "masked evaluation" in holdout.get_title()
    plt.close("all")


def test_masked_density_legend_uses_best_location() -> None:
    """Let Matplotlib select the least obstructed in-axes legend position."""
    plotter = ImputationPlotter(_minimal_imputation_payload())
    figure, axis = plt.subplots()

    plotter._plot_masked_distribution_fidelity(
        true_vals=np.array([8.0, 10.0, 12.0, 14.0]),
        pred_vals=np.array([8.2, 9.8, 11.5, 14.4]),
        metrics={
            "JSD_Total": 0.1,
            "Wasserstein_Normalized": 0.2,
            "Distribution_Preservation_Score": 0.93452,
        },
        ax=axis,
        show_legend=True,
        article_compact=True,
    )

    legend = axis.get_legend()
    assert legend is not None
    assert legend._loc == 0
    grid, known, predicted = _jsd_density_grid(
        np.array([8.0, 10.0, 12.0, 14.0]), np.array([8.2, 9.8, 11.5, 14.4])
    )
    np.testing.assert_array_equal(axis.lines[0].get_xdata(), grid)
    np.testing.assert_array_equal(axis.lines[0].get_ydata(), known)
    np.testing.assert_array_equal(axis.lines[1].get_ydata(), predicted)
    assert axis.get_xlabel() == r"$\log_{2}(1 + \mathrm{intensity})$"
    assert axis.texts[0].get_text().splitlines() == [
        "Jensen–Shannon distance: 0.100",
        "Normalized Wasserstein distance: 0.200",
        "Distribution fidelity score: 0.935",
    ]
    plt.close(figure)


def test_scorecard_cell_borders_do_not_cross_grouped_header() -> None:
    """Keep matrix column borders out of the semantic group-header row."""
    metric_values = {
        "KNN": (0.87, 0.96, 0.98, 0.96, 0.89),
        "LLS": (0.86, 0.96, 0.98, 0.95, 0.96),
    }
    results = {
        method: (
            {
                "JSD_Score": values[0],
                "Wasserstein_Score": values[1],
                "Trustworthiness": values[2],
                "Distance_Rank_Preservation": values[3],
                "Distance_Scale_Preservation": values[4],
                "Auto_Score": float(np.mean(values)),
            },
            np.array([]),
            np.array([]),
        )
        for method, values in metric_values.items()
    }

    figure, axis = plt.subplots()
    visualizer = object.__new__(ImputationPlotter)
    visualizer.runtime_font_fallbacks = visualizer.VECTOR_FONT_FALLBACKS
    visualizer.plot_imputation_preservation_scorecard(
        results,
        selected_method="KNN",
        ax=axis,
    )

    header_center = -0.86
    vertical_borders = []
    for line in axis.lines:
        x_data = np.asarray(line.get_xdata(), dtype=float)
        y_data = np.asarray(line.get_ydata(), dtype=float)
        if x_data.size == 2 and np.isclose(x_data[0], x_data[1]):
            vertical_borders.append(line)
            assert not (
                float(np.min(y_data)) <= header_center <= float(np.max(y_data))
            )

    assert len(vertical_borders) == 6
    assert [patch.get_width() for patch in axis.patches] == [2.0, 3.0]
    plt.close(figure)


def test_nrmse_scatter_feature_strata_without_point_cutoff_lines() -> None:
    """Describe the feature-median split without implying point-level limits."""
    true_values = np.array([8.0, 10.0, 12.0, 14.0])
    predicted_values = np.array([8.2, 9.8, 11.5, 14.4])
    metrics = {
        "NRMSE_Total": 0.10,
        "NRMSE_Low": 0.12,
        "NRMSE_High": 0.08,
        "Masked_QC_NRMSE": None,
        "Masked_QC_Count": 0,
        "Masked_Subject_NRMSE": 0.1,
        "Masked_Subject_Count": 4,
        "Threshold": 10.5,
        "Threshold_Quantile": 0.25,
    }
    figure, axis = plt.subplots()
    visualizer = object.__new__(ImputationPlotter)

    visualizer._plot_nrmse_scatter(
        true_vals=true_values,
        pred_vals=predicted_values,
        metrics=metrics,
        show_colorbar=False,
        ax=axis,
    )

    annotation_text = "\n".join(text.get_text() for text in axis.texts)
    assert annotation_text.splitlines() == ["NRMSE (total): 0.100"]
    assert len(axis.lines) == 1
    plt.close(figure)


def test_candidate_dashboard_renders_all_methods_and_partial_coverage(tmp_path):
    """Figure 1.6 keeps all six candidates and labels partial diagnostics."""
    plotter = ImputationPlotter(_minimal_imputation_payload())
    vals = np.array([1.0, 2.0, 3.0])
    results = {
        "KNN": (
            {"status": "ok", "Auto_Score": 0.9, "NRMSE_Total": 0.1},
            vals,
            vals,
        ),
        "LLS": (
            {
                "status": "unsupported_holdout",
                "masked_count": 3,
                "numerical_domain": {"target_count": 3, "predicted_count": 2},
            },
            vals,
            np.array([1.0, 2.0, np.nan]),
        ),
        "BPCA": (
            {"status": "ok", "Auto_Score": 0.8, "NRMSE_Total": 0.2},
            vals,
            vals * 1.1,
        ),
        "Median": (
            {"status": "ok", "Auto_Score": 0.7, "NRMSE_Total": 0.3},
            vals,
            vals * 0.9,
        ),
        "MinProb": (
            {"status": "not_assessed", "reason": "left-tail method"},
            np.array([]),
            np.array([]),
        ),
        "QRILC": (
            {"status": "failed", "reason": "no censoring support"},
            np.array([]),
            np.array([]),
        ),
    }
    dashboard = plotter.plot_imputation_nrmse_appendix_dashboard(
        results, selected_method="KNN"
    )
    assert dashboard is not None
    path = tmp_path / "Figure_1_6.svg"
    plotter.save_and_show_pw(dashboard, file_path=str(path), show_plot=False)
    svg = path.read_text(encoding="utf-8")
    for method in ("KNN", "LLS", "BPCA", "Median", "MinProb", "QRILC"):
        assert method in svg
    assert "Coverage: 2/3" in svg
    assert "unranked" in svg


def test_score_bars_use_run_weights_with_shared_component_support():
    """Use the recorded run weights and common support for contribution bars."""
    payload = replace(
        _minimal_imputation_payload(),
        scorecard={
            "default_weights": {
                "reconstruction": 1,
                "distribution": 2,
                "sample_structure": 8,
            },
            "supported_components": ["reconstruction", "distribution"],
        },
    )
    figure, axis = plt.subplots()
    try:
        metrics = {
            "Auto_Score": 0.2,
            "Reconstruction_Score": 0.6,
            "Distribution_Preservation_Score": None,
            "Sample_Structure_Score": 0.9,
            "benchmark_role": "control",
        }
        methods = {"MinProb": (metrics, np.array([1.0]), np.array([1.0]))}
        ImputationPlotter(payload).plot_imputation_score_summary(
            methods, "KNN", ax=axis
        )
        assert sum(
            patch.get_width() for patch in axis.patches
        ) == pytest.approx(0.2)
        assert axis.get_xlim() == pytest.approx((0, 0.28))
        assert "control" in axis.get_yticklabels()[0].get_text()
    finally:
        plt.close(figure)


def test_holdout_structure_panel_uses_saved_scoring_coordinates() -> None:
    """Older audits retain per-sample coordinates without a pair histogram."""
    plotter = ImputationPlotter(_minimal_imputation_payload())
    figure, axis = plt.subplots()
    diagnostics = {
        "samples": pd.DataFrame(
            {
                "scale_shift": [-0.2, 0.1, 0.3],
                "rank_rho": [0.8, 0.9, 0.95],
                "local_trust": [0.8, 0.9, 1.0],
            }
        ),
        "metrics": {
            "sample_structure_trustworthiness": 0.9,
            "sample_structure_rank_preservation": 0.85,
            "sample_structure_scale_preservation": 0.75,
        },
    }
    plotter._plot_holdout_sample_structure(
        {"holdout_sample_structure": diagnostics}, axis
    )
    np.testing.assert_allclose(
        axis.collections[0].get_offsets(),
        np.column_stack(
            (
                (np.exp2(diagnostics["samples"]["scale_shift"]) - 1) * 100,
                diagnostics["samples"]["rank_rho"],
            )
        ),
    )
    assert "masked evaluation" in axis.get_title()
    assert "sample distance (%)" in axis.get_xlabel()
    assert "distance ranks" in axis.get_ylabel()
    plt.close(figure)
