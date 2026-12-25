"""User-facing frozen sensitivity artifacts preserve the production contract."""

import json

import matplotlib.pyplot as plt
import pandas as pd
import patchworklib as pw
import pytest

from pimqc.statistics.sensitivity import build_scorecard, reweight_scorecard
from pimqc.statistics.sensitivity_output import (
    export_weight_sensitivity,
)
from pimqc.plotting.sensitivity import plot_weight_sensitivity_dashboard


@pytest.fixture(autouse=True)
def _isolated_patchwork_canvas():
    """Patchwork has a shared canvas; keep figure-only tests independent."""
    pw.clear()
    yield
    pw.clear()
    plt.close("all")


def _card(four=False, supported=None, eligible=None):
    """Replay historical three-axis cards and current four-axis OOF cards."""
    weights = {"technical_precision": 4, "d_ratio": 4, "sample_structure": 3}
    if four:
        weights["oof_consistency"] = 3
    frame = pd.DataFrame(
        [
            {
                "method": "A",
                "technical_precision": 0.9,
                "d_ratio": 0.4,
                "sample_structure": 0.6,
                "oof_consistency": 0.3,
            },
            {
                "method": "B",
                "technical_precision": 0.5,
                "d_ratio": 0.8,
                "sample_structure": 0.5,
                "oof_consistency": 0.9,
            },
            {
                "method": "failed",
                "technical_precision": 1,
                "d_ratio": None,
                "sample_structure": 1,
                "oof_consistency": None,
            },
        ]
    )
    if four:
        names = {
            "technical_precision": "qc_performance",
            "d_ratio": "heldout_qc_gain",
        }
        frame = frame.rename(columns=names)
        weights = {names.get(k, k): v for k, v in weights.items()}
    return build_scorecard(
        frame,
        stage="correction",
        profile="oof_scored" if four else "full_fallback",
        weights=weights,
        supported_components=supported,
        eligible_mask=eligible or [True, True, False],
    )


def test_one_step_drives_full_grid_paths_and_relative_slice_spacing():
    """Use one grid step for simplex and path counts and rescale slice
    coordinates.
    """
    card = _card(four=True)
    result = export_weight_sensitivity(card, step=0.25)
    assert result["step"] == 0.25
    assert result["resolution"] == 4
    assert result["analysis"]["point_count"] == 35
    assert result["one_weight_paths"]["resolution"] == 5
    assert all(
        len(path["points"]) == 5 for path in result["one_weight_paths"]["paths"]
    )
    assert all(
        item["analysis"]["point_count"] == 15 for item in result["slices"]
    )
    configured = result["slices"][1]
    assert configured["free_weight_step"] == pytest.approx((1 - 3 / 14) / 4)
    # Exact default remains a separate anchor even when absent from the lattice.
    assert result["analysis"]["baseline"] == reweight_scorecard(card)


def test_two_component_fallback_uses_a_weight_path_dashboard():
    """Full-only correction fallback is shown as a one-dimensional weight
    path.
    """
    card = build_scorecard(
        pd.DataFrame(
            [
                {"method": "A", "qc_performance": 0.8, "sample_structure": 0.6},
                {"method": "B", "qc_performance": 0.5, "sample_structure": 0.9},
            ]
        ),
        stage="correction",
        profile="full_fallback",
        weights={"qc_performance": 1, "sample_structure": 1},
        supported_components=["qc_performance", "sample_structure"],
    )
    payload = export_weight_sensitivity(card, step=0.5)
    assert payload["dashboard_layout"] == "two_component_weight_line"
    assert payload["analysis"]["point_count"] == 3
    assert len(payload["one_weight_paths"]["paths"]) == 2
    dashboard = plot_weight_sensitivity_dashboard(payload)
    try:
        panels = dashboard._pimqc_sensitivity_panels
        assert len(panels["simplex"]) == 1
        assert panels["simplex"][0].get_label().endswith("simplex_0")
        assert panels["simplex"][0].patches
        assert len(panels["strips"]) == 2
    finally:
        plt.close("all")


def test_four_components_use_actual_configured_baseline_and_separate_slices():
    """Evaluate the actual baseline and retain independent fixed-weight
    slices.
    """
    card = _card(four=True)
    card["weight_provenance"]["raw_ratios"] = {
        "qc_performance": 2,
        "heldout_qc_gain": 3,
        "sample_structure": 4,
        "oof_consistency": 1,
    }
    result = export_weight_sensitivity(card, resolution=2)
    assert result["analysis"]["point_count"] == 10
    # Four-component slices are grouped by sample-structure preservation,
    # whose configured ratio is 4/(2+3+4+1)=0.4; OOF is not the slice axis.
    assert [item["fixed_value"] for item in result["slices"]] == pytest.approx(
        [0, 0.4, 0.5]
    )
    assert [item["contains_baseline"] for item in result["slices"]] == [
        False,
        True,
        False,
    ]
    assert all(
        item["analysis"]["point_count"] == 6 for item in result["slices"]
    )
    assert result["dashboard_layout"] == "four_component_slices"
    assert result["full_simplex"] == result["analysis"]
    assert result["configured_slice"]["fixed_weights"] == {
        "sample_structure": 0.4
    }
    assert len(result["coverage"]["slices"]) == len(result["slices"])
    assert result["one_weight_paths"]["paths"]
    assert result["artifacts"] == {}
    json.dumps(result, allow_nan=False)


def test_four_component_dashboard_records_slice_local_denominators(tmp_path):
    """Report grid point denominators for each four-component slice."""
    result = export_weight_sensitivity(_card(four=True), tmp_path, resolution=2)
    assert result["dashboard_layout"] == "four_component_slices"
    assert result["full_simplex"]["scored_point_count"] == 10
    assert len(result["slices"]) == 3
    assert len(result["coverage"]["slices"]) == 3
    assert all(
        item["scored_point_count"] == 6 for item in result["coverage"]["slices"]
    )
    svg = (tmp_path / "Correction_Weight_Sensitivity_Dashboard.svg").read_text(
        encoding="utf-8"
    )
    assert "Profile:" not in svg
    assert "not probabilities or confidence intervals" not in svg
    # Interpretation stays in the evidence payload, not a crowded figure footer.
    assert "not a probability" in result["frequency_interpretation"]


def test_dashboard_distinguishes_three_and_four_components():
    """Check ternary panels and winner strips for both dashboard layouts."""
    three = export_weight_sensitivity(_card(), resolution=2)
    four = export_weight_sensitivity(_card(four=True), resolution=2)
    dashboard_three = plot_weight_sensitivity_dashboard(three)
    dashboard_four = plot_weight_sensitivity_dashboard(four)
    try:
        assert isinstance(dashboard_three, pw.Bricks)
        assert isinstance(dashboard_four, pw.Bricks)
        for dashboard, payload, count in (
            (dashboard_three, three, 1),
            (dashboard_four, four, len(four["slices"])),
        ):
            panels = dashboard._pimqc_sensitivity_panels
            assert len(panels["simplex"]) == count
            expected_rank_columns = len(
                {
                    candidate["rank"]
                    for point in payload["analysis"]["points"]
                    for candidate in point["candidates"]
                    if candidate["rank"] is not None
                }
            )
            assert len(panels["rank_frequency"].images) == expected_rank_columns
            assert len(panels["strips"]) == (3 if count == 1 else 4)
            assert all(
                len(ax.patches) > 0
                or any(
                    text.get_text() == "No evaluated path" for text in ax.texts
                )
                for ax in panels["strips"]
            )
            assert all(ax.get_ylabel() == "" for ax in panels["strips"])
            assert sum(bool(ax.get_xlabel()) for ax in panels["strips"]) == 1
            strips = panels["strips"]
            positions = [ax.get_position() for ax in strips]
            assert all(
                upper.y0 > lower.y1
                for upper, lower in zip(positions, positions[1:])
            )
            paths = sorted(
                payload["one_weight_paths"]["paths"],
                key=lambda p: p["component"] == "sample_structure",
            )
            for ax, path in zip(strips, paths):
                assert ax.get_position().x0 == pytest.approx(positions[0].x0)
                assert ax.get_position().x1 == pytest.approx(positions[0].x1)
                assert ax.get_shared_x_axes().joined(strips[0], ax)
                assert ax.collections[0].get_offsets()[0, 0] == pytest.approx(
                    path["configured_weight"]
                )
                assert ax.collections[0].get_offsets()[0, 1] > max(
                    p.get_y() + p.get_height() for p in ax.patches
                )
                intervals = [
                    r
                    for r in path["continuous_intervals"]
                    if r["start"] < r["end"]
                ]
                assert [p.get_x() for p in ax.patches] == pytest.approx(
                    [r["start"] for r in intervals]
                )
                assert [
                    p.get_x() + p.get_width() for p in ax.patches
                ] == pytest.approx([r["end"] for r in intervals])
    finally:
        plt.close("all")


def test_publication_styles_distinguish_candidates_in_any_order():
    """Keep candidate styles distinct and independent of the supplied method
    order.
    """
    from pimqc.plotting.sensitivity import METHOD_PALETTE, _method_styles
    from pimqc.processing.correction.methods import CORRECTION_METHODS

    methods = [spec.key for spec in CORRECTION_METHODS if spec.key != "AUTO"]
    assert set(methods) <= METHOD_PALETTE.keys()
    styles = _method_styles(methods)
    assert styles == _method_styles(list(reversed(methods)))
    assert len({style["facecolor"] for style in styles.values()}) == len(
        methods
    )
    assert len({style["marker"] for style in styles.values()}) == len(methods)
    assert all(
        style["alpha"] == 1 and style["facecolor"] == style["color"]
        for style in styles.values()
    )
    assert (
        styles["TIGER"]["edgecolor"]
        == styles["QC-RLSC"]["edgecolor"]
        == "black"
    )


def test_custom_methods_use_free_styles_before_reusing_colors():
    """A custom candidate must not take a known method's color or marker."""
    from pimqc.plotting.sensitivity import _method_styles

    methods = ["SERRF", "Unregistered", "QC-RSC"]
    styles = _method_styles(methods)
    assert styles == _method_styles(methods[::-1])
    assert len({s["color"] for s in styles.values()}) == len(methods)
    assert len({s["marker"] for s in styles.values()}) == len(methods)


@pytest.mark.parametrize("scores", [False, True])
def test_serrf_and_qc_rsc_have_distinct_rendered_keys(scores):
    """Compare the actual legend markers in both dashboard and curve modes."""
    from matplotlib.markers import MarkerStyle
    import numpy as np

    from pimqc.plotting.sensitivity import _legend, _method_styles

    methods = ["SERRF", "QC-RSC"]
    styles = _method_styles(methods)
    figure, axis = plt.subplots()
    try:
        _legend(axis, methods, styles, scores=scores)
        serrf, qc_rsc, configured = axis.get_legend().get_lines()
        assert serrf.get_color() != qc_rsc.get_color()
        assert serrf.get_marker() != qc_rsc.get_marker()
        assert configured.get_marker() == "*"
        for method, handle in zip(methods, (serrf, qc_rsc)):
            assert handle.get_color() == styles[method]["color"]
            actual = MarkerStyle(handle.get_marker()).get_path()
            expected = MarkerStyle(styles[method]["marker"]).get_path()
            np.testing.assert_array_equal(actual.vertices, expected.vertices)
            np.testing.assert_array_equal(actual.codes, expected.codes)
    finally:
        plt.close(figure)


def test_primary_dashboard_uses_shared_auto_width_and_explicit_method_legend():
    """Check the publication width and visible method key on the primary
    dashboard.
    """
    from pimqc.plotting import plot_utils as pu

    payload = export_weight_sensitivity(_card(four=True), resolution=2)
    dashboard = plot_weight_sensitivity_dashboard(payload)
    try:
        assert (
            0
            < dashboard._pimqc_article_width_in
            <= pu.ACS_DOUBLE_COLUMN_WIDTH_IN
        )
        assert (
            dashboard._pimqc_sensitivity_panels["legend"]
            .get_legend()
            .get_texts()
        )
    finally:
        plt.close("all")


def test_full_grid_rank_heatmap_and_paths_use_exact_frozen_scores(tmp_path):
    """Compare displayed ranks and path scores with the frozen scorecard."""
    import numpy as np
    from pimqc.plotting.sensitivity import plot_weight_sensitivity_paths

    payload = export_weight_sensitivity(
        _card(four=True), tmp_path, resolution=2
    )
    dashboard = plot_weight_sensitivity_dashboard(payload)
    heat = dashboard._pimqc_sensitivity_panels["rank_frequency"]
    assert [label.get_text() for label in heat.get_yticklabels()] == [
        "A",
        "B",
        "failed",
    ]
    rows = pd.read_csv(payload["artifacts"]["rank_frequency"])
    assert set(rows.scored_point_count) == {10}
    assert rows.loc[~rows.eligible, "fraction"].isna().all()
    for method in ("A", "B"):
        ranked = rows.loc[rows.method.eq(method)].sort_values("rank")
        assert ranked["count"].sum() == 10
        wins = next(
            row["win_fraction"]
            for row in payload["analysis"]["candidate_summary"]
            if row["method"] == method
        )
        assert ranked.iloc[0]["fraction"] == pytest.approx(wins)
    assert np.ma.getmaskarray(heat.images[0].get_array())[-1].all()
    paths = pd.read_csv(payload["artifacts"]["paths"])
    endpoint = paths.loc[
        paths.component.eq("heldout_qc_gain") & paths.weight.eq(1)
    ].iloc[0]
    assert endpoint.score_A == pytest.approx(0.4)
    assert endpoint.score_B == pytest.approx(0.8)
    assert "score_failed" not in paths
    curves = plot_weight_sensitivity_paths(payload)
    axis = next(
        ax
        for ax in curves._pimqc_sensitivity_panels["axes"]
        if ax.get_title(loc="left") == "Held-out QC gain"
    )
    table = paths.loc[paths.component.eq("heldout_qc_gain")]
    assert {line.get_label() for line in axis.lines} == {"A", "B"}
    for line in axis.lines:
        np.testing.assert_allclose(line.get_xdata(), table.weight)
        np.testing.assert_allclose(
            line.get_ydata(), table[f"score_{line.get_label()}"]
        )
    baseline = payload["analysis"]["baseline"]
    score = next(
        row["score"] for row in baseline["candidates"] if row["selected"]
    )
    np.testing.assert_allclose(
        axis.collections[0].get_offsets()[0],
        [baseline["effective_weights"]["heldout_qc_gain"], score],
    )


def test_ternary_winner_regions_are_polygon_fills_not_grid_point_clouds():
    """Render each ternary winner region as a filled polygon."""
    from matplotlib.patches import Polygon

    payload = export_weight_sensitivity(_card(), resolution=3)
    dashboard = plot_weight_sensitivity_dashboard(payload)
    axis = dashboard._pimqc_sensitivity_panels["simplex"][0]
    assert any(
        isinstance(patch, Polygon) and patch.get_fill()
        for patch in axis.patches
    )
    # Only the configured point may be shown as scatter, not every grid point.
    assert (
        sum(len(collection.get_offsets()) for collection in axis.collections)
        <= 1
    )


def test_two_supported_components_are_a_line_and_one_is_not_evaluated():
    """Scan the two-component line and report insufficient axes for one
    component.
    """
    result = export_weight_sensitivity(
        _card(supported=["technical_precision", "d_ratio"]), resolution=2
    )
    assert result["analysis"]["point_count"] == 3
    dashboard = plot_weight_sensitivity_dashboard(result)
    assert (
        "QC-RSD weight"
        == dashboard._pimqc_sensitivity_panels["simplex"][0].get_xlabel()
    )
    plt.close("all")
    result = export_weight_sensitivity(
        _card(supported=["technical_precision"]), resolution=2
    )
    assert result["status"] == "not_evaluated"
    assert result["reason"] == "fewer_than_two_supported_components"
    assert result["scorecard"] is not None


@pytest.mark.parametrize(
    "support,eligible,reason",
    [
        ([], [True, True, False], "no_input_supported_components"),
        (None, [True, False, False], "fewer_than_two_eligible_candidates"),
    ],
)
def test_insufficient_evidence_never_creates_winner_frequency(
    support, eligible, reason
):
    """Leave win frequencies undefined when the grid has no evaluable points."""
    result = export_weight_sensitivity(
        _card(supported=support, eligible=eligible), resolution=2
    )
    assert result["reason"] == reason
    assert result["analysis"]["point_count"] == 0
    assert all(
        row["win_fraction"] is None
        for row in result["analysis"]["candidate_summary"]
    )
