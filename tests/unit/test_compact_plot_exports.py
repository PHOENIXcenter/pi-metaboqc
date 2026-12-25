"""Regress compact plotting APIs, export geometry and selected-method safety."""

import io
from pathlib import Path
from unittest.mock import patch

import matplotlib as mpl
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from pimqc import (
    DataNormalizer,
    FeatureMissingValueFilter,
    FeatureQualityFilter,
    MissingValueImputer,
    SignalCorrector,
)
from pimqc.core import MetaboDataset
from pimqc.plotting import plot_utils as pu
from pimqc.plotting.base import BasePlotter
from pimqc.plotting.correction import CorrectionPlotter
from pimqc.plotting.filtering import FilteringPlotter
from pimqc.plotting.imputation import ImputationPlotter
from pimqc.plotting.normalization import NormalizationPlotter
from pimqc.plotting.payloads import AssessmentPlotPayload, snapshot_dataset
from tests.runtime_fixtures import _minimal_dataset


@pytest.fixture(scope="module")
def article_audits():
    """Build small native stage results without executing the tutorial."""
    rng = np.random.default_rng(42)
    names = pd.Index([f"S{i}" for i in range(26)], name="Sample Name")
    features = pd.Index([f"F{i}" for i in range(30)], name="Metabolite")
    intensity = pd.DataFrame(
        rng.lognormal(5, 0.12, (30, 26)), index=features, columns=names
    )
    intensity.iloc[:, -2:] *= 0.02
    metadata = pd.DataFrame(
        {
            # Every Batch starts and ends with QC.  The final two samples in
            # each
            # sequence remain inside the QC envelope; the trailing Blanks are
            # legitimate boundary blanks and are passed through unchanged.
            "Sample Type": [
                "QC",
                "Sample",
                "QC",
                "Sample",
                "QC",
                "Sample",
                "QC",
                "Sample",
                "QC",
                "Sample",
                "Sample",
                "QC",
            ]
            * 2
            + ["Blank"] * 2,
            "Batch": ["B1"] * 12 + ["B2"] * 12 + ["B1", "B2"],
            "Inject Order": np.arange(1, 27),
            "Bio Group": ["G1"] * 12 + ["G2"] * 12 + [None, None],
        },
        index=names,
    )
    complete = MetaboDataset.from_tables(intensity, metadata)
    missing = intensity.copy()
    missing.iloc[:8, 3] = np.nan
    mv = FeatureMissingValueFilter(
        complete.with_intensity(missing)
    ).run_filter_features_by_missingness()
    quality = FeatureQualityFilter(
        mv.data, missingness_metadata=mv.audit.feature_tracking
    ).run_filter_features_by_quality()
    correction = SignalCorrector(
        mv.data,
        base_est="QC-RLSC",
        rlsc_min_qc=3,
        cv_folds=2,
        n_jobs=1,
    ).run_signal_correction()
    imputation = MissingValueImputer(
        mv.data, mar_method="Median"
    ).run_imputation()
    normalization = DataNormalizer(
        complete, norm_method="Auto", n_jobs=1
    ).run_normalization()
    return {
        "missingness": mv.audit,
        "quality": quality.audit,
        "correction": correction.audit,
        "imputation": imputation.audit,
        "normalization": normalization.audit,
    }


def build_article(name, audits):
    """Build a compact dashboard from the matching stage audit."""
    if name in {"missingness", "quality"}:
        plotter = FilteringPlotter(audits[name].plot_payload)
        builder = (
            plotter.plot_high_mv_filter_article_dashboard
            if name == "missingness"
            else plotter.plot_low_quality_filter_article_dashboard
        )
        return plotter, builder()
    if name == "correction":
        audit = audits[name]
        plotter = CorrectionPlotter(audit.plot_payload)
        return plotter, plotter.plot_correction_article_dashboard(
            audit.plot_payload.candidate_results, audit.selected_label
        )
    if name.startswith("imputation"):
        audit = audits["imputation"]
        plotter = ImputationPlotter(audit.plot_payload)
        builder = (
            plotter.plot_imputation_reconstruction_article_dashboard
            if name.endswith("reconstruction")
            else plotter.plot_imputation_preservation_article_dashboard
        )
        return plotter, builder(audit.candidate_results, audit.selected_method)
    plotter = NormalizationPlotter(audits["normalization"].plot_payload)
    return plotter, plotter.plot_normalization_article_dashboard()


@pytest.mark.parametrize(
    "name",
    [
        "missingness",
        "quality",
        "correction",
        "imputation_reconstruction",
        "imputation_preservation",
        "normalization",
    ],
)
def test_article_current_payload_and_export_width(
    name, article_audits, tmp_path
):
    """Preserve exported geometry and diagnostics for every compact builder."""
    plotter, dashboard = build_article(name, article_audits)
    assert dashboard is not None
    path = tmp_path / f"{name}.svg"
    plotter.save_and_show_pw(
        dashboard, file_path=str(path), save_format="svg", show_plot=False
    )
    svg = ET.parse(path).getroot()
    assert float(svg.attrib["width"].removesuffix("pt")) == pytest.approx(
        pu.ARTICLE_TARGET_WIDTH_IN * 72, abs=1e-5
    )
    assert plotter.resolve_dashboard_display_width(dashboard) == "60%"
    for ax in dashboard.bricks_dict.values():
        if ax.axison:
            for label in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
                assert label.get_fontsize() == pu.ARTICLE_AXIS_TICK_FONTSIZE
    if name == "correction":
        assert any("d_ratio" in key for key in dashboard.bricks_dict)
        assert any("sample_structure" in key for key in dashboard.bricks_dict)
    if name == "normalization":
        axes = dashboard.bricks_dict
        assert "article_normalization_component_scorecard" in axes
        diagnostics = [
            axes[key]
            for key in (
                "article_normalization_rle",
                "article_normalization_variance",
                "article_normalization_structure",
                "article_normalization_sample_structure",
            )
        ]
        np.testing.assert_allclose(
            [axis.get_position().y0 for axis in diagnostics],
            diagnostics[0].get_position().y0,
        )
        assert (
            axes["article_normalization_component_scorecard"].get_position().y0
            > diagnostics[0].get_position().y1
        )
    plt.close("all")


def test_article_width_adjustment_does_not_rescale_fonts():
    """Change panel geometry without rescaling the configured text artists."""
    import patchworklib as pw

    pw.clear()
    bricks = [
        pw.Brick(figsize=(2.3, 1.5), label=f"width_{i}") for i in range(3)
    ]
    artists = []
    for ax in bricks:
        artists.extend(
            [
                ax.set_title(
                    "Article title", fontsize=pu.ARTICLE_TITLE_FONTSIZE
                ),
                ax.set_xlabel(
                    "Intensity", fontsize=pu.ARTICLE_AXIS_LABEL_FONTSIZE
                ),
                ax.text(
                    0.3,
                    0.4,
                    "Median: 12.3",
                    fontsize=pu.ARTICLE_ANNOTATION_FONTSIZE,
                ),
            ]
        )
    before = [(t.get_fontsize(), t.get_fontfamily()) for t in artists]
    dashboard = BasePlotter._finalize_article_dashboard(
        bricks[0] | bricks[1] | bricks[2]
    )
    BasePlotter._save_patchwork(dashboard, io.BytesIO(), format="svg")
    assert before == [(t.get_fontsize(), t.get_fontfamily()) for t in artists]
    plt.close("all")


def test_article_missing_selected_imputer_does_not_plot_other_method(
    article_audits,
):
    """Return no plot when the selected method has no matching evidence."""
    audit = article_audits["imputation"]
    plotter = ImputationPlotter(audit.plot_payload)
    assert (
        plotter.plot_imputation_reconstruction_article_dashboard(
            audit.candidate_results, "BPCA"
        )
        is None
    )
    assert (
        plotter.plot_imputation_preservation_article_dashboard(
            audit.candidate_results, "BPCA"
        )
        is None
    )


def test_vector_save_keeps_svg_text_editable(tmp_path: Path) -> None:
    """Save SVG labels as text while restoring host rcParams afterwards."""
    from pimqc.plotting.assessment import AssessmentPlotter

    original_svg_fonttype = mpl.rcParams["svg.fonttype"]
    visualizer = AssessmentPlotter(
        AssessmentPlotPayload(snapshot_dataset(_minimal_dataset()), False)
    )
    figure, axis = plt.subplots()
    axis.set_title("Editable title")
    axis.set_xlabel("Selectable x label")
    axis.set_ylabel("Selectable y label")
    axis.plot([0.0, 1.0], [0.0, 1.0])
    output_path = tmp_path / "editable_vector.svg"

    visualizer.save_and_close_fig(
        figure,
        file_path=str(output_path),
        save_format="svg",
    )

    svg_text = output_path.read_text(encoding="utf-8")
    assert "<text" in svg_text
    assert "Editable title" in svg_text
    assert "Selectable x label" in svg_text
    assert "Selectable y label" in svg_text
    assert mpl.rcParams["svg.fonttype"] == original_svg_fonttype


def test_patchwork_save_keeps_svg_and_pdf_text_editable(tmp_path: Path) -> None:
    """Preserve text elements and Unicode maps in dashboard vector exports."""
    import patchworklib as pw

    from pimqc.plotting.assessment import AssessmentPlotter

    pw.clear()
    visualizer = AssessmentPlotter(
        AssessmentPlotPayload(snapshot_dataset(_minimal_dataset()), False)
    )
    brick = pw.Brick(figsize=(3.0, 2.0), label="editable_vector_brick")
    brick.set_title("Editable dashboard title")
    brick.set_xlabel("Selectable dashboard label")
    brick.plot([0.0, 1.0], [0.0, 1.0])
    output_base = tmp_path / "editable_dashboard"

    visualizer.save_and_show_pw(
        brick,
        file_path=str(output_base),
        show_plot=False,
        save_format=["svg", "pdf"],
    )

    svg_text = output_base.with_suffix(".svg").read_text(encoding="utf-8")
    pdf_bytes = output_base.with_suffix(".pdf").read_bytes()
    assert "<text" in svg_text
    assert "Editable dashboard title" in svg_text
    assert "Selectable dashboard label" in svg_text
    assert b"/Subtype /CIDFontType2" in pdf_bytes
    assert b"/ToUnicode" in pdf_bytes


def test_dashboard_display_width_follows_grid_shape() -> None:
    """Use 60/40/20% inline widths without changing export dimensions."""
    import patchworklib as pw

    def make_bricks(count: int) -> list[object]:
        return [
            pw.Brick(figsize=(2.0, 2.0), label=f"width_{count}_{index}")
            for index in range(count)
        ]

    pw.clear()
    single = make_bricks(1)[0]
    assert BasePlotter._dashboard_grid_shape(single) == (1, 1)
    assert (
        BasePlotter.resolve_dashboard_display_width(single)
        == pu.SINGLE_PANEL_DASHBOARD_DISPLAY_WIDTH
    )

    pw.clear()
    two_by_two_bricks = make_bricks(4)
    two_by_two = (two_by_two_bricks[0] | two_by_two_bricks[1]) / (
        two_by_two_bricks[2] | two_by_two_bricks[3]
    )
    assert BasePlotter._dashboard_grid_shape(two_by_two) == (2, 2)
    assert (
        BasePlotter.resolve_dashboard_display_width(two_by_two)
        == pu.TWO_BY_TWO_DASHBOARD_DISPLAY_WIDTH
    )

    pw.clear()
    three_columns = make_bricks(3)
    three_column_dashboard = (
        three_columns[0] | three_columns[1] | three_columns[2]
    )
    assert BasePlotter._dashboard_grid_shape(three_column_dashboard) == (1, 3)
    assert (
        BasePlotter.resolve_dashboard_display_width(three_column_dashboard)
        == pu.DEFAULT_DASHBOARD_DISPLAY_WIDTH
    )
    assert (
        BasePlotter.resolve_dashboard_display_width(two_by_two, width="75%")
        == "75%"
    )


def test_save_and_show_pw_passes_resolved_width_to_notebook_renderer() -> None:
    """Apply the grid policy at the actual Patchwork display boundary."""
    import patchworklib as pw
    from pimqc.plotting.assessment import AssessmentPlotter

    pw.clear()
    bricks = [
        pw.Brick(figsize=(2.0, 2.0), label=f"render_width_{index}")
        for index in range(4)
    ]
    dashboard = (bricks[0] | bricks[1]) / (bricks[2] | bricks[3])
    visualizer = AssessmentPlotter(
        AssessmentPlotPayload(snapshot_dataset(_minimal_dataset()), False)
    )

    with (
        patch("pimqc.plotting.base.is_jupyter", return_value=True),
        patch.object(visualizer, "_render_jupyter_display") as render,
    ):
        visualizer.save_and_show_pw(dashboard, file_path=None)

    assert render.call_args.kwargs["width"] == "40%"
