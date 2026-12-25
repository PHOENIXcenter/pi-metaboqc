"""User-facing frozen sensitivity artifacts preserve the production contract."""

from types import SimpleNamespace

import matplotlib.pyplot as plt
import pandas as pd
import patchworklib as pw
import pytest

from pimqc.statistics.sensitivity import build_scorecard
from pimqc.statistics.sensitivity_output import (
    export_weight_sensitivity,
    run_stage_weight_sensitivity,
)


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


def test_jupyter_export_emits_real_png_inline_and_only_persists_vectors(
    tmp_path, monkeypatch
):
    """Exercise the shared preview path without persisting a separate PNG."""
    from IPython.display import Image
    import IPython.display
    import pimqc.plotting.base as plot_base

    displayed = []
    monkeypatch.setattr(plot_base, "is_jupyter", lambda: True)
    monkeypatch.setattr(IPython.display, "display", displayed.append)
    payload = export_weight_sensitivity(
        _card(), tmp_path, resolution=2, show_plot=True
    )
    assert len(displayed) == 1
    assert isinstance(displayed[0], Image)
    assert displayed[0].format == "png"
    assert displayed[0].data.startswith(b"\x89PNG\r\n\x1a\n")
    assert displayed[0].width == "60%"
    assert list(tmp_path.glob("*.png")) == []
    assert payload["artifacts"]["dashboard_svg"].endswith(".svg")
    assert payload["artifacts"]["dashboard_pdf"].endswith(".pdf")


def test_repeated_weight_sweep_previews_saved_dashboard_without_recomputing(
    tmp_path, monkeypatch
):
    """Preview a saved dashboard when repeating an identical weight sweep."""
    from pimqc.plotting.base import BasePlotter

    previews = []
    monkeypatch.setattr(
        BasePlotter, "preview_saved_dashboard", staticmethod(previews.append)
    )
    result = SimpleNamespace(
        audit=SimpleNamespace(metrics={"selection": {"scorecard": _card()}})
    )
    result.weight_sensitivity = run_stage_weight_sensitivity(
        result,
        stage="correction",
        config={"step": 0.5},
        output_dir=tmp_path,
    )
    repeated = run_stage_weight_sensitivity(
        result,
        stage="correction",
        config={"step": 0.5},
        output_dir=tmp_path,
    )
    assert repeated is result.weight_sensitivity
    assert [str(path) for path in previews] == [
        repeated["artifacts"]["dashboard_svg"]
    ] * 2


def test_saved_svg_uses_notebook_width_and_skips_cli(tmp_path, monkeypatch):
    """Scale SVG previews for notebooks and suppress them in the terminal."""
    import IPython.display
    from pimqc.plotting import base

    previews = []
    monkeypatch.setattr(IPython.display, "display", previews.append)
    source = tmp_path / "dashboard.svg"
    monkeypatch.setattr(base, "is_jupyter", lambda: False)
    base.BasePlotter.preview_saved_dashboard(source)
    assert not previews
    source.write_text(
        '<svg width="70pt" height="35pt" viewBox="0 0 70 35"/>',
        encoding="utf-8",
    )
    monkeypatch.setattr(base, "is_jupyter", lambda: True)
    base.BasePlotter.preview_saved_dashboard(
        source, display_format="svg", width="40%"
    )
    assert len(previews) == 1
    assert "width:40%" in previews[0].data
    assert '<svg width="100%" height="auto"' in previews[0].data


def test_correction_styles_export_solid_swatches_without_tiling_patterns(
    tmp_path,
):
    """Retain distinct vector colors without patterned PDF or SVG resources."""
    import xml.etree.ElementTree as ET

    methods = [
        "SERRF",
        "RUV-III",
        "QC-RUV",
        "WaveICA 2.0",
        "QC-RLSC",
        "MetaNorm-rLOESS",
        "QC-SVR",
        "QC-RSC",
    ]
    weights = {
        "qc_performance": 1,
        "heldout_qc_gain": 1,
        "oof_consistency": 1,
        "sample_structure": 1,
    }
    frame = pd.DataFrame(
        [
            {"method": method, **dict.fromkeys(weights, 0.5)}
            for method in methods
        ]
    )
    card = build_scorecard(
        frame, stage="correction", profile="oof_scored", weights=weights
    )
    payload = export_weight_sensitivity(card, tmp_path, resolution=2)
    svg = ET.parse(payload["artifacts"]["dashboard_svg"])
    namespace = {"svg": "http://www.w3.org/2000/svg"}
    assert not svg.findall(".//svg:pattern", namespace)
    from pimqc.plotting.sensitivity import _method_styles

    serialized = ET.tostring(svg.getroot(), encoding="unicode").lower()
    assert all(
        style["color"] in serialized
        for style in _method_styles(methods).values()
    )
    from pathlib import Path

    assert (
        b"/PatternType"
        not in Path(payload["artifacts"]["dashboard_pdf"]).read_bytes()
    )
    labels = [
        (node.text or "").replace("\u2013", "-")
        for node in svg.findall(".//svg:text", namespace)
    ]
    assert all(method in labels for method in methods)


def test_vector_alpha_flattening_keeps_half_alpha_fill_appearance():
    """Opaque Illustrator-safe export equals alpha=0.5 on a white canvas."""
    import numpy as np
    from matplotlib.patches import Rectangle
    from pimqc.plotting.base import BasePlotter

    figure, axis = plt.subplots()
    artist = Rectangle((0, 0), 1, 1, facecolor=(0.1, 0.3, 0.6, 0.5))
    axis.add_patch(artist)
    try:
        expected_rgb = np.asarray(artist.get_facecolor())[:3] * 0.5 + 0.5
        BasePlotter()._prepare_figure_for_vector_export(figure)
        result = np.asarray(artist.get_facecolor())
        assert result[3] == 1.0
        assert result[:3] == pytest.approx(expected_rgb, abs=1 / 255)
    finally:
        plt.close("all")
