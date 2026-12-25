"""Publication-style, stage-level dashboards for frozen AUTO weight sensitivity.

Three components use one simplex; four components use sample-structure slices.
Each stage shows full-grid rank frequencies and one-weight winner strips.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import count
from textwrap import fill
from typing import Any

from matplotlib.lines import Line2D
from matplotlib.path import Path as MarkerPath
from matplotlib.patches import Polygon, Rectangle
import numpy as np
import pandas as pd

from ..statistics.sensitivity_output import (
    full_grid_rank_frequency,
    scored_weight_paths,
)
from .components import MetricScorecardRenderer, ScorecardMetricSpec

from . import plot_utils as pu
from .base import BasePlotter
from .theme import plot_style
from .sensitivity_regions import ternary_winner_regions

_DASHBOARD_IDS = count()
_PANEL_TITLE_SIZE = 5.5

_LABELS = {
    "qc_performance": "QC performance",
    "heldout_qc_gain": "Held-out QC gain",
    "technical_precision": "QC-RSD",
    "d_ratio": "D-ratio",
    "sample_structure": "Sample structure preservation",
    "oof_consistency": "OOF consistency",
    "reconstruction": "Reconstruction",
    "distribution": "Distribution",
    "rle_alignment_change_score": "RLE alignment",
    "variance_stabilization_score": "Variance stabilization",
    "qc_structure_change_score": "QC structure",
    "sample_structure_score": "Sample structure preservation",
}

# Opaque sRGB fills are identical in the plot and the key. Native vector
# markers provide a second identifier in grayscale without PDF tiling patterns.
_HOURGLASS = MarkerPath(
    [(-1, 1), (1, 1), (0.16, 0), (1, -1), (-1, -1), (-0.16, 0), (-1, 1)],
    closed=True,
)
_STYLE_SPECS = (
    ("#2176a8", "o"),
    ("#6c7379", "s"),
    ("#94bdd6", "^"),
    ("#b1b3b5", "D"),
    ("#244762", "v"),
    ("#66929d", "P"),
    ("#dbe9f0", "X"),
    ("#41464b", "p"),
    ("#476e7c", "h"),
    ("#d1d4d5", "<"),
    ("#7493af", ">"),
    ("#b6cddd", "8"),
    ("#127b75", _HOURGLASS),
)

# Stable identities, independent of AUTO list order or which methods win.
_STYLE_INDEX = {
    "SERRF": 0,
    "RUV-III": 1,
    "QC-RUV": 2,
    "WaveICA 2.0": 3,
    "QC-RLSC": 4,
    "MetaNorm-rLOESS": 5,
    "QC-SVR": 6,
    "QC-RFSC": 7,
    "MetaNorm-tGAM": 8,
    "MetaNorm-rGAM": 9,
    "TIGER": 10,
    "Cubic spline correction": 11,
    "QC-RSC": 12,
    "KNN": 0,
    "LLS": 1,
    "MinProb": 2,
    "QRILC": 3,
    "Median": 4,
    "BPCA": 5,
    "RF": 6,
    "PQN": 0,
    "TIC": 1,
    "Quantile": 2,
    "VSN": 3,
    "MDFC": 5,
    "Robust Log2": 6,
}
_DISPLAY_NAMES = {
    "MINPROB": "MinProb",
    "MEDIAN": "Median",
    "QUANTILE": "Quantile",
    "ROBUST_LOG_ONLY": "Robust Log2",
    "WaveICA": "WaveICA 2.0",
}
METHOD_PALETTE = {
    name: _STYLE_SPECS[index][0] for name, index in _STYLE_INDEX.items()
}
METHOD_ALPHA = {name: 1.0 for name in _STYLE_INDEX}


def _label(name: str) -> str:
    return _LABELS.get(name, name.replace("_", " "))


def _display_name(name: object) -> str:
    return _DISPLAY_NAMES.get(str(name), str(name))


def _methods(payload: Mapping[str, Any]) -> list[str]:
    return [
        str(row["method"])
        for row in (payload.get("analysis") or {}).get("candidate_summary", [])
    ]


def _method_styles(methods: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Reserve registered styles before assigning any custom method."""
    resolved = {name: _display_name(name) for name in methods}
    known = {
        name: _STYLE_INDEX[label]
        for name, label in resolved.items()
        if label in _STYLE_INDEX
    }
    used = set(known.values())
    n = len(_STYLE_SPECS)
    available = [i for i in range(n) if i not in used]
    specs = {name: _STYLE_SPECS[i] for name, i in known.items()}
    for offset, name in enumerate(sorted(resolved.keys() - known.keys())):
        if offset < len(available):
            specs[name] = _STYLE_SPECS[available[offset]]
        else:
            # All fills are in use. Pair them with a different marker.
            shift, i = divmod(offset - len(available), n)
            specs[name] = (
                _STYLE_SPECS[i][0],
                _STYLE_SPECS[(i + shift + 1) % n][1],
            )
    styles = {}
    for name in methods:
        colour, marker = specs[name]
        styles[name] = {
            "color": colour,
            "alpha": 1.0,
            "facecolor": colour,
            "marker": marker,
            "edgecolor": "black" if name in {"TIGER", "QC-RLSC"} else "0.25",
        }
    return styles


def _method_colors(payload: Mapping[str, Any]) -> dict[str, str]:
    """Keep the colour helper available to callers inspecting saved styles."""
    return {
        name: style["color"]
        for name, style in _method_styles(_methods(payload)).items()
    }


def _style_axis(ax, title: str) -> None:
    ax.set_title(
        title, loc="left", fontsize=_PANEL_TITLE_SIZE, fontweight="bold", pad=5
    )
    ax.tick_params(labelsize=pu.DEFAULT_AXIS_TICK_FONTSIZE, length=2)
    ax.spines[["right", "top"]].set_visible(False)
    for spine in ax.spines.values():
        spine.set_linewidth(pu.DEFAULT_AXIS_LINEWIDTH)


def _ternary_xy(values: Sequence[float]) -> tuple[float, float]:
    vertices = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])
    arr = np.asarray(values, dtype=float)
    if arr.sum() <= 0:
        return float("nan"), float("nan")
    return tuple((arr / arr.sum()) @ vertices)


def _simplex(
    ax,
    analysis: Mapping[str, Any],
    styles,
    *,
    scorecard,
    title: str,
    one_weight_paths: Mapping[str, Any] | None = None,
    mark_baseline: bool = True,
    fraction_text: str | None = None,
) -> None:
    fixed = analysis.get("fixed_weights") or {}
    free = [
        key
        for key in analysis.get("supported_components", [])
        if key not in fixed
    ]
    _style_axis(ax, title)
    if fixed and np.isclose(sum(fixed.values()), 1):
        winner = next(
            (point.get("winner") for point in analysis.get("points", [])), None
        )
        ax.text(
            0.5,
            0.5,
            f"All weight on fixed component\nWinner: {_display_name(winner)}",
            ha="center",
            va="center",
            fontsize=6,
            transform=ax.transAxes,
        )
        ax.axis("off")
        return
    if len(free) == 3:
        vertices = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])
        for region in ternary_winner_regions(scorecard, fixed_weights=fixed):
            style = styles[region["method"]]
            patch = Polygon(
                region["vertices"],
                closed=True,
                facecolor=style["facecolor"],
                edgecolor=style["edgecolor"],
                linewidth=0.35,
                zorder=2,
            )
            patch.set_gid(f"winner-region-{region['method']}")
            ax.add_patch(patch)
            corners = np.asarray(region["vertices"])
            if region["area"] >= 0.025:
                _winner_symbol(ax, *corners.mean(axis=0), style)
        ax.plot(
            *np.vstack([vertices, vertices[0]]).T,
            color="black",
            linewidth=0.5,
            zorder=3,
        )
        for part in (0.2, 0.4, 0.6, 0.8):
            for vertex in range(3):
                others = [i for i in range(3) if i != vertex]
                a = vertices[vertex] * part + vertices[others[0]] * (1 - part)
                b = vertices[vertex] * part + vertices[others[1]] * (1 - part)
                ax.plot(
                    *np.vstack([a, b]).T, color="0.88", linewidth=0.22, zorder=3
                )
        if mark_baseline:
            values = [
                analysis.get("baseline", {})
                .get("effective_weights", {})
                .get(key, 0.0)
                for key in free
            ]
            xy = _ternary_xy(values)
            if np.isfinite(xy).all():
                ax.scatter(
                    *xy,
                    marker="*",
                    s=68,
                    facecolor="white",
                    edgecolor="black",
                    linewidth=0.65,
                    zorder=5,
                )
        labels = [fill(_label(key), 18) for key in free]
        ax.text(0.06, -0.10, labels[0], ha="center", va="top", fontsize=5.5)
        ax.text(0.94, -0.10, labels[1], ha="center", va="top", fontsize=5.5)
        ax.text(0.5, 0.925, labels[2], ha="center", va="bottom", fontsize=5.5)
        for component, other, offset in (
            (0, 1, np.array([0.0, -0.055])),
            (1, 2, np.array([0.055, 0.012])),
            (2, 0, np.array([-0.055, 0.012])),
        ):
            for value in (0.2, 0.4, 0.6, 0.8):
                position = (
                    value * vertices[component] + (1 - value) * vertices[other]
                )
                ax.text(
                    *(position + offset),
                    f"{value:.1f}",
                    ha="center",
                    va="center",
                    fontsize=4,
                )
        if fraction_text:
            ax.text(
                0.5, -0.25, fraction_text, ha="center", va="top", fontsize=5
            )
        ax.set(xlim=(-0.10, 1.10), ylim=(-0.30, 1.02), aspect="auto")
        ax.set_axis_off()
    elif len(free) == 2:
        path = next(
            (
                item
                for item in (one_weight_paths or {}).get("paths", [])
                if item.get("component") == free[0]
            ),
            None,
        )
        if path is not None:
            _path_strip(ax, path, styles)
        else:
            ax.text(
                0.5,
                0.5,
                "No evaluated weight path",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=6,
            )
        ax.set(
            xlim=(0, 1),
            xticks=[0, 0.25, 0.5, 0.75, 1],
            yticks=[],
            xlabel=f"{_label(free[0])} weight",
        )
        ax.xaxis.label.set_size(7)
    else:
        ax.text(
            0.5,
            0.5,
            "No ternary slice for this support profile",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=6,
        )
        ax.set_axis_off()


def _rank_heatmap(ax, payload):
    """Display rank frequencies using the complete scored simplex."""
    records = pd.DataFrame(full_grid_rank_frequency(payload))
    matrix = records.pivot(
        index="method", columns="rank", values="fraction"
    ).reindex(_methods(payload))
    matrix["label"] = [_display_name(method) for method in matrix.index]
    specs = [
        ScorecardMetricSpec(rank, str(rank), formatter=lambda x: f"{x:.1%}")
        for rank in sorted(records["rank"].unique())
    ]
    MetricScorecardRenderer(specs).render(ax, matrix)
    ax.set_xlabel("Rank", fontsize=6)
    n = payload["analysis"]["scored_point_count"]
    _style_axis(ax, f"Full-grid rank frequencies (n={n:,})")


def _path_strip(ax, item, styles):
    """Draw continuous winner regions and label their actual score crossings."""
    intervals = item.get("continuous_intervals", [])
    if intervals:
        for interval in intervals:
            method, start, end = (
                interval["winner"],
                interval["start"],
                interval["end"],
            )
            style = styles[method]
            if end == start:
                _winner_symbol(ax, start, 0.26, style)
            else:
                ax.add_patch(
                    Rectangle(
                        (start, 0.10),
                        end - start,
                        0.32,
                        facecolor=style["facecolor"],
                        edgecolor=style["edgecolor"],
                        linewidth=0.4,
                        label=_display_name(method),
                    )
                )
                if end - start >= 0.12:
                    _winner_symbol(ax, (start + end) / 2, 0.26, style)
        switches = [region["start"] for region in intervals[1:]]
        if switches:
            # Keep adjacent labels apart while their leaders end on the exact
            # boundaries.
            spacing = min(0.09, 0.90 / len(switches))
            centers = np.clip(switches, 0.045, 0.955)
            for i in range(1, len(centers)):
                centers[i] = max(centers[i], centers[i - 1] + spacing)
            centers[-1] = min(0.955, centers[-1])
            for i in range(len(centers) - 2, -1, -1):
                centers[i] = min(centers[i], centers[i + 1] - spacing)
            for weight, center in zip(switches, centers):
                label = f"{weight:.2f}"
                if 0 < weight and label == "0.00":
                    label = "<0.01"
                elif weight < 1 and label == "1.00":
                    label = ">0.99"
                ax.plot(
                    [weight, center], [0.42, 0.75], color=".25", linewidth=0.45
                )
                ax.text(
                    center, 0.79, label, ha="center", va="bottom", fontsize=5
                )
        else:
            ax.text(
                0.5,
                0.79,
                f"{_display_name(intervals[0]['winner'])} throughout",
                ha="center",
                va="bottom",
                fontsize=5,
            )
        configured = item.get("configured_weight")
        if configured is not None:
            ax.scatter(
                configured,
                0.59,
                marker="*",
                s=26,
                facecolor="white",
                edgecolor="black",
                linewidth=0.55,
                clip_on=False,
                zorder=4,
            )
    else:
        ax.text(
            0.5,
            0.5,
            "No evaluated path",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=5,
        )
    ax.set(ylim=(0, 1), yticks=[])
    ax.spines["left"].set_visible(False)


def _winner_symbol(ax, x, y, style):
    ax.plot(
        x,
        y,
        linestyle="none",
        marker=style["marker"],
        markersize=3.5,
        markerfacecolor="white",
        markeredgecolor=style["edgecolor"],
        markeredgewidth=0.45,
        zorder=4,
    )


def _path_scores(ax, item, styles, baseline):
    """Plot each eligible candidate's saved score over the one-weight sweep."""
    points = item.get("points", [])
    if not points:
        ax.text(
            0.5,
            0.5,
            "No evaluated path",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=5,
        )
    for method, style in styles.items():
        scores = [point["scores"].get(method, np.nan) for point in points]
        if np.any(np.isfinite(scores)):
            ax.plot(
                [point["weight"] for point in points],
                scores,
                color=style["color"],
                alpha=style["alpha"],
                marker=style["marker"],
                markersize=2.3,
                markeredgecolor=style["edgecolor"],
                markeredgewidth=0.45,
                markevery=max(1, len(points) // 10),
                linewidth=0.8,
                label=_display_name(method),
            )
    winner = baseline.get("winner")
    anchor = next(
        (
            row.get("score")
            for row in baseline.get("candidates", [])
            if row["method"] == winner
        ),
        None,
    )
    if (
        points
        and anchor is not None
        and item.get("configured_weight") is not None
    ):
        ax.scatter(
            item["configured_weight"],
            anchor,
            marker="*",
            s=32,
            facecolor="white",
            edgecolor="black",
            linewidth=0.55,
            clip_on=False,
            zorder=4,
        )
    ax.set(ylim=(-0.025, 1.025), yticks=[0, 0.5, 1], ylabel="AUTO score")
    ax.yaxis.label.set_size(6)


def _path_row(pw, prefix, payload, styles, *, scores=False):
    strips = []
    paths = sorted(
        scored_weight_paths(payload).get("paths", []),
        key=lambda item: (
            item["component"] in {"sample_structure", "sample_structure_score"}
        ),
    )
    for index, item in enumerate(paths):
        strip = _new_panel(
            pw, prefix, f"path_{index}", (3.5, 1.05 if scores else 0.42)
        )
        if strips:
            strip.sharex(strips[0])
        title = _label(item["component"])
        _style_axis(
            strip, f"One-weight paths | {title}" if index == 0 else title
        )
        if scores:
            _path_scores(strip, item, styles, payload["analysis"]["baseline"])
        else:
            _path_strip(strip, item, styles)
        show_x = index == len(paths) - 1
        strip.set(xlim=(0, 1), xticks=[0, 0.25, 0.5, 0.75, 1])
        strip.set_xlabel("Component weight" if show_x else "", fontsize=6)
        strip.spines["bottom"].set_visible(show_x)
        strip.tick_params(axis="x", bottom=show_x, labelbottom=show_x)
        strips.append(strip)
    return pw.stack(
        strips, margin=0.08, operator="-", equal_spacing=True
    ), strips


def _legend(ax, methods, styles, *, scores=False) -> None:
    """Match the legend symbols to the dashboard fills or standalone score
    lines.
    """
    if scores:
        handles = [
            Line2D(
                [],
                [],
                color=styles[method]["color"],
                alpha=styles[method]["alpha"],
                marker=styles[method]["marker"],
                markeredgecolor=styles[method]["edgecolor"],
                markeredgewidth=0.45,
                markersize=3,
                linewidth=0.8,
            )
            for method in methods
        ]
    else:
        handles = [
            Line2D(
                [],
                [],
                color=styles[method]["color"],
                linewidth=5.5,
                solid_capstyle="butt",
                marker=styles[method]["marker"],
                markersize=3.5,
                markerfacecolor="white",
                markeredgecolor=styles[method]["edgecolor"],
                markeredgewidth=0.45,
            )
            for method in methods
        ]
    labels = [_display_name(method) for method in methods]
    handles.append(
        Line2D(
            [],
            [],
            marker="*",
            linestyle="",
            markerfacecolor="white",
            markeredgecolor="black",
            markersize=6,
        )
    )
    labels.append("Configured weight")
    ax.axis("off")
    ax.legend(
        handles,
        labels,
        loc="center",
        ncol=4,
        fontsize=5.5,
        frameon=False,
        handlelength=2.8,
        handleheight=1.5,
        columnspacing=1.2,
        labelspacing=0.7,
    )


def _new_panel(pw, prefix, role, size):
    return pw.Brick(figsize=size, label=f"{prefix}_{role}")


def plot_weight_sensitivity_dashboard(payload: Mapping[str, Any]):
    """Render ternary winner regions, rank frequencies and winner strips."""
    import patchworklib as pw

    font = BasePlotter._resolve_runtime_font(BasePlotter.VECTOR_FONT_FALLBACKS)
    with plot_style([font, *BasePlotter.VECTOR_FONT_FALLBACKS]):
        prefix = (
            f"sensitivity_{payload.get('stage', 'stage')}_"
            f"{next(_DASHBOARD_IDS)}"
        )
        stage = str(payload.get("stage", "stage")).capitalize()
        if payload.get("status") != "evaluated":
            status = _new_panel(pw, prefix, "status", (5.0, 0.85))
            status.axis("off")
            status.text(
                0.02,
                0.65,
                f"{stage} | weight sensitivity",
                fontsize=7,
                weight="bold",
            )
            status.text(
                0.02,
                0.25,
                "Not evaluated: "
                f"{str(payload.get('reason', 'unknown')).replace('_', ' ')}",
                fontsize=6,
            )
            dashboard = pw.Bricks({status.get_label(): status})
            dashboard._pimqc_sensitivity_panels = {
                "simplex": [],
                "rank_frequency": None,
                "strips": [],
                "paths": None,
                "legend": None,
                "status": status,
            }
            dashboard._pimqc_article_width_in = pu.ARTICLE_TARGET_WIDTH_IN
            return dashboard

        analysis = payload["analysis"]
        methods = _methods(payload)
        styles = _method_styles(methods)
        one_weight_paths = scored_weight_paths(payload)
        slices = list(payload.get("slices") or [])
        simplexes = []
        heat = _new_panel(
            pw, prefix, "rank_frequency", (2.7, max(1.65, 0.26 * len(methods)))
        )
        _rank_heatmap(heat, payload)
        if slices:
            for index, item in enumerate(slices):
                tri = _new_panel(pw, prefix, f"simplex_{index}", (2.0, 2.2))
                item_analysis = item["analysis"]
                rows = [
                    row
                    for row in item_analysis["candidate_summary"]
                    if row["eligible"]
                ]
                best = max(
                    rows,
                    key=lambda row: row.get("win_fraction") or 0.0,
                    default=None,
                )
                best_text = (
                    f"{_display_name(best['method'])}: "
                    f"{best['win_fraction']:.1%}"
                    if best and best.get("win_fraction") is not None
                    else "No scored points"
                )
                _simplex(
                    tri,
                    item_analysis,
                    styles,
                    scorecard=payload["scorecard"],
                    one_weight_paths=one_weight_paths,
                    title=(
                        f"Structure weight = {float(item['fixed_value']):.3f}"
                    ),
                    mark_baseline=bool(item.get("contains_baseline")),
                    fraction_text=best_text,
                )
                simplexes.append(tri)
            top = pw.stack(
                simplexes, margin=0.16, operator="+", equal_spacing=True
            )
            main = pw.vstack(
                top, heat, direction="b", margin=0.25, adjust_height=False
            )
        else:
            tri = _new_panel(pw, prefix, "simplex_0", (2.35, 2.585))
            _simplex(
                tri,
                analysis,
                styles,
                scorecard=payload["scorecard"],
                one_weight_paths=one_weight_paths,
                title=(
                    "Two-component weight path"
                    if len(analysis.get("supported_components", [])) == 2
                    else "Weight simplex"
                ),
                mark_baseline=True,
            )
            simplexes.append(tri)
            main = pw.hstack(tri, heat, margin=0.28, adjust_height=False)
        paths, strips = _path_row(pw, prefix, payload, styles)
        main = pw.vstack(
            main, paths, direction="b", margin=0.3, adjust_height=False
        )
        left, right, _, _ = main.get_inner_corner()
        span = right - left
        legend = _new_panel(pw, prefix, "legend", (span, 0.48))
        _legend(legend, methods, styles)
        dashboard = pw.vstack(
            main,
            legend,
            direction="b",
            margin=0.12,
            adjust_width=False,
            adjust_height=False,
        )
        dashboard.set_suptitle(
            f"{stage} | weight sensitivity",
            fontsize=7,
            fontweight="bold",
            pad=8,
        )
        dashboard._pimqc_sensitivity_panels = {
            "simplex": simplexes,
            "rank_frequency": heat,
            "strips": strips,
            "paths": paths,
            "legend": legend,
        }
        # Use the same physical-width handling and PNG/vector lifecycle as
        # existing patchwork manuscript dashboards.
        dashboard._pimqc_article_width_in = pu.ARTICLE_TARGET_WIDTH_IN
        dashboard.set_originalpositions()
        return dashboard


def plot_weight_sensitivity_paths(
    payload: Mapping[str, Any], *, scores: bool = True
):
    """Render per-candidate AUTO score curves, or winner strips when
    scores=False.
    """
    import patchworklib as pw

    if payload.get("status") != "evaluated":
        return plot_weight_sensitivity_dashboard(payload)
    font = BasePlotter._resolve_runtime_font(BasePlotter.VECTOR_FONT_FALLBACKS)
    with plot_style([font, *BasePlotter.VECTOR_FONT_FALLBACKS]):
        prefix = f"sensitivity_paths_{next(_DASHBOARD_IDS)}"
        styles = _method_styles(_methods(payload))
        paths, axes = _path_row(pw, prefix, payload, styles, scores=scores)
        legend = _new_panel(pw, prefix, "legend", (5.5, 0.48))
        _legend(legend, _methods(payload), styles, scores=scores)
        dashboard = pw.vstack(
            paths,
            legend,
            direction="b",
            margin=0.12,
            adjust_width=False,
            adjust_height=False,
        )
        dashboard._pimqc_article_width_in = pu.ARTICLE_TARGET_WIDTH_IN
        dashboard._pimqc_sensitivity_panels = {
            "paths": paths,
            "axes": axes,
            "legend": legend,
        }
        return dashboard


__all__ = [
    "METHOD_PALETTE",
    "METHOD_ALPHA",
    "plot_weight_sensitivity_dashboard",
    "plot_weight_sensitivity_paths",
]
