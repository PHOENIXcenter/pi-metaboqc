"""Shared views of study-sample geometry from the saved stage diagnostics."""

from __future__ import annotations

from collections.abc import Mapping

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection

from ..statistics import metrics as su
from . import annotation_layout as al
from . import plot_utils as pu


_DISTANCE_LABELS = {
    "correction": (
        "Pairwise distance\nbefore correction",
        "Pairwise distance\nafter correction",
    ),
    "imputation": (
        "Pairwise distance\nbefore masking",
        "Pairwise distance\nafter imputation",
    ),
    "normalization": (
        "Pairwise distance\nwith robust $\\log_2$",
        "Pairwise distance\nafter normalization",
    ),
}


def _format_structure_axes(ax: plt.Axes, title: str) -> None:
    ax.set_title(title)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    pu.change_fontsize(ax)
    pu.change_weight(ax)
    for spine in ax.spines.values():
        if spine.get_visible():
            spine.set_linewidth(pu.DEFAULT_AXIS_LINEWIDTH)
    ax.tick_params(axis="both", width=pu.DEFAULT_AXIS_LINEWIDTH, length=2)


def _plot_pair_distances(
    ax: plt.Axes,
    diagnostics: Mapping[str, object],
    stage: str | None,
    title: str,
) -> None:
    """Plot actual pair counts on common distance axes without re-fitting."""
    density = diagnostics["pair_density"]
    counts = np.asarray(density["counts"])
    edges = np.asarray(density["edges"])
    x, y = np.nonzero(counts)
    occupied = counts[x, y]
    # Draw only occupied bins. This also prevents vector export from
    # replacing transparent empty cells with opaque colors.
    vertices = np.stack(
        (edges[x[:, None] + [0, 1, 1, 0]], edges[y[:, None] + [0, 0, 1, 1]]),
        axis=-1,
    )
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "sample_pairs", mpl.colormaps["Blues"](np.linspace(0.32, 0.96, 32))
    )
    norm = mpl.colors.LogNorm(vmin=1, vmax=max(2, occupied.max()))
    cells = PolyCollection(
        vertices,
        array=occupied,
        cmap=cmap,
        norm=norm,
        edgecolors="none",
        linewidths=0,
        antialiased=False,
        zorder=2,
    )
    ax.add_collection(cells)
    limits = (edges[0], edges[-1])
    ax.plot(
        limits,
        limits,
        color="0.25",
        linestyle="--",
        linewidth=pu.DEFAULT_GUIDE_LINEWIDTH,
        zorder=3,
    )
    xlabel, ylabel = _DISTANCE_LABELS.get(
        stage,
        (
            "Pairwise distance\nbefore processing",
            "Pairwise distance\nafter processing",
        ),
    )
    ax.set(xlim=limits, ylim=limits, xlabel=xlabel, ylabel=ylabel)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(mpl.ticker.MaxNLocator(nbins=4))
    _format_structure_axes(ax, title)

    # The rank score is clipped to [0, 1], while rho can be negative.
    metrics = diagnostics["metrics"]
    rho = 1.0 - su.finite_or_nan(metrics.get("robust_distance_rank_loss"))
    relative = su.finite_or_nan(metrics.get("robust_distance_relative_delta"))
    retention = density["neighbor_retention"]
    k = density["n_neighbors"]
    lines = []
    if np.isfinite(rho):
        lines.append(f"Spearman ρ = {rho:.3f}")
    if np.isfinite(relative):
        lines.append(f"Median absolute\nrelative change = {relative:.2%}")
    if np.isfinite(retention):
        lines.append(f"Top-{k} neighbors\nretained = {retention:.1%}")
    if not lines:
        return
    centers = (edges[1:] + edges[:-1]) / 2
    occupied_xy = np.column_stack((centers[x], centers[y]))
    # Divide the evidence between the two corners opposite the identity
    # line. Neither the axes nor the positions of the observations change.
    for block in ("\n".join(lines[:-1]), lines[-1]):
        if block:
            al.add_auto_annotation(
                ax=ax,
                text=block,
                occupancy_arrays=[occupied_xy],
                expand_axes=False,
                fontsize=pu.DEFAULT_ANNOTATION_FONTSIZE,
                bbox=pu.ai_ready_text_bbox(pad=0.18),
            )


def _plot_individual_samples(
    ax: plt.Axes,
    diagnostics: Mapping[str, object],
    title: str,
    compact_style: bool,
) -> None:
    """Show how individual study samples move relative to other samples."""
    samples = diagnostics["samples"]
    shift = np.expm1(np.log(2.0) * samples["scale_shift"]) * 100.0
    ranks = samples["rank_rho"]
    retained = diagnostics.get("retained_neighbors")
    density = diagnostics.get("pair_density", {})
    k = density.get("n_neighbors")
    colors = {"color": pu.PRIMARY_ACCENT_COLOR}
    if k and isinstance(retained, pd.Series):
        edges = np.arange(k + 2) - 0.5
        cmap = mpl.colors.ListedColormap(
            mpl.colormaps["Blues"](np.linspace(0.20, 0.90, k + 1))
        )
        colors = {
            "c": retained.reindex(samples.index),
            "cmap": cmap,
            "norm": mpl.colors.BoundaryNorm(edges, cmap.N, clip=True),
        }
    scatter = ax.scatter(
        shift,
        ranks,
        **colors,
        s=14.0 if compact_style else 28.0,
        edgecolor="k",
        linewidth=0.15 if compact_style else 0.25,
        zorder=3,
    )
    ax.axvline(
        0.0,
        color="0.35",
        linestyle="--",
        linewidth=pu.DEFAULT_GUIDE_LINEWIDTH,
        zorder=1,
    )
    ax.axhline(
        1.0,
        color="0.55",
        linestyle=":",
        linewidth=pu.DEFAULT_GUIDE_LINEWIDTH,
        zorder=1,
    )
    x_extent = max(float(np.nanmax(np.abs(shift))), 1.0)
    y_low = min(float(np.nanmin(ranks)), 0.98)
    ax.set(
        xlim=(-1.10 * x_extent, 1.10 * x_extent),
        ylim=(
            max(-1.0, y_low - 0.1 * (1.0 - y_low)),
            1.0 + 0.08 * (1.0 - y_low),
        ),
        xlabel="Median change in\nsample distance (%)",
        ylabel="Spearman correlation\nof distance ranks",
    )
    _format_structure_axes(ax, title)
    if "c" in colors:
        # Use an inset in the emptier corner, keeping the plot footprint fixed.
        xy = ax.transAxes.inverted().transform(
            ax.transData.transform(np.column_stack((shift, ranks)))
        )
        right = np.count_nonzero(xy[:, 0] > 0.72) <= np.count_nonzero(
            xy[:, 0] < 0.28
        )
        cax = ax.inset_axes((0.94 if right else 0.04, 0.08, 0.025, 0.48))
        bar = ax.figure.colorbar(
            scatter,
            cax=cax,
            ticks=np.arange(k + 1),
            drawedges=True,
        )
        side = "left" if right else "right"
        bar.ax.yaxis.set_ticks_position(side)
        bar.ax.yaxis.set_label_position(side)
        bar.set_label(f"Neighbors retained (of {k})", labelpad=2)
        pu.format_colorbar_axes(bar.ax)
        bar.dividers.set_linewidth(pu.DEFAULT_AXIS_LINEWIDTH)
        bar.dividers.set_color("k")


def plot_sample_structure_change_map(
    ax: plt.Axes,
    diagnostics: Mapping[str, object],
    title: str = "Sample structure preservation",
    compact_style: bool = False,
    *,
    stage: str | None = None,
    view: str | None = None,
) -> plt.Axes:
    """Show paired distances for dashboards or individual samples for detail.

    Older audits may retain only the per-sample table. In that case show
    those observations, without inferring distances or neighbors from scores.
    """
    if view is None:
        view = "pairs" if stage else "samples"
    if view not in {"pairs", "samples"}:
        raise ValueError("view must be 'pairs' or 'samples'")
    samples = diagnostics.get("samples", pd.DataFrame())
    if view == "pairs" and diagnostics.get("pair_density"):
        _plot_pair_distances(ax, diagnostics, stage, title)
    elif not samples.empty:
        _plot_individual_samples(ax, diagnostics, title, compact_style)
    else:
        ax.set_axis_off()
        ax.text(
            0.5,
            0.5,
            "No sample distances available",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=pu.DEFAULT_ANNOTATION_FONTSIZE,
        )
        ax.set_title(
            title,
            fontsize=pu.DEFAULT_TITLE_FONTSIZE,
            weight=pu.DEFAULT_TITLE_WEIGHT,
        )
    return ax
