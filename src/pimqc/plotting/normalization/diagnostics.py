"""Diagnostic panels for normalization results.

The module renders RLE, density, variance-stabilization, and sample/QC
structure diagnostics from precomputed normalization results.
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from loguru import logger

from ...statistics import metrics as su
from .. import annotation_layout as al
from .. import plot_utils as pu
from ..sample_structure import plot_sample_structure_change_map


class NormalizationDiagnosticsMixin:
    """Render distribution, variance, and structure diagnostics."""

    def _selected_normalization_score(self, component: str) -> str | None:
        """Format a saved AUTO score for its matching QC diagnostic."""
        for row in self.payload.selection.get("candidate_results") or ():
            if row.get("selected") and row.get("status") == "ok":
                score = su.finite_or_nan(row.get(component))
                if np.isfinite(score):
                    return f"Component score: {score:.3f}"
        return None

    def _skip_normalization_panel(
        self, ax: plt.Axes, panel: str, reason: str, *, standalone: bool
    ) -> None:
        """Omit unavailable diagnostics without an in-figure error message."""
        warned = getattr(self, "_warned_normalization_panels", set())
        key = (panel, reason)
        if key not in warned:
            logger.warning(
                "Skipping normalization panel '{}': {}", panel, reason
            )
            warned.add(key)
        self._warned_normalization_panels = warned
        ax.set_visible(False)
        if standalone:
            plt.close(ax.figure)

    def _plot_qc_rle_boxplot(
        self,
        ax: plt.Axes | None = None,
        max_points: int = 50000,
        show_legend: bool = True,
        article_compact: bool = False,
    ) -> plt.Figure | plt.Axes | None:
        """
        Plot QC-sample RLE center offset and spread before/after normalization.
        """
        _, labels, _ = self._normalization_score_component_style()
        title = labels["rle_alignment_change_score"]
        score_note = self._selected_normalization_score(
            "rle_alignment_change_score"
        )
        if ax is None:
            fig, current_ax = plt.subplots(
                figsize=pu.article_brick_size(4.0, 4.0)
                if article_compact
                else (4.0, 4.0)
            )
        else:
            current_ax = ax
            fig = current_ax.figure

        plot_records = [
            record
            for diagnostic in self.payload.qc_diagnostics.values()
            for record in diagnostic.get("rle_records", [])
            if np.isfinite(su.finite_or_nan(record.get("Value")))
        ]
        pvalues = self.payload.qc_diagnostics.get("After Norm", {}).get(
            "rle_pvalues", {}
        )

        annotation_note: str | None = None
        if plot_records:
            plot_df = pd.DataFrame(plot_records)
            metric_order = ["RLE center offset", "RLE spread"]
            stage_order = ["Before Norm", "After Norm"]
            x_base = np.arange(len(metric_order), dtype=float)
            offsets = {"Before Norm": -0.12, "After Norm": 0.12}
            point_tops = {metric: 0.0 for metric in metric_order}
            note_lines = ["Relative change"]
            summaries = {}
            for stage in stage_order:
                stage_df = plot_df[plot_df["Stage"].eq(stage)].set_index(
                    "Metric"
                )
                summaries[stage] = stage_df
                for index, metric in enumerate(metric_order):
                    value = su.finite_or_nan(stage_df["Value"].get(metric))
                    if not np.isfinite(value):
                        continue
                    lower = su.finite_or_nan(stage_df["Q25"].get(metric))
                    upper = su.finite_or_nan(stage_df["Q75"].get(metric))
                    lower_error = (
                        max(value - lower, 0.0) if np.isfinite(lower) else 0.0
                    )
                    upper_error = (
                        max(upper - value, 0.0) if np.isfinite(upper) else 0.0
                    )
                    current_ax.errorbar(
                        index + offsets[stage],
                        value,
                        yerr=np.array([[lower_error], [upper_error]]),
                        fmt="o",
                        color=self.pal[stage],
                        markeredgecolor="black",
                        markeredgewidth=pu.DEFAULT_AXIS_LINEWIDTH,
                        markersize=3.0,
                        capsize=2.0,
                        linewidth=pu.DEFAULT_GUIDE_LINEWIDTH,
                        capthick=pu.DEFAULT_AXIS_LINEWIDTH,
                        label=stage if index == 0 else None,
                        zorder=3,
                    )
                    point_tops[metric] = max(
                        point_tops[metric], value + upper_error
                    )

            y_max = float(
                np.nanmax(plot_df[["Value", "Q75"]].to_numpy(dtype=float))
            )
            y_upper = y_max * 1.28 if y_max > 0 else 1.0
            # Leave room for the complete marker when the offset is zero.
            current_ax.set_ylim(-0.035 * y_upper, y_upper)
            current_ax.set_xlim(-0.5, len(metric_order) - 0.5)
            current_ax.set_xticks(x_base)
            current_ax.set_xticklabels(
                ["Absolute\nmedian RLE", "Interquartile\nrange of RLE"]
            )
            for index, metric in enumerate(metric_order):
                before = su.finite_or_nan(
                    summaries["Before Norm"]["Value"].get(metric)
                )
                after = su.finite_or_nan(
                    summaries["After Norm"]["Value"].get(metric)
                )
                if np.isfinite(before) and np.isfinite(after):
                    current_ax.plot(
                        [index + offsets[stage] for stage in stage_order],
                        [before, after],
                        color="0.65",
                        linewidth=pu.DEFAULT_GUIDE_LINEWIDTH,
                        zorder=1,
                    )
                    relative_change = 100.0 * su.relative_change_lower_better(
                        before, after
                    )
                    if np.isfinite(relative_change):
                        label = (
                            "Absolute median RLE"
                            if index == 0
                            else "Interquartile range of RLE"
                        )
                        note_lines.append(f"{label}: {relative_change:.1f}%")
                p_value = pvalues.get(metric, float("nan"))
                if np.isfinite(p_value) and score_note is None:
                    self._add_pairwise_significance(
                        ax=current_ax,
                        x_left=index + offsets["Before Norm"],
                        x_right=index + offsets["After Norm"],
                        y=point_tops[metric] + y_upper * 0.06,
                        text=self._pvalue_to_stars(p_value),
                        height=y_upper * 0.018,
                    )
            if show_legend:
                current_ax.legend(loc="best")
                self._format_single_legend(
                    ax=current_ax,
                    loc="best",
                    bbox_to_anchor=None,
                    group_title=f"{title} stages",
                    max_item_rows=6,
                )
            if score_note is not None:
                annotation_note = score_note
            elif not article_compact and len(note_lines) > 1:
                annotation_note = "\n".join(note_lines)
        else:
            return self._skip_normalization_panel(
                current_ax,
                title,
                "no finite QC RLE summaries are available",
                standalone=ax is None,
            )

        self._apply_standard_format(
            ax=current_ax,
            title=title,
            xlabel="Relative log expression (RLE)",
            ylabel="Median and interquartile range\nacross QCs",
            append_stage=False,
        )
        if annotation_note is not None:
            al.add_auto_annotation(
                ax=current_ax,
                text=annotation_note,
                fontsize=pu.DEFAULT_ANNOTATION_FONTSIZE,
                bbox=pu.ai_ready_text_bbox(pad=0.35),
            )
        return fig if ax is None else current_ax

    @staticmethod
    def _pvalue_to_stars(p_value: float) -> str:
        """Convert a p-value into compact significance-star text."""
        if not np.isfinite(p_value):
            return "n/a"
        if p_value < 0.001:
            return "***"
        if p_value < 0.01:
            return "**"
        if p_value < 0.05:
            return "*"
        return "ns"

    @staticmethod
    def _add_pairwise_significance(
        ax: plt.Axes,
        x_left: float,
        x_right: float,
        y: float,
        text: str,
        height: float,
    ) -> None:
        """Draw a paired-comparison bracket with significance text."""
        ax.plot(
            [x_left, x_left, x_right, x_right],
            [y, y + height, y + height, y],
            color="0.20",
            linewidth=pu.DEFAULT_GUIDE_LINEWIDTH,
            clip_on=False,
            zorder=5,
        )
        ax.text(
            (x_left + x_right) / 2.0,
            y + height * 1.20,
            text,
            ha="center",
            va="bottom",
            fontsize=pu.DEFAULT_ANNOTATION_FONTSIZE,
            color="0.20",
            clip_on=False,
            zorder=6,
        )

    def _plot_density_kde(
        self,
        metrics: dict[str, Any] | None = None,
        ax_qc: plt.Axes | None = None,
        ax_sample: plt.Axes | None = None,
    ) -> plt.Figure | tuple[plt.Axes, plt.Axes]:
        """Plot Log2 intensity density overlay for QC and Samples."""
        return_fig = False
        if ax_qc is None or ax_sample is None:
            fig, (ax_qc, ax_sample) = plt.subplots(1, 2, figsize=(8, 4))
            return_fig = True

        for grp, current_ax in [("QC", ax_qc), ("Sample", ax_sample)]:
            pu.mark_preserve_alpha(current_ax)
            metric_note = None
            for label, obj in self.stages:
                log_d = su._extract_log2_target(obj)
                if log_d is None or log_d.empty:
                    continue

                role_key = "QC sample" if grp == "QC" else "Actual sample"
                cols = su._role_columns(obj, role_key, grp).intersection(
                    log_d.columns
                )

                if len(cols) > 0:
                    vals = log_d[cols].values.flatten()
                    vals = vals[~np.isnan(vals)]
                    if len(vals) > 0:
                        sns.kdeplot(
                            vals,
                            ax=current_ax,
                            label=label,
                            color=self.pal[label],
                            linewidth=2,
                            alpha=0.8,
                        )

            self._apply_standard_format(
                ax=current_ax,
                title=f"Density Overlay ({grp})",
                xlabel="Log2 Intensity",
                ylabel="Density",
                append_stage=False,
            )

            if metrics and "JSD" in metrics and grp in metrics["JSD"]:
                jsd_data = metrics["JSD"][grp].get("Before vs After", np.nan)

                if isinstance(jsd_data, dict):
                    jsd_val = jsd_data.get("JSD", jsd_data.get("jsd", np.nan))
                else:
                    jsd_val = jsd_data

                if not pd.isna(jsd_val):
                    annot_text = (
                        "Jensen-Shannon Divergence\n"
                        f"Before Norm vs After Norm: {float(jsd_val):.3f}"
                    )
                    metric_note = current_ax.text(
                        0.5,
                        0.5,
                        annot_text,
                        transform=current_ax.transAxes,
                        fontsize=pu.DEFAULT_ANNOTATION_FONTSIZE,
                        verticalalignment="bottom",
                        horizontalalignment="right",
                        clip_on=False,
                        bbox=pu.ai_ready_text_bbox(pad=0.4),
                        zorder=10,
                    )

            if current_ax.get_legend_handles_labels()[0]:
                current_ax.legend(loc="best")
                self._format_single_legend(
                    current_ax,
                    group_title="Distribution alignment stage",
                )
            if metric_note is not None:
                al.place_annotation_with_legend_awareness(
                    ax=current_ax,
                    text_artist=metric_note,
                    occupancy_arrays=None,
                    expand_axes=True,
                )

        if return_fig:
            plt.tight_layout()
            return fig
        return ax_qc, ax_sample

    def _plot_qc_variance_stabilization(
        self,
        ax: plt.Axes | None = None,
        show_legend: bool = True,
        article_compact: bool = False,
    ) -> plt.Figure | plt.Axes | None:
        """Plot QC mean-dispersion dependence before/after normalization."""
        _, labels, _ = self._normalization_score_component_style()
        title = labels["variance_stabilization_score"]
        if ax is None:
            fig, current_ax = plt.subplots(
                figsize=pu.article_brick_size(4.0, 4.0)
                if article_compact
                else (4.0, 4.0)
            )
        else:
            current_ax = ax
            fig = current_ax.figure
        pu.mark_preserve_alpha(current_ax)

        stage_records = []
        for label, diagnostic in self.payload.qc_diagnostics.items():
            variance_metrics = diagnostic.get("variance", {})
            feature_stats = variance_metrics.get(
                "feature_stats", pd.DataFrame()
            )
            trend_df = variance_metrics.get("trend", pd.DataFrame())
            if feature_stats.empty or trend_df.empty:
                continue
            trend_df = trend_df.replace([np.inf, -np.inf], np.nan).dropna(
                subset=["mean_intensity", "dispersion_median"]
            )
            if trend_df.empty:
                continue

            stage_records.append(
                {
                    "label": label,
                    "trend": trend_df,
                }
            )

        if not stage_records:
            return self._skip_normalization_panel(
                current_ax,
                title,
                "no finite QC mean-dispersion trend is available; scalar "
                "scores may still be valid with fewer features",
                standalone=ax is None,
            )

        line_style_map = {
            "Before Norm": {"color": pu.NEUTRAL_COLOR, "linestyle": "--"},
            "After Norm": {"color": pu.PRIMARY_ACCENT_COLOR, "linestyle": "-"},
        }
        ribbon_color_map = {
            "Before Norm": (pu.NEUTRAL_COLOR, 0.25),
            "After Norm": (pu.PRIMARY_ACCENT_COLOR, 0.33),
        }
        for record in stage_records:
            label = record["label"]
            trend_df = record["trend"]
            style = line_style_map.get(label, line_style_map["After Norm"])
            ribbon_color, ribbon_alpha = ribbon_color_map.get(
                label, (pu.PRIMARY_ACCENT_COLOR, 0.33)
            )
            x_vals = trend_df["mean_intensity"].to_numpy(dtype=float)
            y_vals = trend_df["dispersion_median"].to_numpy(dtype=float)
            y_low = trend_df["dispersion_q25"].to_numpy(dtype=float)
            y_high = trend_df["dispersion_q75"].to_numpy(dtype=float)
            current_ax.fill_between(
                x_vals,
                y_low,
                y_high,
                color=ribbon_color,
                alpha=ribbon_alpha,
                linewidth=0,
                zorder=1 if label == "Before Norm" else 2,
            )
            current_ax.plot(
                x_vals,
                y_vals,
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=pu.DEFAULT_GUIDE_LINEWIDTH,
                marker="o",
                markersize=2.0 if article_compact else 3.0,
                label=label,
                zorder=4,
            )

        before_metrics = self.payload.qc_diagnostics.get("Before Norm", {}).get(
            "variance", {}
        )
        after_metrics = self.payload.qc_diagnostics.get("After Norm", {}).get(
            "variance", {}
        )
        note_lines = []
        score_note = self._selected_normalization_score(
            "variance_stabilization_score"
        )
        if before_metrics and after_metrics:
            if title == "QC repeatability":
                fields = [
                    ("Median scaled MAD (75%)", "qc_dispersion_median"),
                    (r"Intensity–MAD $|\rho|$ (25%)", "mean_variance_abs_rho"),
                ]
            else:
                # Historical scoring also used the fitted slope.
                fields = [
                    ("Median dispersion", "qc_dispersion_median"),
                    ("Intensity |rho|", "mean_variance_abs_rho"),
                    ("|slope|", "mean_variance_abs_slope"),
                ]
            note_lines.append("Before / After normalization")
            for label, key in fields:
                values = [
                    su.finite_or_nan(stage.get(key))
                    for stage in (before_metrics, after_metrics)
                ]
                displayed = [
                    f"{value:.3f}" if np.isfinite(value) else "NA"
                    for value in values
                ]
                separator = ":\n" if article_compact else ": "
                note_lines.append(f"{label}{separator}{' / '.join(displayed)}")
        if score_note is not None:
            note_lines.append(score_note)
        if show_legend:
            current_ax.legend(loc="center right")
            self._format_single_legend(
                ax=current_ax,
                loc="center right",
                bbox_to_anchor=None,
                group_title=f"{title} stages",
                max_item_rows=6,
            )

        self._apply_standard_format(
            ax=current_ax,
            title=title,
            xlabel="Mean QC intensity (transformed scale)",
            ylabel="Scaled MAD of QC intensity",
            append_stage=False,
        )
        if note_lines:
            al.add_auto_annotation(
                ax=current_ax,
                text="\n".join(note_lines),
                fontsize=pu.DEFAULT_ANNOTATION_FONTSIZE,
                bbox=pu.ai_ready_text_bbox(
                    pad=0.25 if article_compact else 0.35
                ),
            )
        return fig if ax is None else current_ax

    def _plot_qc_structure_improvement(
        self,
        ax: plt.Axes | None = None,
        max_features: int = 5000,
        max_pair_points: int = 300,
        show_legend: bool = True,
        article_compact: bool = False,
    ) -> plt.Figure | plt.Axes | None:
        """Plot before/after multivariate QC-distance distributions."""
        _, labels, _ = self._normalization_score_component_style()
        title = labels["qc_structure_change_score"]
        score_note = self._selected_normalization_score(
            "qc_structure_change_score"
        )
        if ax is None:
            fig, current_ax = plt.subplots(
                figsize=pu.article_brick_size(4.0, 4.0)
                if article_compact
                else (4.0, 4.0)
            )
        else:
            current_ax = ax
            fig = current_ax.figure

        summary_by_stage = {}
        for label, diagnostic in self.payload.qc_diagnostics.items():
            qc_structure = diagnostic.get("structure", {})
            distances = qc_structure.get(
                "qc_centroid_distance", pd.Series(dtype=float)
            )
            if distances.empty:
                continue

            summary_by_stage[label] = qc_structure

        before_summary = summary_by_stage.get("Before Norm", {})
        after_summary = summary_by_stage.get("After Norm", {})
        if not before_summary or not after_summary:
            return self._skip_normalization_panel(
                current_ax,
                title,
                "before/after QC-distance summaries are unavailable",
                standalone=ax is None,
            )

        def _clean_distance_series(values: object) -> pd.Series:
            """Convert a stored QC-distance vector to finite numeric values."""
            if not isinstance(values, pd.Series):
                values = pd.Series(values, dtype=float)
            return (
                pd.to_numeric(values, errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
                .dropna()
            )

        distance_specs = [
            {
                "label": "Distance to QC\nmedian center",
                "summary_label": "Distance to QC median center",
                "before": _clean_distance_series(
                    before_summary.get(
                        "qc_centroid_distance", pd.Series(dtype=float)
                    )
                ),
                "after": _clean_distance_series(
                    after_summary.get(
                        "qc_centroid_distance", pd.Series(dtype=float)
                    )
                ),
                "point_limit": None,
            },
            {
                "label": "Pairwise QC\ndistance",
                "summary_label": "Pairwise QC distance",
                "before": _clean_distance_series(
                    before_summary.get(
                        "qc_pairwise_distance", pd.Series(dtype=float)
                    )
                ),
                "after": _clean_distance_series(
                    after_summary.get(
                        "qc_pairwise_distance", pd.Series(dtype=float)
                    )
                ),
                "point_limit": max_pair_points,
            },
        ]
        distance_specs = [
            spec
            for spec in distance_specs
            if not spec["before"].empty and not spec["after"].empty
        ]
        if not distance_specs:
            return self._skip_normalization_panel(
                current_ax,
                title,
                "no finite before/after QC-distance values are available",
                standalone=ax is None,
            )

        rng = np.random.default_rng(self.payload.global_seed)
        stage_order = ["Before Norm", "After Norm"]
        stage_offsets = {"Before Norm": -0.17, "After Norm": 0.17}
        box_width = 0.22 if article_compact else 0.28
        box_linewidth = pu.DEFAULT_AXIS_LINEWIDTH
        median_linewidth = pu.DEFAULT_AXIS_LINEWIDTH
        whisker_linewidth = pu.DEFAULT_AXIS_LINEWIDTH
        all_values: list[np.ndarray] = []
        note_lines = (
            [] if article_compact else ["Median distance (Before / After)"]
        )

        for metric_idx, spec in enumerate(distance_specs):
            stage_medians: dict[str, float] = {}
            for stage in stage_order:
                values = (
                    spec["before"] if stage == "Before Norm" else spec["after"]
                )
                values = values.astype(float).replace([np.inf, -np.inf], np.nan)
                values = values.dropna()
                if values.empty:
                    continue

                value_array = values.to_numpy(dtype=float)
                all_values.append(value_array[np.isfinite(value_array)])
                x_pos = metric_idx + stage_offsets[stage]
                current_ax.boxplot(
                    value_array,
                    positions=[x_pos],
                    widths=box_width,
                    patch_artist=True,
                    showfliers=False,
                    boxprops={
                        "facecolor": "white",
                        "edgecolor": self.pal[stage],
                        "linewidth": box_linewidth,
                    },
                    medianprops={
                        "color": "0.15",
                        "linewidth": median_linewidth,
                    },
                    whiskerprops={
                        "color": self.pal[stage],
                        "linewidth": whisker_linewidth,
                    },
                    capprops={
                        "color": self.pal[stage],
                        "linewidth": whisker_linewidth,
                    },
                )

                point_values = value_array
                point_limit = spec["point_limit"]
                if point_limit is not None and point_values.size > point_limit:
                    keep = rng.choice(
                        point_values.size, size=int(point_limit), replace=False
                    )
                    point_values = point_values[keep]
                jitter = rng.normal(
                    loc=0.0, scale=0.025, size=point_values.size
                )
                current_ax.scatter(
                    np.full(point_values.size, x_pos, dtype=float) + jitter,
                    point_values,
                    color=self.pal[stage],
                    edgecolor="k",
                    linewidth=0.15 if article_compact else 0.20,
                    s=10 if article_compact else 16,
                    zorder=3,
                )
                stage_medians[stage] = su.finite_or_nan(values.median())

            if all(
                np.isfinite(stage_medians.get(stage, np.nan))
                for stage in stage_order
            ):
                current_ax.plot(
                    [
                        metric_idx + stage_offsets["Before Norm"],
                        metric_idx + stage_offsets["After Norm"],
                    ],
                    [
                        stage_medians["Before Norm"],
                        stage_medians["After Norm"],
                    ],
                    color="0.25",
                    linewidth=0.6 if article_compact else 1.0,
                    zorder=4,
                )

            before_median = stage_medians.get("Before Norm", np.nan)
            after_median = stage_medians.get("After Norm", np.nan)
            if (
                not article_compact
                and np.isfinite(before_median)
                and np.isfinite(after_median)
            ):
                improvement = su.relative_change_lower_better(
                    before_median,
                    after_median,
                )
                improvement_text = ""
                if np.isfinite(improvement):
                    improvement_text = (
                        f" (improvement {100.0 * improvement:+.1f}%)"
                    )
                note_lines.append(
                    (
                        f"{spec['summary_label']}: "
                        "{:.3f} / {:.3f}{}".format(
                            before_median,
                            after_median,
                            improvement_text,
                        )
                    )
                )

        if all_values:
            finite_values = np.concatenate(
                [arr for arr in all_values if arr.size > 0]
            )
        else:
            finite_values = np.array([], dtype=float)
        finite_values = finite_values[np.isfinite(finite_values)]
        positive_values = finite_values[finite_values > 0]
        use_log_scale = (
            positive_values.size > 0
            and np.nanmax(positive_values) / np.nanmin(positive_values) > 20
        )
        if score_note is not None:
            note_lines.append(score_note)
        note_line_count = max(len(note_lines), 1)
        bottom_margin_fraction = min(0.36, 0.10 + 0.035 * note_line_count)
        top_margin_fraction = 0.18
        y_label = "Robust QC distance"
        if use_log_scale:
            current_ax.set_yscale("log")
            y_label = "Robust QC distance (log scale)"
            log_min = np.log10(np.nanmin(positive_values))
            log_max = np.log10(np.nanmax(positive_values))
            log_span = max(log_max - log_min, 0.5)
            y_lower = 10 ** (log_min - log_span * bottom_margin_fraction)
            y_upper = 10 ** (log_max + log_span * top_margin_fraction)
            current_ax.set_ylim(y_lower, y_upper)
        elif finite_values.size > 0:
            data_upper = np.nanpercentile(finite_values, 98)
            data_upper = max(data_upper, np.nanmax(finite_values) * 0.85)
            data_upper = data_upper if data_upper > 0 else 1.0
            y_lower = -data_upper * bottom_margin_fraction
            y_upper = data_upper * (1.0 + top_margin_fraction)
            current_ax.set_ylim(y_lower, y_upper)

        from matplotlib.lines import Line2D

        legend_handles = [
            Line2D(
                [0],
                [0],
                color=self.pal[stage],
                marker="o",
                linestyle="",
                markeredgecolor="k",
                markeredgewidth=0.25,
                markersize=6,
                label=stage,
            )
            for stage in stage_order
        ]
        if show_legend:
            current_ax.legend(handles=legend_handles, loc="best")
            self._format_single_legend(
                ax=current_ax,
                loc="best",
                bbox_to_anchor=None,
                group_title=f"{title} stages",
                max_item_rows=6,
            )

        current_ax.set_xlim(-0.55, len(distance_specs) - 0.45)
        current_ax.set_xticks(range(len(distance_specs)))
        current_ax.set_xticklabels([spec["label"] for spec in distance_specs])
        self._apply_standard_format(
            ax=current_ax,
            title=title,
            xlabel="",
            ylabel=y_label,
            append_stage=False,
        )
        clean_note_lines = [line for line in note_lines if line]
        if clean_note_lines:
            al.add_auto_annotation(
                ax=current_ax,
                text="\n".join(clean_note_lines),
                fontsize=pu.DEFAULT_ANNOTATION_FONTSIZE,
                bbox=pu.ai_ready_text_bbox(
                    pad=0.25 if article_compact else 0.35
                ),
            )
        return fig if ax is None else current_ax

    def _plot_sample_structure_preservation(
        self,
        ax_geom: plt.Axes | None = None,
        max_features: int = 5000,
        compact_style: bool = False,
    ) -> plt.Axes | plt.Figure | None:
        """
        Plot score-aligned sample-structure preservation after normalization.
        """
        if ax_geom is None:
            created_fig, ax_geom = plt.subplots(figsize=(4, 4))
        else:
            created_fig = None

        samples = self.payload.sample_structure.get("samples", pd.DataFrame())
        coordinates = ["scale_shift", "rank_rho"]
        if not self.payload.sample_structure.get("pair_density") and (
            samples.empty
            or not set(coordinates).issubset(samples.columns)
            or not np.isfinite(samples[coordinates].to_numpy(dtype=float))
            .all(axis=1)
            .any()
        ):
            return self._skip_normalization_panel(
                ax_geom,
                "Sample structure preservation",
                "no finite paired sample-structure coordinates are available",
                standalone=created_fig is not None,
            )

        plot_sample_structure_change_map(
            ax=ax_geom,
            diagnostics=self.payload.sample_structure,
            title="Sample structure preservation",
            compact_style=compact_style,
            stage="normalization",
            view="samples" if created_fig else "pairs",
        )
        if created_fig is not None:
            plt.tight_layout()
            return created_fig
        return ax_geom

    def _plot_ecdf_overlay(
        self, metrics: dict[str, Any] | None = None, ax: plt.Axes | None = None
    ) -> plt.Figure | plt.Axes:
        """Plot Empirical Cumulative Distribution Function (eCDF) overlay.

        Visualizes intensity alignment with a legend in the upper left and
        QA metrics text box in the lower right.
        """
        import matplotlib.lines as mlines

        if ax is None:
            fig, ax = plt.subplots(figsize=(4, 4))
        else:
            fig = ax.figure
        pu.mark_preserve_alpha(ax)

        handles = []
        for label, obj in self.stages:
            log_d = su._extract_log2_target(obj)
            if log_d is None or log_d.empty:
                continue

            for col in log_d.columns:
                vals = log_d[col].dropna().values
                if len(vals) == 0:
                    continue

                vals_sorted = np.sort(vals)
                p = np.linspace(0, 1, len(vals_sorted))
                z = 2 if label == "After Norm" else 1
                ax.plot(
                    vals_sorted,
                    p,
                    color=self.pal[label],
                    alpha=0.2,
                    linewidth=pu.DEFAULT_AXIS_LINEWIDTH,
                    zorder=z,
                )

            ax.plot([], [], color=self.pal[label], label=label, linewidth=2)
            # Create handles for the legend
            handles.append(
                mlines.Line2D(
                    [], [], color=self.pal[label], label=label, linewidth=2
                )
            )

        self._apply_standard_format(
            ax=ax,
            title="eCDF Distribution Alignment",
            xlabel="Log2 Intensity",
            ylabel="Cumulative Probability",
            append_stage=False,
        )

        # Inject Metrics Text Box (Lower Right)
        if metrics and "eCDF" in metrics:
            lines = ["Dist. Alignment (W / KS)"]
            for label in ["Before Norm", "After Norm"]:
                m_dict = metrics["eCDF"].get(label, {})
                if m_dict:
                    lines.append(
                        f"{label}: {m_dict.get('Wasserstein', 0):.2f} / "
                        f"{m_dict.get('KS', 0):.3f}"
                    )

            ax.text(
                0.96,
                0.02,
                "\n".join(lines),
                transform=ax.transAxes,
                fontsize=pu.DEFAULT_ANNOTATION_FONTSIZE,
                verticalalignment="bottom",
                horizontalalignment="right",
                clip_on=False,
                bbox=pu.ai_ready_text_bbox(pad=0.4),
                zorder=10,
            )

        # Force Legend in Upper Left
        if handles:
            ax.legend(handles=handles)
            self._format_single_legend(
                ax=ax,
                group_title="Distribution alignment stage",
                loc="upper left",
                bbox_to_anchor=None,
            )

        return fig if ax is None else ax
