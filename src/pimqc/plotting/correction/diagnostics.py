"""Diagnostic panels for signal-correction results.

The module renders QC-RSD distributions and feature-wise improvement curves;
candidate scorecards and dashboard composition live in sibling modules.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from collections.abc import Callable
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from typing import Any

from ...statistics import metrics as su
from .. import annotation_layout as al
from .. import plot_utils as pu

FitPredictCallable = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]
CorrectionModel = (
    RandomForestRegressor
    | TransformedTargetRegressor
    | Pipeline
    | FitPredictCallable
)


class CorrectionDiagnosticsMixin:
    """Render RSD distributions and feature-wise diagnostics."""

    # Correction evaluation panels
    def plot_rsd_standalone_legend(
        self,
        ax: plt.Axes | None = None,
        show_cv: bool = True,
        loc: str = "center left",
        bbox_to_anchor: tuple[float, float] = (0.1, 0.5),
        legend_cols: int | None = None,
    ) -> plt.Axes:
        """Create a standalone legend for RSD plots using explicit Patches."""
        if ax is None:
            try:
                import patchworklib as pw
            except ImportError:
                raise ImportError("patchworklib is required for this plot.")
            current_ax = pw.Brick(figsize=(1.5, 4.0), label="rsd_legend")
        else:
            current_ax = ax

        current_ax.axis("off")

        from matplotlib.patches import Patch

        c_base = pu.get_equivalent_hex("tab:gray", alpha=1.0)
        c_cv = pu.get_equivalent_hex(pu.PRIMARY_ACCENT_COLOR, alpha=0.33)
        c_full = pu.get_equivalent_hex(pu.PRIMARY_ACCENT_COLOR, alpha=1.0)

        legend_elements = [
            Patch(
                facecolor=c_base,
                edgecolor="k",
                linewidth=pu.DEFAULT_AXIS_LINEWIDTH,
                label="Baseline",
            )
        ]
        if show_cv:
            legend_elements.append(
                Patch(
                    facecolor=c_cv,
                    edgecolor="k",
                    linewidth=pu.DEFAULT_AXIS_LINEWIDTH,
                    linestyle="--",
                    label="OOF model",
                )
            )
        legend_elements.append(
            Patch(
                facecolor=c_full,
                edgecolor="k",
                linewidth=pu.DEFAULT_AXIS_LINEWIDTH,
                label="Full model",
            )
        )

        current_ax.legend(handles=legend_elements)

        self._format_single_legend(
            ax=current_ax,
            group_title="Correction evaluation",
            loc=loc,
            bbox_to_anchor=bbox_to_anchor,
            legend_cols=legend_cols,
            borderaxespad=0.0,
        )

        # Keep patchworklib-compatible legends attached to the legend axis.
        if hasattr(current_ax.figure, "legends"):
            for leg in list(current_ax.figure.legends):
                current_ax.add_artist(leg)
            current_ax.figure.legends.clear()

        return current_ax

    def _collect_corr_rsd_series(
        self,
        stage_dfs: dict[str, pd.DataFrame],
        stage_oof_dfs: dict[str, pd.DataFrame] | None = None,
    ) -> list[np.ndarray]:
        """Collect finite feature-wise QC RSD arrays from correction stages."""
        rsd_arrays: list[np.ndarray] = []
        for df_obj in stage_dfs.values():
            rsd = self.payload.extract_qc_rsd_series(df_obj)
            if not rsd.empty:
                values = rsd.to_numpy(dtype=float)
                values = values[np.isfinite(values)]
                if values.size:
                    rsd_arrays.append(values)

        for df_obj in (stage_oof_dfs or {}).values():
            rsd = self.payload.extract_qc_rsd_series(df_obj)
            if not rsd.empty:
                values = rsd.to_numpy(dtype=float)
                values = values[np.isfinite(values)]
                if values.size:
                    rsd_arrays.append(values)

        return rsd_arrays

    @staticmethod
    def _boxplot_visible_limits(
        values: np.ndarray,
    ) -> tuple[float, float] | None:
        """
        Return Tukey boxplot whisker limits for finite raw-ratio RSD values.
        """
        finite_values = values[np.isfinite(values)]
        if finite_values.size == 0:
            return None

        q1, q3 = np.nanpercentile(finite_values, [25, 75])
        iqr = q3 - q1
        if not np.isfinite(iqr) or iqr <= 0:
            return float(np.nanmin(finite_values)), float(
                np.nanmax(finite_values)
            )

        lower_fence = q1 - 1.5 * iqr
        upper_fence = q3 + 1.5 * iqr
        visible_values = finite_values[
            (finite_values >= lower_fence) & (finite_values <= upper_fence)
        ]
        if visible_values.size == 0:
            visible_values = finite_values
        return float(np.nanmin(visible_values)), float(
            np.nanmax(visible_values)
        )

    @staticmethod
    def _resolve_corr_rsd_ylim_from_values(
        rsd_arrays: list[np.ndarray],
        top_margin: float = 0.32,
    ) -> tuple[float, float] | None:
        """Resolve QC RSD y-axis range from visible boxplot whisker limits."""
        visible_limits = [
            CorrectionDiagnosticsMixin._boxplot_visible_limits(values)
            for values in rsd_arrays
        ]
        visible_limits = [
            limits for limits in visible_limits if limits is not None
        ]
        if not visible_limits:
            return None

        data_min = min(limit[0] for limit in visible_limits)
        data_max = max(limit[1] for limit in visible_limits)
        lower = min(0.0, data_min)
        span = max(data_max - lower, abs(data_max) * 0.10, 0.02)
        upper = data_max + max(span * top_margin, 0.02)
        if upper <= lower:
            upper = lower + 0.1
        return lower, upper

    def _resolve_corr_rsd_ylim(
        self,
        stage_dfs: dict[str, pd.DataFrame],
        stage_oof_dfs: dict[str, pd.DataFrame] | None = None,
        top_margin: float = 0.32,
    ) -> tuple[float, float] | None:
        """Resolve a QC RSD y-axis range with room for top annotations."""
        rsd_arrays = self._collect_corr_rsd_series(stage_dfs, stage_oof_dfs)
        return self._resolve_corr_rsd_ylim_from_values(
            rsd_arrays=rsd_arrays,
            top_margin=top_margin,
        )

    def _resolve_dashboard_corr_rsd_ylim(
        self,
        results_store: dict[str, dict[str, Any]],
    ) -> tuple[float, float] | None:
        """
        Resolve a shared QC RSD y-axis range for all correction candidates.
        """
        all_rsd_arrays: list[np.ndarray] = []
        for result in results_store.values():
            stage_dfs = result.get("stage_dfs", {})
            stage_oof_dfs = result.get("stage_oof_dfs", {})
            all_rsd_arrays.extend(
                self._collect_corr_rsd_series(stage_dfs, stage_oof_dfs)
            )

        if not all_rsd_arrays:
            return None

        return self._resolve_corr_rsd_ylim_from_values(all_rsd_arrays)

    def plot_corr_rsd(
        self,
        stage_dfs: dict[str, pd.DataFrame],
        stage_oof_dfs: dict[str, pd.DataFrame],
        ax: plt.Axes | None = None,
        show_legend: bool = True,
        y_limits: tuple[float, float] | None = None,
        article_compact: bool = False,
    ) -> plt.Axes:
        """Plot dual-mode RSD boxplots with dynamic width and annotations."""
        box_data = []
        positions = []
        box_colors = []
        box_styles = []
        tick_pos = []
        tick_labels = []
        medians_text = []
        legend_artist = None

        c_base = pu.get_equivalent_hex("tab:gray", alpha=1.0)
        c_cv = pu.get_equivalent_hex(pu.PRIMARY_ACCENT_COLOR, alpha=0.33)
        c_full = pu.get_equivalent_hex(pu.PRIMARY_ACCENT_COLOR, alpha=1.0)

        # Retrieve the key of the final stage to mark the selection metric
        stage_keys = list(stage_dfs.keys())
        last_stage_key = stage_keys[-1] if stage_keys else None

        orig_df = stage_dfs.get("Original")
        if orig_df is not None:
            orig_rsd = self.payload.extract_qc_rsd_series(orig_df)
            box_data.append(orig_rsd.values)
            positions.append(1.0)
            box_colors.append(c_base)
            box_styles.append("-")
            tick_pos.append(1.0)
            tick_labels.append("Before\ncorrection")
            medians_text.append(
                f"Before correction: {orig_rsd.median() * 100:.2f}%"
            )

        current_x = 2.6  # Adjusted starting position for wider spacing
        for stage_name, df in stage_dfs.items():
            if stage_name == "Original":
                continue

            clean_name = stage_name.replace("\n", " ")
            has_cv = stage_name in stage_oof_dfs
            full_rsd = self.payload.extract_qc_rsd_series(df)
            is_last = stage_name == last_stage_key

            if has_cv:
                cv_rsd = self.payload.extract_qc_rsd_series(
                    stage_oof_dfs[stage_name]
                )
                box_data.extend([cv_rsd.values, full_rsd.values])

                # Widened symmetrical offset for fatter boxes (0.28 vs 0.22)
                positions.extend([current_x - 0.28, current_x + 0.28])

                box_colors.extend([c_cv, c_full])
                box_styles.extend(["--", "-"])

                prefix = "* " if is_last else ""
                medians_text.append(
                    f"{clean_name} (OOF): {cv_rsd.median() * 100:.2f}%"
                )
                medians_text.append(
                    f"{prefix}{clean_name} (Full): "
                    f"{full_rsd.median() * 100:.2f}%"
                )
            else:
                box_data.append(full_rsd.values)
                positions.append(current_x)
                box_colors.append(c_full)
                box_styles.append("-")

                # Append asterisk strictly to the global model metric.
                prefix = "* " if is_last else ""
                medians_text.append(
                    f"{prefix}{clean_name} (Full): "
                    f"{full_rsd.median() * 100:.2f}%"
                )

            tick_pos.append(current_x)
            formatted_label = stage_name.replace(" ", "\n")
            tick_labels.append(formatted_label)
            current_x += 1.6  # Adjusted step for wider boxes

        if ax is None:
            try:
                import patchworklib as pw
            except ImportError:
                raise ImportError("patchworklib is required for this plot.")
            pw.clear()
            fig_width = max(4.0, len(stage_dfs) * 1.2 + 2)
            current_ax = pw.Brick(figsize=(fig_width, 4.0), label="rsd_box")
        else:
            current_ax = ax

        box_linewidth = pu.DEFAULT_AXIS_LINEWIDTH
        median_linewidth = pu.DEFAULT_AXIS_LINEWIDTH
        box_width = 0.38 if article_compact else 0.50
        bp = current_ax.boxplot(
            box_data,
            positions=positions,
            widths=box_width,
            patch_artist=True,
            showfliers=False,
        )

        for i in range(len(box_data)):
            bp["boxes"][i].set_facecolor(box_colors[i])
            bp["boxes"][i].set_edgecolor("k")
            bp["boxes"][i].set_linewidth(box_linewidth)
            bp["boxes"][i].set_linestyle(box_styles[i])

            bp["medians"][i].set_color("k")
            bp["medians"][i].set_linewidth(median_linewidth)
            bp["medians"][i].set_linestyle(box_styles[i])

            for j in range(2):
                idx = i * 2 + j
                bp["whiskers"][idx].set_color("k")
                bp["whiskers"][idx].set_linewidth(box_linewidth)
                bp["whiskers"][idx].set_linestyle(box_styles[i])

                bp["caps"][idx].set_color("k")
                bp["caps"][idx].set_linewidth(box_linewidth)
                bp["caps"][idx].set_linestyle(box_styles[i])

        current_ax.set_xticks(tick_pos)
        current_ax.set_xticklabels(tick_labels)

        if show_legend:
            from matplotlib.patches import Patch

            legend_elements = [
                Patch(
                    facecolor=c_base,
                    edgecolor="k",
                    linewidth=box_linewidth,
                    label="Baseline",
                ),
                Patch(
                    facecolor=c_cv,
                    edgecolor="k",
                    linewidth=box_linewidth,
                    linestyle="--",
                    label="OOF model",
                ),
                Patch(
                    facecolor=c_full,
                    edgecolor="k",
                    linewidth=box_linewidth,
                    label="Full model",
                ),
            ]
            if not stage_oof_dfs:
                legend_elements = [
                    item
                    for item in legend_elements
                    if item.get_label() != "OOF model"
                ]
            current_ax.legend(handles=legend_elements)
            legend_artist = self._format_single_legend(
                ax=current_ax,
                group_title="Correction evaluation",
                # Resolve the legend first, then let the annotation allocator
                # choose a non-overlapping free region around that result.
                loc="best",
                bbox_to_anchor=None,
                max_item_rows=6,
            )

        resolved_y_limits = y_limits or self._resolve_corr_rsd_ylim(
            stage_dfs=stage_dfs,
            stage_oof_dfs=stage_oof_dfs,
        )
        if resolved_y_limits is not None:
            current_ax.set_ylim(*resolved_y_limits)

        if article_compact:
            # Keep every evaluated stage. Selecting only the first and last
            # values hid the intra-batch result whenever an inter-batch stage
            # was also available.
            compact_lines = list(dict.fromkeys(medians_text))
            compact_lines = [
                line.replace("Before correction", "Before")
                .replace("Intra-batch corrected", "Intra")
                .replace("Inter-batch corrected", "Inter")
                .replace(" (Global)", " Global")
                for line in compact_lines
            ]
            annot_text = "Median QC-RSD\n" + "\n".join(compact_lines)
        else:
            annot_text = "Median QC RSD:\n" + "\n".join(medians_text)
        self._apply_standard_format(
            current_ax, ylabel="QC RSD (%)", append_stage=False
        )
        pu.change_axis_format(current_ax, "percentage", "y")
        al.add_auto_annotation(
            ax=current_ax,
            text=annot_text,
            legend=legend_artist,
            fontsize=pu.DEFAULT_ANNOTATION_FONTSIZE,
            bbox=pu.ai_ready_text_bbox(pad=0.25 if article_compact else 0.4),
        )

        return current_ax

    def plot_featurewise_qc_rsd_improvement_ecdf(
        self,
        result: dict[str, Any],
        ax: plt.Axes | None = None,
        article_compact: bool = False,
    ) -> plt.Axes:
        """Plot ECDF of paired feature-wise QC-RSD relative improvement."""
        try:
            import patchworklib as pw
        except ImportError:
            raise ImportError("patchworklib is required for this plot.")

        current_ax = (
            pw.Brick(figsize=(4.0, 4.0), label="featurewise_qc_rsd_ecdf")
            if ax is None
            else ax
        )

        raw_values = result.get("featurewise_qc_rsd_improvement_values")
        values = pd.Series(raw_values, dtype=float).replace(
            [np.inf, -np.inf], np.nan
        )
        values = values.dropna()
        if values.empty:
            current_ax.text(
                0.5,
                0.5,
                "No paired QC-RSD values",
                transform=current_ax.transAxes,
                ha="center",
                va="center",
                fontsize=pu.DEFAULT_ANNOTATION_FONTSIZE,
                bbox=pu.ai_ready_text_bbox(),
                zorder=10,
            )
            self._apply_standard_format(
                current_ax,
                title="Feature-wise QC-RSD Improvement",
                xlabel="Feature-wise QC-RSD relative improvement",
                ylabel="Cumulative feature fraction",
                append_stage=False,
            )
            return current_ax

        sorted_values = np.sort(values.to_numpy(dtype=float))
        cumulative = np.arange(1, sorted_values.size + 1) / sorted_values.size
        current_ax.step(
            sorted_values,
            cumulative,
            where="post",
            color=pu.get_equivalent_hex(pu.PRIMARY_ACCENT_COLOR, alpha=1.0),
            linewidth=1.1 if article_compact else 1.8,
        )
        current_ax.axvline(
            0.0,
            color="0.35",
            linestyle="--",
            linewidth=0.6 if article_compact else 1.0,
            zorder=2,
        )
        current_ax.axhline(
            0.5,
            color="0.70",
            linestyle=":",
            linewidth=0.6 if article_compact else 1.0,
            zorder=1,
        )

        x_low, x_high = np.nanpercentile(sorted_values, [1.0, 99.0])
        x_span = max(float(x_high - x_low), 0.1)
        current_ax.set_xlim(
            float(x_low - x_span * 0.08), float(x_high + x_span * 0.08)
        )
        current_ax.set_ylim(0.0, 1.02)

        featurewise_score = su.finite_or_nan(
            result.get("featurewise_qc_rsd_improvement_score")
        )
        featurewise_median = su.finite_or_nan(
            result.get("featurewise_qc_rsd_improvement_median")
        )
        note_lines = []
        if np.isfinite(featurewise_score):
            note_lines.append(
                f"Score: {featurewise_score:.3f}"
                if article_compact
                else f"Winsorized score: {featurewise_score:.3f}"
            )
        if np.isfinite(featurewise_median):
            note_lines.append(
                f"Median: {featurewise_median:.1%}"
                if article_compact
                else f"Median improvement: {featurewise_median:.1%}"
            )
        self._apply_standard_format(
            current_ax,
            title="Feature-wise QC-RSD Improvement",
            xlabel="Feature-wise QC-RSD relative improvement",
            ylabel="Cumulative feature fraction",
            append_stage=False,
        )
        pu.change_axis_format(current_ax, "percentage", "x")
        if note_lines:
            al.add_auto_annotation(
                ax=current_ax,
                text="\n".join(note_lines),
                occupancy_arrays=[np.column_stack((sorted_values, cumulative))],
                fontsize=pu.DEFAULT_ANNOTATION_FONTSIZE,
                color="0.25",
                bbox=pu.ai_ready_text_bbox(
                    pad=0.25 if article_compact else 0.4
                ),
            )
        return current_ax

    @staticmethod
    def heldout_qc_pairs(
        result: dict[str, Any],
    ) -> tuple[np.ndarray, float, int] | None:
        """Read observed pairs in percent and weight improvement on the original
        support.

        The scorer averages folds within batches, batches within features, then
        features. Incomplete predictions stay in the denominator but have no
        plotted OOF value. Never reconstruct an observed value from clipped
        gain.
        """
        gain = result.get("heldout_qc_gain") or {}
        if (
            result.get("selection_mode") == "full_fallback"
            or gain.get("status") != "available"
        ):
            return None
        data = pd.DataFrame(gain.get("feature_evidence"))
        keys = ["raw_qc_rsd", "heldout_qc_rsd"]
        if data.empty or not {"feature_id", "batch", *keys}.issubset(data):
            return None
        pairs = data[keys].to_numpy(dtype=float)
        valid = (
            np.isfinite(pairs).all(axis=1)
            & (pairs[:, 0] > 0)
            & (pairs[:, 1] >= 0)
        )
        if "complete_prediction" in data:
            valid &= data["complete_prediction"].eq(True).to_numpy()
        if not valid.any():
            return None
        data["improved"] = valid & (pairs[:, 1] < pairs[:, 0])
        by_batch = data.groupby(["feature_id", "batch"], sort=False)[
            "improved"
        ].mean()
        improved = by_batch.groupby(level=0, sort=False).mean().mean()
        return pairs[valid] * 100.0, float(improved), len(data)

    def plot_heldout_qc_pairs(self, evidence, ax):
        """Show matched raw and OOF QC-RSD for each feature, batch and fold."""
        from matplotlib.ticker import (
            LogLocator,
            MaxNLocator,
            NullLocator,
            StrMethodFormatter,
        )

        pairs, improved, total = evidence
        low, high = float(pairs.min()), float(pairs.max())
        # Positive percentages commonly span several decades. A measured
        # zero cannot appear on a logarithmic axis, so use linear axes then.
        use_log = low > 0 and high / low >= 20.0
        scale = "log" if use_log else "linear"
        lo, hi = (low / 1.25, high * 1.25) if use_log else (0.0, high * 1.06)
        extent = (lo, hi, lo, hi)
        cells = ax.hexbin(
            *pairs.T,
            xscale=scale,
            yscale=scale,
            gridsize=33,
            mincnt=1,
            extent=np.log10(extent) if use_log else extent,
            cmap=pu.custom_linear_cmap(
                ["white", pu.PRIMARY_ACCENT_COLOR], cmin=0.3
            ),
            linewidths=0,
            bins="log" if len(pairs) > 1 else None,
            zorder=2,
        )
        pu.mark_preserve_alpha(cells)
        ax.plot(
            [lo, hi],
            [lo, hi],
            "--",
            color=".25",
            linewidth=pu.DEFAULT_GUIDE_LINEWIDTH,
            zorder=3,
        )
        ax.set(xlim=(lo, hi), ylim=(lo, hi))
        self._apply_standard_format(
            ax,
            title="Correction of held-out QCs",
            xlabel="QC-RSD before correction (%)",
            ylabel="QC-RSD after out-of-fold\ncorrection (%)",
            append_stage=False,
        )
        for axis in (ax.xaxis, ax.yaxis):
            if use_log:
                ticks = LogLocator(subs=(1, 2, 5), numticks=100).tick_values(
                    lo, hi
                )
                ticks = ticks[(ticks >= lo) & (ticks <= hi)]
                if len(ticks) > 5:
                    ticks = ticks[:: int(np.ceil(len(ticks) / 5))]
                axis.set_ticks(ticks)
                axis.set_minor_locator(NullLocator())
                axis.set_major_formatter(StrMethodFormatter("{x:g}"))
            else:
                axis.set_major_locator(MaxNLocator(nbins=4))
        note = f"Weighted proportion\nimproved = {improved:.1%}"
        if len(pairs) < total:
            note += f"\nComplete pairs = {len(pairs):,}/{total:,}"
        al.add_auto_annotation(
            ax=ax,
            text=note,
            occupancy_arrays=[pairs],
            expand_axes=False,
            fontsize=pu.DEFAULT_ANNOTATION_FONTSIZE,
            bbox=pu.ai_ready_text_bbox(pad=0.2),
        )
        return ax

    def plot_full_model_qc_performance(self, result, ax, show_legend=True):
        """Compare baseline and final Full metrics from the candidate's saved
        evidence.
        """
        from matplotlib.patches import Patch

        rsd = result.get("stage_qc_rsd") or {}
        final_stage = next(
            (name for name in reversed(rsd) if name != "Original"), None
        )
        metrics = (
            (rsd.get("Original"), rsd.get(final_stage), 100.0),
            (
                result.get("d_ratio_baseline"),
                result.get("d_ratio_current_full"),
                1.0,
            ),
        )
        colors = ("tab:gray", pu.PRIMARY_ACCENT_COLOR)
        edge = {"color": "black", "linewidth": pu.DEFAULT_AXIS_LINEWIDTH}
        for i, (baseline, full, scale) in enumerate(metrics):
            for value, off, color in zip(
                (baseline, full), (-0.18, 0.18), colors
            ):
                array = np.asarray([] if value is None else value, dtype=float)
                array = array[np.isfinite(array)] * scale
                if array.size:
                    ax.boxplot(
                        array,
                        positions=[i + off],
                        widths=0.29,
                        patch_artist=True,
                        showfliers=False,
                        manage_ticks=False,
                        boxprops={
                            "facecolor": color,
                            "edgecolor": "black",
                            "linewidth": pu.DEFAULT_AXIS_LINEWIDTH,
                        },
                        medianprops=edge,
                        whiskerprops=edge,
                        capprops=edge,
                    )
        self._apply_standard_format(
            ax,
            title="Full-model QC performance",
            xlabel="",
            ylabel="QC-RSD or D-ratio (%)",
            append_stage=False,
        )
        ax.set_xticks([0.0, 1.0], ["QC-RSD", "D-ratio"])
        ax.set_xlim(-0.5, 1.5)
        if not ax.patches:
            ax.text(
                0.5,
                0.5,
                "No supported QC metrics",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
        if show_legend:
            legend = ax.legend(
                handles=[
                    Patch(
                        facecolor=color,
                        edgecolor="k",
                        linewidth=pu.DEFAULT_AXIS_LINEWIDTH,
                        label=label,
                    )
                    for color, label in zip(colors, ("Baseline", "Full model"))
                ],
                fontsize=pu.DEFAULT_LEGEND_FONTSIZE,
            )
            legend.get_frame().set_edgecolor("black")
            legend.get_frame().set_linewidth(pu.DEFAULT_AXIS_LINEWIDTH)
        return ax

    @staticmethod
    def paired_oof_values(result: dict[str, Any]) -> dict[str, np.ndarray]:
        """Read the exact matched features used for agreement scoring."""
        constraint = result.get("oof_constraint") or {}
        evidence = constraint.get("feature_evidence")
        if (
            result.get("selection_mode") == "full_fallback"
            or constraint.get("status") != "available"
            or not evidence
        ):
            return {}
        data = pd.DataFrame(evidence)
        values = {}
        for metric, label, factor in (
            ("qc_rsd", "QC-RSD", 100.0),
            ("d_ratio", "D-ratio", 1.0),
        ):
            keys = [f"full_{metric}", f"oof_{metric}"]
            if not {"paired", *keys}.issubset(data):
                continue
            pairs = (
                data.loc[data["paired"].eq(True), keys].to_numpy(dtype=float)
                * factor
            )
            pairs = pairs[np.isfinite(pairs).all(axis=1)]
            if pairs.size:
                values[label] = pairs
        return values

    def plot_paired_oof_values(self, pairs, ax):
        """Compare per-feature OOF/Full ratios, retaining genuine zero OOF
        values.
        """
        from matplotlib.ticker import (
            FixedLocator,
            LogLocator,
            MaxNLocator,
            NullLocator,
            StrMethodFormatter,
        )

        edge = {"color": "black", "linewidth": pu.DEFAULT_AXIS_LINEWIDTH}
        ax.axhline(
            1.0,
            linestyle="--",
            color=".25",
            linewidth=pu.DEFAULT_GUIDE_LINEWIDTH,
            zorder=0,
        )
        labels = []
        for i, (label, values) in enumerate(pairs.items()):
            full, held = values.T
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                ratios = held / full
            ratios = ratios[(full > 0) & (held >= 0) & np.isfinite(ratios)]
            if ratios.size:
                # Use the same Tukey whiskers as the Full panel. Keep all
                # observations in the quantiles, including extreme ratios
                # from near-zero Full estimates, but omit flier markers.
                ax.boxplot(
                    ratios,
                    positions=[i],
                    widths=0.48,
                    manage_ticks=False,
                    patch_artist=True,
                    showfliers=False,
                    boxprops={
                        "facecolor": pu.get_equivalent_hex(
                            pu.PRIMARY_ACCENT_COLOR, alpha=0.40
                        ),
                        "edgecolor": "black",
                        "linewidth": pu.DEFAULT_AXIS_LINEWIDTH,
                    },
                    medianprops=edge,
                    whiskerprops=edge,
                    capprops=edge,
                )
                median = float(np.median(ratios))
                value = (
                    f"{median:.2f}"
                    if median == 0 or 0.01 <= median < 1000
                    else f"{median:.2g}"
                )
                label += f"\nMedian {value}×"
            else:
                label += "\nUndefined"
            if len(ratios) != len(full):
                label += f"\n{len(ratios)}/{len(full)} defined"
            labels.append(label)
        self._apply_standard_format(
            ax,
            title="Full/OOF agreement",
            xlabel="",
            ylabel="Out-of-fold / full-model ratio",
            append_stage=False,
        )
        ax.set_xticks(range(len(labels)), labels)
        ax.set_xlim(-0.55, len(labels) - 0.45)
        bottom, top = ax.dataLim.intervaly
        if bottom > 0 and top > 1.5 * bottom:
            ax.set_yscale("log", base=2)
            # Powers of two alone can leave just one or two labeled ticks.
            # Keep the equality line labeled when the boxes lie near 1.
            if top / bottom <= 4:
                ticks = MaxNLocator(
                    nbins=5, steps=[1, 2, 2.5, 5, 10]
                ).tick_values(bottom, top)
                ticks = ticks[(ticks >= bottom) & (ticks <= top)]
                ax.yaxis.set_major_locator(
                    FixedLocator(np.union1d(ticks, [1.0]))
                )
            else:
                ax.yaxis.set_major_locator(LogLocator(base=2, numticks=6))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        else:
            ax.set_ylim(bottom=0.0)
        return ax

    @staticmethod
    def paired_oof_box_stats(result: dict[str, Any]) -> list[dict]:
        """Read saved OOF-minus-Full quantiles in percentage points."""
        constraint = result.get("oof_constraint") or {}
        if (
            result.get("selection_mode") == "full_fallback"
            or constraint.get("status") != "available"
        ):
            return []
        deltas = constraint.get("directional_deltas") or {}
        boxes = []
        for metric, label in (("qc_rsd", "QC-RSD"), ("d_ratio", "D-ratio")):
            saved = deltas.get(metric) or {}
            box = {
                key: su.finite_or_nan(saved.get(quantile))
                for key, quantile in (
                    ("whislo", "q10"),
                    ("q1", "q25"),
                    ("med", "median"),
                    ("q3", "q75"),
                    ("whishi", "q90"),
                )
            }
            if all(np.isfinite(list(box.values()))):
                boxes.append({"label": label, **box})
        return boxes

    def plot_paired_oof_differences(self, boxes, constraint, ax):
        """Display signed differences on exactly the feature pairs used by the
        scorer.
        """
        ax.axhline(0.0, linestyle="--", color="0.4", linewidth=0.7, zorder=0)
        ax.bxp(
            boxes,
            widths=0.40,
            patch_artist=True,
            showfliers=False,
            boxprops={
                "facecolor": pu.get_equivalent_hex(
                    pu.PRIMARY_ACCENT_COLOR, alpha=0.5
                ),
                "edgecolor": "black",
                "linewidth": pu.DEFAULT_AXIS_LINEWIDTH,
            },
            medianprops={
                "color": "black",
                "linewidth": pu.DEFAULT_AXIS_LINEWIDTH,
            },
            whiskerprops={
                "color": "black",
                "linewidth": pu.DEFAULT_AXIS_LINEWIDTH,
            },
            capprops={"color": "black", "linewidth": pu.DEFAULT_AXIS_LINEWIDTH},
            manage_ticks=False,
        )
        ax.set_xticks(range(1, len(boxes) + 1))
        ax.set_xticklabels([box["label"] for box in boxes])
        ax.set_xlim(0.4, len(boxes) + 0.6)
        paired = constraint.get("paired_feature_count")
        expected = constraint.get("expected_feature_count")
        title = "Full/OOF agreement"
        if paired is not None and expected is not None:
            title += f"\n{paired}/{expected} features paired"
        self._apply_standard_format(
            ax,
            title=title,
            xlabel="Whiskers span P10–P90",
            ylabel="OOF − Full (percentage points)",
            append_stage=False,
        )
        return ax

    def plot_canonical_d_ratio_distribution(
        self,
        result: dict[str, Any],
        ax: plt.Axes,
        show_legend: bool = True,
        box_width_fraction: float | None = None,
    ) -> plt.Axes:
        """Show stored feature-wise canonical D-ratios by evaluation stage."""
        from matplotlib.patches import Patch

        stages = (
            ("Before", "d_ratio_baseline", "tab:gray", "-"),
            (
                "Full",
                "d_ratio_current_full",
                pu.PRIMARY_ACCENT_COLOR,
                "-",
            ),
        )
        data = []
        labels = []
        colors = []
        styles = []
        legend_artist = None
        for label, key, color, style in stages:
            values = result.get(key)
            if values is None:
                continue
            values = (
                pd.Series(values, dtype=float)
                .replace([np.inf, -np.inf], np.nan)
                .dropna()
            )
            if values.empty:
                continue
            data.append(values.to_numpy(dtype=float))
            labels.append(label)
            colors.append(pu.get_equivalent_hex(color, alpha=1.0))
            styles.append(style)

        if not data:
            ax.text(
                0.5,
                0.5,
                "No valid D-ratio values",
                transform=ax.transAxes,
                ha="center",
                va="center",
            )
        else:
            positions = [1.0 if label == "Before" else 2.6 for label in labels]
            x_limits = (min(positions) - 0.5, max(positions) + 0.5)
            # Match the fraction of the plotting area occupied by an RSD
            # box, including when that panel has both intra/inter stages.
            box_width = (
                0.38
                if box_width_fraction is None
                else box_width_fraction * (x_limits[1] - x_limits[0])
            )
            box = ax.boxplot(
                data,
                positions=positions,
                widths=box_width,
                patch_artist=True,
                showfliers=False,
            )
            for patch, color, style in zip(box["boxes"], colors, styles):
                patch.set_facecolor(color)
                patch.set_edgecolor("k")
                patch.set_linestyle(style)
                patch.set_linewidth(pu.DEFAULT_AXIS_LINEWIDTH)
            for median in box["medians"]:
                median.set_color("k")
                # Match the QC-RSD article boxplots: medians are slightly
                # heavier than box/whisker outlines while the axes remain at
                # the shared publication linewidth.
                median.set_linewidth(
                    0.7
                    if box_width_fraction is None
                    else pu.DEFAULT_AXIS_LINEWIDTH
                )
            for artist in [*box["whiskers"], *box["caps"]]:
                artist.set_color("k")
                artist.set_linewidth(pu.DEFAULT_AXIS_LINEWIDTH)
            ax.set_xticks(
                [1.0, 2.6], ["Before\ncorrection", "After\ncorrection"]
            )
            ax.set_xlim(*x_limits)
            ax.set_ylim(0.0, 100.0)
            if show_legend:
                handles = [
                    Patch(
                        facecolor=color,
                        edgecolor="k",
                        linewidth=pu.DEFAULT_AXIS_LINEWIDTH,
                        linestyle=style,
                        label=label,
                    )
                    for label, color, style in zip(labels, colors, styles)
                ]
                ax.legend(handles=handles)
                legend_artist = self._format_single_legend(
                    ax=ax,
                    group_title="Evaluation stage",
                    loc="best",
                    bbox_to_anchor=None,
                )
        self._apply_standard_format(
            ax,
            title="D-ratio\n(bounded distribution)",
            ylabel="Bounded D-ratio (%)",
            append_stage=False,
        )
        # Match the article boxplot panels: axis ticks/spines and all boxplot
        # artists use the same publication linewidth.
        for spine in ax.spines.values():
            if spine.get_visible():
                spine.set_linewidth(pu.DEFAULT_AXIS_LINEWIDTH)
        ax.tick_params(
            axis="both",
            width=pu.DEFAULT_AXIS_LINEWIDTH,
            length=2,
        )
        if data:
            medians = [
                f"{label}: {np.median(values):.2f}%"
                for label, values in zip(labels, data)
            ]
            al.add_auto_annotation(
                ax=ax,
                text="Median D-ratio\n" + "\n".join(medians),
                legend=legend_artist,
                fontsize=pu.DEFAULT_ANNOTATION_FONTSIZE,
                bbox=pu.ai_ready_text_bbox(pad=0.25),
                expand_axes=False,
            )
        return ax
