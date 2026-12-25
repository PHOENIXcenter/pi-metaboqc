"""Dashboard composition and legends for signal correction.

Standard dashboards, standalone legends, candidate appendices, and retained
experimental manuscript layouts are assembled from sibling panel modules.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from loguru import logger
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from ...processing.correction.algorithms import _format_correction_method_label
from .. import plot_utils as pu
from ..sample_structure import plot_sample_structure_change_map

FitPredictCallable = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]
CorrectionModel = (
    RandomForestRegressor
    | TransformedTargetRegressor
    | Pipeline
    | FitPredictCallable
)


class CorrectionDashboardMixin:
    """Assemble standard and experimental correction dashboards."""

    def plot_correction_dashboard_legend(
        self,
        ax: plt.Axes,
        show_cv: bool = True,
        fontsize: float = pu.DEFAULT_LEGEND_FONTSIZE,
        title_fontsize: float = pu.DEFAULT_LEGEND_TITLE_FONTSIZE,
        article_compact: bool = False,
        include_oof_score: bool = True,
    ) -> plt.Axes:
        """Draw grouped score-component and correction-mode legends."""
        import matplotlib.patches as mpatches

        legend_linewidth = pu.DEFAULT_AXIS_LINEWIDTH

        score_handles = [
            mpatches.Patch(
                facecolor=color,
                edgecolor="k",
                linewidth=legend_linewidth,
                label=label,
            )
            for _, label, color in self._correction_component_styles(
                include_oof_score
            )
        ]

        mode_handles = [
            mpatches.Patch(
                facecolor=pu.get_equivalent_hex("tab:gray", alpha=1.0),
                edgecolor="k",
                linewidth=legend_linewidth,
                label="Baseline",
            )
        ]
        if show_cv:
            mode_handles.append(
                mpatches.Patch(
                    facecolor=pu.get_equivalent_hex(
                        pu.PRIMARY_ACCENT_COLOR, alpha=0.33
                    ),
                    edgecolor="k",
                    linewidth=legend_linewidth,
                    linestyle="--",
                    label="OOF model",
                )
            )
        mode_handles.append(
            mpatches.Patch(
                facecolor=pu.get_equivalent_hex(
                    pu.PRIMARY_ACCENT_COLOR, alpha=1.0
                ),
                edgecolor="k",
                linewidth=legend_linewidth,
                label="Full model",
            )
        )

        self._plot_grouped_standalone_legends(
            ax=ax,
            legend_groups=[
                ("Correction score components", score_handles),
                (
                    "Diagnostic evaluation stage"
                    if article_compact
                    else "QC metric evaluation stage",
                    mode_handles,
                ),
            ],
            loc="upper left",
            start_bbox=(0.0, 1.0),
            row_gap=0.04,
            max_item_rows=6,
            borderaxespad=0.0,
            handlelength=1.0 if article_compact else 1.8,
            handletextpad=0.3 if article_compact else 0.8,
            labelspacing=0.25 if article_compact else 0.5,
            borderpad=0.3 if article_compact else 0.4,
            fontsize=fontsize,
            title_fontsize=title_fontsize,
        )
        if article_compact:
            self._apply_article_legend_style(
                ax=ax,
                fontsize=fontsize,
                title_fontsize=title_fontsize,
            )
        return ax

    def plot_correction_article_legend(
        self,
        ax: plt.Axes,
        show_oof: bool,
        include_oof_score: bool = True,
    ) -> plt.Axes:
        """Draw an experimental manuscript legend for correction.

        This revision-oriented interface is excluded from the default pipeline.
        """
        return self.plot_correction_dashboard_legend(
            ax=ax,
            show_cv=show_oof,
            include_oof_score=include_oof_score,
            fontsize=pu.ARTICLE_LEGEND_FONTSIZE,
            title_fontsize=pu.ARTICLE_LEGEND_TITLE_FONTSIZE,
            article_compact=True,
        )

    def plot_correction_article_dashboard(
        self,
        results_store: dict[str, dict[str, Any]],
        selected_method: str,
    ) -> object | None:
        """
        Create a compact two-row correction manuscript dashboard.

        Selection and preservation use the saved AUTO metrics. Selected-method
        diagnostics share the standard dashboard's Full-model performance
        metrics.
        This interface is excluded from the default pipeline.
        """
        try:
            import patchworklib as pw
        except ImportError:
            logger.warning(
                "patchworklib not found. Skipping correction article panel."
            )
            return None

        all_results_store = results_store
        results_store = self._eligible_correction_results(
            results_store, context="correction article dashboard"
        )
        if selected_method not in results_store:
            return None

        pw.clear()
        selected_result = results_store[selected_method]
        panel_height = pu.ARTICLE_PANEL_HEIGHT_IN
        summary_height = max(panel_height, 0.28 * len(all_results_store) + 0.5)

        summary_ax = pw.Brick(
            figsize=pu.article_brick_size(1.85, summary_height),
            label="article_correction_summary",
        )
        self.plot_correction_score_summary(
            results_store=all_results_store,
            selected_method=selected_method,
            ax=summary_ax,
            show_legend=False,
        )
        self._apply_article_panel_format(
            summary_ax,
            title="Correction score\ncontributions",
        )

        component_ax = pw.Brick(
            figsize=pu.article_brick_size(2.4, summary_height),
            label="article_correction_component_scorecard",
        )
        self.plot_correction_component_scorecard(
            results_store, selected_method, component_ax
        )
        self._apply_article_panel_format(component_ax, title="Component scores")

        rsd_ax = pw.Brick(
            figsize=pu.article_brick_size(1.40, panel_height),
            label="article_correction_qc_rsd",
        )
        self.plot_corr_rsd(
            stage_dfs=selected_result["stage_dfs"],
            stage_oof_dfs={},
            ax=rsd_ax,
            show_legend=False,
            article_compact=True,
        )
        self._apply_article_panel_format(
            rsd_ax,
            title="Technical precision\n(QC-RSD distribution)",
        )

        d_ratio_ax = pw.Brick(
            figsize=pu.article_brick_size(1.40, panel_height),
            label="article_correction_d_ratio",
        )
        self.plot_canonical_d_ratio_distribution(
            result=selected_result,
            ax=d_ratio_ax,
            show_legend=False,
            box_width_fraction=0.38 / np.ptp(rsd_ax.get_xlim()),
        )
        self._apply_article_panel_format(
            d_ratio_ax,
            title="D-ratio\n(bounded distribution)",
        )

        sample_ax = pw.Brick(
            figsize=pu.article_brick_size(1.40, panel_height),
            label="article_correction_sample_structure",
        )
        plot_sample_structure_change_map(
            ax=sample_ax,
            diagnostics=selected_result.get("sample_structure", {}),
            title="Sample structure preservation",
            compact_style=True,
            stage="correction",
            view="pairs",
        )
        self._apply_article_panel_format(
            sample_ax,
            title="Sample structure\npreservation",
        )
        legend_ax = pw.Brick(
            figsize=pu.article_brick_size(1.40, summary_height),
            label="article_correction_legend",
        )
        self.plot_correction_article_legend(
            ax=legend_ax,
            show_oof=False,
            include_oof_score=self._uses_oof_score(results_store),
        )
        selection_row = summary_ax | component_ax | legend_ax
        diagnostic_row = rsd_ax | d_ratio_ax
        pairs = self.paired_oof_values(selected_result)
        boxes = [] if pairs else self.paired_oof_box_stats(selected_result)
        if pairs or boxes:
            agreement_ax = pw.Brick(
                figsize=pu.article_brick_size(1.40, panel_height),
                label="article_correction_oof_agreement",
            )
            if pairs:
                self.plot_paired_oof_values(pairs, agreement_ax)
            else:
                self.plot_paired_oof_differences(
                    boxes, selected_result["oof_constraint"], agreement_ax
                )
            self._apply_article_panel_format(
                agreement_ax, title=agreement_ax.get_title()
            )
            diagnostic_row = diagnostic_row | agreement_ax
        diagnostic_row = diagnostic_row | sample_ax
        return self._finalize_article_dashboard(selection_row / diagnostic_row)

    def plot_correction_dashboard(
        self,
        results_store: dict[str, dict[str, Any]],
        selected_method: str,
        include_auto_summary: bool = True,
    ) -> object | None:
        """Combine correction selection and selected-method diagnostics."""
        try:
            import patchworklib as pw
        except ImportError:
            raise ImportError("patchworklib is required for this plot.")

        pw.clear()
        all_results_store = results_store
        results_store = self._eligible_correction_results(
            results_store, context="correction dashboard"
        )
        if not results_store:
            return None

        row1 = None
        if include_auto_summary:
            layout_width = 12.3
            summary_height = max(4.0, 0.45 * len(all_results_store) + 0.4)
            summary_brick = pw.Brick(
                figsize=pu.dashboard_brick_size(
                    5.0, summary_height, layout_width
                ),
                label="correction_eval_summary",
            )
            self.plot_correction_score_summary(
                results_store=all_results_store,
                selected_method=selected_method,
                ax=summary_brick,
                show_legend=False,
            )
            component_brick = pw.Brick(
                figsize=pu.dashboard_brick_size(
                    4.8, summary_height, layout_width
                ),
                label="correction_component_scorecard",
            )
            self.plot_correction_component_scorecard(
                results_store, selected_method, component_brick
            )
            legend_brick = pw.Brick(
                figsize=pu.dashboard_brick_size(
                    2.5, summary_height, layout_width
                ),
                label="correction_dashboard_legend",
            )
            self.plot_correction_dashboard_legend(
                ax=legend_brick,
                show_cv=False,
                include_oof_score=self._uses_oof_score(results_store),
            )
            row1 = summary_brick | component_brick | legend_brick

        if selected_method not in results_store:
            return row1

        selected_result = results_store[selected_method]
        gain_evidence = self.heldout_qc_pairs(selected_result)
        pairs = self.paired_oof_values(selected_result)
        boxes = [] if pairs else self.paired_oof_box_stats(selected_result)
        layout_width = 12.3 if include_auto_summary else 8.0
        target_width = (
            pu.DASHBOARD_TARGET_WIDTH_IN
            if include_auto_summary
            else pu.TWO_BY_TWO_DASHBOARD_TARGET_WIDTH_IN
        )
        column_count = 2 + (
            int(gain_evidence is not None) + bool(pairs or boxes)
            if include_auto_summary
            else 0
        )
        panel_width = layout_width / column_count

        def diagnostic_panel(label):
            return pw.Brick(
                figsize=pu.dashboard_brick_size(
                    panel_width, 4.0, layout_width, target_width=target_width
                ),
                label=label,
            )

        precision = diagnostic_panel("selected_correction_qc_performance")
        self.plot_full_model_qc_performance(
            selected_result,
            precision,
            show_legend=not include_auto_summary,
        )
        panels = [precision]

        if gain_evidence is not None:
            gain = diagnostic_panel("selected_correction_heldout_gain")
            self.plot_heldout_qc_pairs(gain_evidence, gain)
            panels.append(gain)

        if pairs or boxes:
            agreement = diagnostic_panel("selected_correction_oof_agreement")
            if pairs:
                self.plot_paired_oof_values(pairs, agreement)
            else:
                self.plot_paired_oof_differences(
                    boxes, selected_result["oof_constraint"], agreement
                )
            panels.append(agreement)

        sample_structure = diagnostic_panel(
            "selected_correction_sample_structure"
        )
        plot_sample_structure_change_map(
            ax=sample_structure,
            diagnostics=selected_result.get("sample_structure", {}),
            title="Sample structure preservation",
            compact_style=True,
            stage="correction",
            view="pairs",
        )
        panels.append(sample_structure)

        def join_row(axes):
            row = axes[0]
            for ax in axes[1:]:
                row = row | ax
            return row

        if row1 is not None:
            return row1 / join_row(panels)
        return (
            join_row(panels[:2]) / join_row(panels[2:])
            if len(panels) == 4
            else join_row(panels)
        )

    def plot_correction_candidate_dashboard(
        self, results_store: dict[str, dict[str, Any]], selected_method: str
    ) -> object | None:
        """Compare saved Full-model QC-RSD and D-ratio across eligible
        candidates.
        """
        try:
            import patchworklib as pw
        except ImportError:
            raise ImportError("patchworklib is required for this plot.")

        pw.clear()
        results_store = self._eligible_correction_results(
            results_store, context="correction candidate dashboard"
        )
        if not results_store:
            return None

        def candidate_score(name: str) -> float:
            score = results_store[name].get("auto_score")
            try:
                numeric = float(score)
            except (TypeError, ValueError):
                return float("-inf")
            return numeric if np.isfinite(numeric) else float("-inf")

        ordered = sorted(
            results_store,
            key=lambda name: (
                -candidate_score(name),
                name,
            ),
        )
        layout_width = 12.3
        panel_width = layout_width / 2
        panel_height = max(2.8, 0.46 * (len(ordered) + 1))
        rsd_ax = pw.Brick(
            figsize=pu.dashboard_brick_size(
                panel_width, panel_height, layout_width
            ),
            label="candidate_qc_rsd_comparison",
        )
        d_ratio_ax = pw.Brick(
            figsize=pu.dashboard_brick_size(
                panel_width, panel_height, layout_width
            ),
            label="candidate_d_ratio_comparison",
        )
        d_ratio_ax.sharey(rsd_ax)

        def draw_comparison(
            ax: plt.Axes,
            rows: list[tuple[str, Any]],
            *,
            is_rsd: bool,
        ) -> None:
            values = []
            positions = []
            colors = []
            labels = []
            for row_number, (label, raw) in enumerate(rows):
                center = row_number + 1
                array = np.asarray([] if raw is None else raw, dtype=float)
                array = array[np.isfinite(array)]
                labels.append(label)
                if array.size:
                    values.append(array * (100.0 if is_rsd else 1.0))
                    positions.append(center)
                    colors.append(
                        pu.get_equivalent_hex(
                            "tab:gray"
                            if row_number == 0
                            else pu.PRIMARY_ACCENT_COLOR,
                            alpha=1.0,
                        )
                    )
                else:
                    ax.text(
                        0.50,
                        center,
                        "N/A",
                        transform=ax.get_yaxis_transform(),
                        ha="center",
                        va="top",
                    )
            if values:
                box = ax.boxplot(
                    values,
                    positions=positions,
                    widths=0.38,
                    patch_artist=True,
                    showfliers=False,
                    vert=False,
                    manage_ticks=False,
                )
                for patch, color in zip(box["boxes"], colors):
                    patch.set_facecolor(color)
                    patch.set_edgecolor("k")
                    patch.set_linewidth(pu.DEFAULT_AXIS_LINEWIDTH)
                for median in box["medians"]:
                    median.set_color("k")
            ax.set_yticks(range(1, len(rows) + 1), labels)
            ax.set_ylim(len(rows) + 0.6, 0.4)
            self._apply_standard_format(
                ax,
                title=(
                    "Full-model QC-RSD"
                    if is_rsd
                    else "Full-model bounded D-ratio"
                ),
                xlabel=("QC-RSD (%)" if is_rsd else "Bounded D-ratio (%)"),
                ylabel="Correction method" if is_rsd else "",
                append_stage=False,
            )
            ax.tick_params(
                axis="y",
                length=0,
                labelleft=is_rsd,
                labelsize=pu.DEFAULT_ANNOTATION_FONTSIZE,
            )

        baseline = results_store[ordered[0]]
        rsd_rows_data = [
            (
                "Baseline",
                baseline.get("stage_qc_rsd", {}).get("Original"),
            )
        ]
        d_ratio_rows_data = [("Baseline", baseline.get("d_ratio_baseline"))]
        for method in ordered:
            result = results_store[method]
            prefix = "* " if method == selected_method else ""
            method_label = _format_correction_method_label(method)
            full_stages = result.get("stage_qc_rsd", {})
            stages = result.get("stage_dfs") or full_stages
            final_stage = next(
                (name for name in reversed(stages) if name != "Original"),
                None,
            )
            suffix = (
                " (inter-batch)"
                if final_stage is not None
                and "inter-batch" in final_stage.replace("\n", " ").lower()
                else ""
            )
            label = prefix + method_label + suffix
            scored = (
                bool(result.get("explicit_selection"))
                or "auto_score" not in result
                or np.isfinite(candidate_score(method))
            )
            rsd_rows_data.append(
                (label, full_stages.get(final_stage) if scored else None)
            )
            d_ratio_rows_data.append(
                (label, result.get("d_ratio_current_full") if scored else None)
            )

        draw_comparison(rsd_ax, rsd_rows_data, is_rsd=True)
        draw_comparison(d_ratio_ax, d_ratio_rows_data, is_rsd=False)
        legend_brick = pw.Brick(
            figsize=pu.dashboard_brick_size(layout_width, 0.55, layout_width),
            label="correction_mode_legend",
        )
        self.plot_rsd_standalone_legend(
            ax=legend_brick,
            show_cv=False,
            loc="center",
            bbox_to_anchor=(0.5, 0.5),
            legend_cols=2,
        )
        previous_margin = pw.param.get("margin", 0.5)
        try:
            pw.param["margin"] = 0.10
            panels = rsd_ax | d_ratio_ax
            return panels / legend_brick
        finally:
            pw.param["margin"] = previous_margin
