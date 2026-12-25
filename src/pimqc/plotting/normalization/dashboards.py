"""Dashboard composition and legends for normalization.

Standard dashboards, standalone legends, and retained experimental manuscript
layouts are assembled from the diagnostic and scorecard sibling modules.
"""

from __future__ import annotations

import textwrap

import matplotlib.pyplot as plt
from loguru import logger

from .. import plot_utils as pu


class NormalizationDashboardMixin:
    """Assemble standard and experimental normalization dashboards."""

    def plot_normalization_dashboard_legend(
        self,
        ax: plt.Axes,
        fontsize: float = pu.DEFAULT_LEGEND_FONTSIZE,
        title_fontsize: float = pu.DEFAULT_LEGEND_TITLE_FONTSIZE,
        article_compact: bool = False,
        layout_cols: int = 1,
        diagnostic_panels: set[str] | None = None,
        show_score_components: bool = True,
    ) -> plt.Axes | None:
        """Draw grouped score-component and stage legends for the dashboard."""
        import matplotlib.lines as mlines
        import matplotlib.patches as mpatches

        legend_linewidth = pu.DEFAULT_AXIS_LINEWIDTH
        line_width = pu.DEFAULT_GUIDE_LINEWIDTH
        marker_size = pu.DEFAULT_LEGEND_MARKER_SIZE
        score_cols, label_map, color_map = (
            self._normalization_score_component_style()
        )
        component_weights = self._normalization_component_weights()
        current_qc_reference = (
            label_map["rle_alignment_change_score"] == "Held-out QC alignment"
        )
        baseline_label = (
            r"Robust $\log_2$" if current_qc_reference else "Before Norm"
        )
        candidate_label = (
            self.payload.selection.get("selected_method") or "After Norm"
        )
        stage_names = {
            "Before Norm": baseline_label,
            "After Norm": candidate_label,
        }
        score_handles = [
            mpatches.Patch(
                facecolor=color_map[col],
                edgecolor="k",
                linewidth=legend_linewidth,
                label=f"{label_map[col]} ({component_weights[col]:.0%})",
            )
            for col in score_cols
            if component_weights.get(col, 0.0) > 0.0
        ]
        rle_handles = [
            mlines.Line2D(
                [],
                [],
                color=self.pal[stage],
                marker="o",
                linestyle="",
                markeredgecolor="k",
                markeredgewidth=legend_linewidth,
                markersize=marker_size,
                label=stage_names[stage],
            )
            for stage in ("Before Norm", "After Norm")
        ]
        variance_handles = [
            mlines.Line2D(
                [],
                [],
                color=self.pal["Before Norm"],
                linestyle="--",
                marker="o",
                linewidth=line_width,
                markersize=marker_size,
                label=baseline_label,
            ),
            mlines.Line2D(
                [],
                [],
                color=self.pal["After Norm"],
                linestyle="-",
                marker="o",
                linewidth=line_width,
                markersize=marker_size,
                label=candidate_label,
            ),
        ]
        distance_handles = [
            mlines.Line2D(
                [0],
                [0],
                color=self.pal["Before Norm"],
                marker="o",
                linestyle="",
                markeredgecolor="k",
                markeredgewidth=0.5 if article_compact else 0.25,
                markersize=marker_size,
                label=baseline_label,
            ),
            mlines.Line2D(
                [0],
                [0],
                color=self.pal["After Norm"],
                marker="o",
                linestyle="",
                markeredgecolor="k",
                markeredgewidth=0.5 if article_compact else 0.25,
                markersize=marker_size,
                label=candidate_label,
            ),
        ]

        legend_groups = []
        if show_score_components:
            legend_groups.append(
                ("Normalization score components", score_handles)
            )
        for panel, title, handles in (
            (
                "QC_Alignment",
                label_map["rle_alignment_change_score"] + " stages",
                rle_handles,
            ),
            (
                "QC_Variance",
                label_map["variance_stabilization_score"] + " stages",
                variance_handles,
            ),
            (
                "QC_Structure",
                label_map["qc_structure_change_score"] + " stages",
                distance_handles,
            ),
        ):
            if diagnostic_panels is None or panel in diagnostic_panels:
                legend_groups.append((title, handles))
        if not legend_groups:
            ax.set_visible(False)
            return None

        self._plot_grouped_standalone_legends(
            ax=ax,
            legend_groups=legend_groups,
            loc="upper left",
            start_bbox=(0.0, 1.0),
            row_gap=0.035,
            layout_cols=layout_cols,
            column_gap=0.035 if layout_cols > 1 else 0.12,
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

    def plot_normalization_article_legend(
        self,
        ax: plt.Axes,
        diagnostic_panels: set[str] | None = None,
        show_score_components: bool = True,
    ) -> plt.Axes | None:
        """
        Draw an experimental manuscript legend for normalization. This
        revision-oriented interface is excluded from the default pipeline.
        """
        return self.plot_normalization_dashboard_legend(
            ax=ax,
            fontsize=pu.ARTICLE_LEGEND_FONTSIZE,
            title_fontsize=pu.ARTICLE_LEGEND_TITLE_FONTSIZE,
            article_compact=True,
            layout_cols=1,
            diagnostic_panels=diagnostic_panels,
            show_score_components=show_score_components,
        )

    @staticmethod
    def _compose_normalization_panels(
        panels: list[object], max_columns: int
    ) -> object | None:
        """Pack available panels into rows without empty placeholder bricks."""
        if not panels:
            return None
        if len(panels) == 1:
            import patchworklib as pw

            return pw.Bricks({panels[0].get_label(): panels[0]})
        row_count = (len(panels) + max_columns - 1) // max_columns
        column_count = (len(panels) + row_count - 1) // row_count
        rows = []
        for start in range(0, len(panels), column_count):
            row = panels[start]
            for panel in panels[start + 1 : start + column_count]:
                row = row | panel
            rows.append(row)
        dashboard = rows[0]
        for row in rows[1:]:
            dashboard = dashboard / row
        return dashboard

    def plot_normalization_dashboard(self) -> object | None:
        """
        Combine score-aligned normalization diagnostics into a PW dashboard.
        """
        try:
            import patchworklib as pw
        except ImportError:
            logger.warning("patchworklib not found. Skipping dashboard.")
            return None

        pw.clear()

        auto_summary = self.payload.selection.get("candidate_results")
        is_auto = bool(auto_summary)
        layout_width = 13.7 if is_auto else 8.0
        panel_size = (
            pu.dashboard_brick_size(4.0, 4.0, 16.0)
            if is_auto
            else pu.dashboard_brick_size(
                4.0,
                4.0,
                layout_width,
                target_width=pu.TWO_BY_TWO_DASHBOARD_TARGET_WIDTH_IN,
            )
        )
        diagnostics = {}
        for label, draw in (
            ("QC_Alignment", self._plot_qc_rle_boxplot),
            ("QC_Variance", self._plot_qc_variance_stabilization),
            ("QC_Structure", self._plot_qc_structure_improvement),
            ("Sample_Structure", self._plot_sample_structure_preservation),
        ):
            panel = pw.Brick(figsize=panel_size, label=label)
            if label == "Sample_Structure":
                result = draw(ax_geom=panel, compact_style=True)
            else:
                result = draw(
                    ax=panel, show_legend=not is_auto, article_compact=True
                )
            if result is not None:
                if is_auto:
                    panel.set_title(
                        textwrap.fill(
                            panel.get_title(), width=19, break_long_words=False
                        ),
                        fontsize=pu.DEFAULT_TITLE_FONTSIZE,
                        fontweight=pu.DEFAULT_TITLE_WEIGHT,
                    )
                diagnostics[label] = panel

        if not is_auto:
            return self._compose_normalization_panels(
                list(diagnostics.values()), max_columns=2
            )

        summary_panels = []
        ax_auto = self.plot_normalization_score_summary(
            auto_summary=auto_summary,
            figsize=pu.dashboard_brick_size(5.0, 4.0, 12.3),
            show_legend=False,
        )
        if ax_auto is not None:
            summary_panels.append(ax_auto)

        ax_scorecard = pw.Brick(
            figsize=pu.dashboard_brick_size(4.8, 4.0, 12.3),
            label="Norm_Component_Scorecard",
        )
        scorecard = self.plot_normalization_component_scorecard(
            auto_summary=auto_summary, ax=ax_scorecard
        )
        if scorecard is not None and ax_scorecard.axison:
            summary_panels.append(ax_scorecard)
        else:
            ax_scorecard.set_visible(False)

        ax_legend = pw.Brick(
            figsize=pu.dashboard_brick_size(2.5, 4.0, 12.3),
            label="normalization_dashboard_legend",
        )
        legend = self.plot_normalization_dashboard_legend(
            ax=ax_legend,
            diagnostic_panels=set(diagnostics),
            show_score_components=ax_auto is not None,
            layout_cols=1,
            article_compact=True,
        )
        if legend is not None:
            summary_panels.append(legend)
        summary = self._compose_normalization_panels(
            summary_panels, max_columns=3
        )
        diagnostic_grid = self._compose_normalization_panels(
            list(diagnostics.values()), max_columns=4
        )
        if summary is not None and diagnostic_grid is not None:
            dashboard = pw.vstack(
                diagnostic_grid,
                summary,
                direction="t",
                margin=0.20,
                adjust_height=False,
            )
        else:
            dashboard = summary if summary is not None else diagnostic_grid
        if dashboard is None:
            return None
        if not hasattr(dashboard, "bricks_dict"):
            dashboard = pw.Bricks({dashboard.get_label(): dashboard})
        return dashboard

    def plot_normalization_article_dashboard(self) -> object | None:
        """Show AUTO selection and available score-aligned diagnostics.

        The first row shows ranking, component scores and shared legends.
        Four score-aligned diagnostics occupy the second row and consume
        saved plot inputs.
        """
        try:
            import patchworklib as pw
        except ImportError:
            logger.warning(
                "patchworklib not found. Skipping normalization article panel."
            )
            return None

        auto_summary = self.payload.selection.get("candidate_results")
        if not auto_summary:
            return None

        pw.clear()
        panel_height = pu.ARTICLE_PANEL_HEIGHT_IN
        summary_height = max(2.1, 0.28 * len(auto_summary) + 0.3)
        panel_size = pu.article_brick_size(1.45, panel_height)

        summary_ax = self.plot_normalization_score_summary(
            auto_summary=auto_summary,
            figsize=pu.article_brick_size(2.2, summary_height),
            show_legend=False,
        )
        if summary_ax is not None:
            self._apply_article_panel_format(
                summary_ax,
                title="Normalization score\ncontributions",
            )

        component_ax = pw.Brick(
            figsize=pu.article_brick_size(2.25, summary_height),
            label="article_normalization_component_scorecard",
        )
        scorecard = self.plot_normalization_component_scorecard(
            auto_summary=auto_summary, ax=component_ax
        )
        if scorecard is not None and component_ax.axison:
            self._apply_article_panel_format(
                component_ax, title="Component scores"
            )
        else:
            component_ax.set_visible(False)
            component_ax = None

        diagnostics = {}
        _, component_labels, _ = self._normalization_score_component_style()
        for key, label, component, draw in (
            (
                "QC_Alignment",
                "article_normalization_rle",
                "rle_alignment_change_score",
                self._plot_qc_rle_boxplot,
            ),
            (
                "QC_Variance",
                "article_normalization_variance",
                "variance_stabilization_score",
                self._plot_qc_variance_stabilization,
            ),
            (
                "QC_Structure",
                "article_normalization_structure",
                "qc_structure_change_score",
                self._plot_qc_structure_improvement,
            ),
            (
                "Sample_Structure",
                "article_normalization_sample_structure",
                "sample_structure_score",
                self._plot_sample_structure_preservation,
            ),
        ):
            panel = pw.Brick(figsize=panel_size, label=label)
            if key == "Sample_Structure":
                result = draw(ax_geom=panel, compact_style=True)
            else:
                result = draw(ax=panel, show_legend=False, article_compact=True)
            if result is None:
                continue
            title = textwrap.fill(
                component_labels[component], width=19, break_long_words=False
            )
            self._apply_article_panel_format(panel, title=title)
            diagnostics[key] = panel

        legend_ax = pw.Brick(
            figsize=pu.article_brick_size(1.55, summary_height),
            label="article_normalization_legend",
        )
        legend = self.plot_normalization_article_legend(
            ax=legend_ax,
            diagnostic_panels=set(diagnostics),
            show_score_components=summary_ax is not None,
        )
        previous_margin = pw.param.get("margin", 0.5)
        try:
            pw.param["margin"] = 0.12
            summary = self._compose_normalization_panels(
                [
                    panel
                    for panel in (summary_ax, component_ax, legend)
                    if panel is not None
                ],
                max_columns=3,
            )
            diagnostic_row = self._compose_normalization_panels(
                list(diagnostics.values()), max_columns=4
            )
            if summary is not None and diagnostic_row is not None:
                dashboard = pw.vstack(
                    diagnostic_row,
                    summary,
                    direction="t",
                    margin=0.20,
                    adjust_height=False,
                )
            else:
                dashboard = summary if summary is not None else diagnostic_row
            if dashboard is None:
                return None
            return self._finalize_article_dashboard(dashboard)
        finally:
            pw.param["margin"] = previous_margin
