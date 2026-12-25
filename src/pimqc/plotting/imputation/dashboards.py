"""Dashboard composition and experimental layouts for imputation.

Standard AUTO/fixed-method dashboards, appendix panels, standalone legends,
and retained experimental manuscript layouts are assembled here.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger

from .. import plot_utils as pu
from ...processing.imputation.methods import IMPUTATION_METHODS


class ImputationDashboardMixin:
    """Assemble standard and experimental imputation dashboards."""

    def _plot_mask_support_by_abundance(
        self,
        ax: plt.Axes,
    ) -> plt.Axes:
        """Compare the share of observed cells withheld in each abundance
        stratum.
        """
        plan = self.payload.evaluation_mask or {}
        strata = plan.get("strata", [])
        fields = {"observed_low", "observed_high", "masked_low", "masked_high"}
        if not strata or any(not fields.issubset(row) for row in strata):
            ax.axis("off")
            ax.text(
                0.5,
                0.5,
                "Abundance support unavailable",
                ha="center",
                va="center",
            )
            return ax
        labels = []
        rates = []
        for key, label in (("low", "≤Q25"), ("high", ">Q25")):
            observed = sum(row[f"observed_{key}"] for row in strata)
            masked = sum(row[f"masked_{key}"] for row in strata)
            labels.append(
                f"{label}\n{masked:,}/{observed:,}"
                if observed
                else f"{label}\nNo data"
            )
            rates.append(100 * masked / observed if observed else np.nan)
        bars = ax.bar(
            [0, 1],
            rates,
            color=[pu.PRIMARY_ACCENT_COLOR, "tab:gray"],
            width=0.6,
        )
        ax.set_xticks([0, 1], labels)
        finite_rates = [value for value in rates if np.isfinite(value)]
        ax.set_ylim(0, max(1.0, max(finite_rates, default=0) * 1.2))
        ax.bar_label(
            bars,
            labels=[
                f"{rate:.2f}%" if np.isfinite(rate) else "" for rate in rates
            ],
            padding=2,
            fontsize=pu.DEFAULT_AXIS_TICK_FONTSIZE,
        )
        strategy = {
            "random": "Random",
            "gmm_low_abundance": "Low-signal GMM",
        }.get(
            plan.get("strategy"),
            "Unspecified mask",
        )
        seed_label = f" · seed {plan['seed']}" if "seed" in plan else ""
        self._apply_standard_format(
            ax=ax,
            title=f"Mask by Feature Abundance\n{strategy}{seed_label}",
            xlabel=(
                "QC + actual-sample feature medians\nMasked / observed cells"
            ),
            ylabel="Observed cells withheld (%)",
            append_stage=False,
        )
        ax.grid(axis="y", color="0.88", linewidth=0.6)
        ax.set_axisbelow(True)
        return ax

    def _routing_brick(self, pw):
        """Show actual outcomes for eligible cells missing at imputation
        input.
        """
        routing = self.payload.missingness_routing
        completion = routing.get("completion") or {}
        by_role = (
            completion.get("delivery_by_role", {})
            if completion
            else routing.get("by_role", {})
        )
        if not by_role:
            return None
        counts = pd.DataFrame.from_dict(by_role, orient="index")
        columns = {
            "reconstruction": "Reconstructed",
            "left_censored": "Left-censored fill",
            "retained_na": "Retained NA",
        }
        if completion:
            columns = {
                "primary": "Primary fill",
                "fallback": "Fallback",
                "excluded_feature": "Feature excluded",
                "excluded_sample": "Sample excluded",
            }
        counts = counts.rename(index={"Subject": "Actual sample"})
        if completion:
            counts = (
                counts.reindex(columns=columns, fill_value=0)
                .fillna(0)
                .astype(int)
            )
        if not set(columns).issubset(counts.columns):
            return None
        counts = counts[list(columns)].rename(columns=columns)
        counts["Total"] = counts.sum(axis=1)
        ax = pw.Brick(
            figsize=(pu.DASHBOARD_TARGET_WIDTH_IN, 1.0),
            label="imputation_routing",
        )
        note = (
            "QC and actual-sample counts exclude artificial benchmark holdouts"
        )
        if "correction_reconstruction_count" in routing:
            note += (
                f"  ·  {routing['correction_reconstruction_count']:,} "
                "correction-induced gaps reconstructed"
            )
        pu.plot_audit_counts(
            ax,
            counts,
            "Sample role",
            "Outcomes for missing cells at imputation input",
            note,
        )
        patterns = routing.get("subject_original_by_pattern")
        if (
            completion
            or routing.get("policy") != "joint_tests"
            or patterns is None
        ):
            return ax

        labels = {
            "dual_rejection": "Both reject",
            "ks_only": "KS only",
            "cucconi_only": "Cucconi only",
            "dual_nonrejection": "Neither rejects",
            "undetermined": "Undetermined",
        }
        # Preserve categories from saved audits when their direction is unknown.
        for group in patterns:
            if group not in labels:
                labels[group] = "Discordant" if group == "discordant" else group
        actions = (
            pd.DataFrame.from_dict(patterns, orient="index")
            .reindex(index=list(labels), columns=list(columns))
            .fillna(0)
            .astype(int)
        )
        actions = actions.rename(index=labels, columns=columns)
        actions["Total"] = actions.sum(axis=1)
        ax_groups = pw.Brick(
            figsize=(pu.DASHBOARD_TARGET_WIDTH_IN, 1.9),
            label="imputation_subject_actions",
        )
        pu.plot_audit_counts(
            ax_groups,
            actions,
            "Test outcome",
            "Actions for original actual-sample gaps by test group",
            f"{actions['Total'].sum():,} original actual-sample gaps",
        )
        return ax / ax_groups

    def plot_imputation_routing_dashboard(self):
        """Render actual cell outcomes when no masked benchmark is available."""
        try:
            import patchworklib as pw
        except ImportError:
            return None
        pw.clear()
        return self._routing_brick(pw)

    def _resolve_article_benchmark_item(
        self,
        results_dict: dict[
            str, tuple[dict[str, float], np.ndarray, np.ndarray]
        ],
        selected_method: str,
    ) -> tuple[str, tuple[dict[str, float], np.ndarray, np.ndarray]] | None:
        """
        Return only the selected successful, nonempty masked benchmark.

        A missing or failed selected benchmark is not evidence for another
        method; use the same eligibility check as ImputationStageRunner.
        """
        selected_key = IMPUTATION_METHODS.canonicalize(
            selected_method, strict=False
        )
        for method_name, item in results_dict.items():
            if (
                IMPUTATION_METHODS.canonicalize(method_name, strict=False)
                == selected_key
            ):
                metrics, true_vals, pred_vals = item
                if (
                    metrics.get("status", "ok") != "ok"
                    or true_vals is None
                    or pred_vals is None
                    or len(true_vals) == 0
                    or len(pred_vals) == 0
                ):
                    return None
                return method_name, item
        return None

    def plot_imputation_reconstruction_article_dashboard(
        self,
        results_dict: dict[
            str, tuple[dict[str, float], np.ndarray, np.ndarray]
        ],
        selected_method: str,
    ) -> object | None:
        """Experimental compact AUTO selection manuscript panel.

        This article-oriented interface is retained for manuscript revision
        workflows and is not used by the standard pipeline dashboard.
        """
        try:
            import patchworklib as pw
        except ImportError:
            logger.warning(
                "patchworklib not found. Skipping imputation article panel."
            )
            return None

        best_item = self._resolve_article_benchmark_item(
            results_dict, selected_method
        )
        if best_item is None:
            return None

        # Failed/final-fit-failed candidates remain in the Audit. Their stale
        # benchmark scores must not be shown as eligible AUTO candidates.
        renderable = {
            method: candidate
            for method, candidate in results_dict.items()
            if candidate[0].get("status", "ok") == "ok"
            and candidate[1] is not None
            and candidate[2] is not None
            and len(candidate[1]) > 0
            and len(candidate[2]) > 0
        }
        method_name, (metrics, true_vals, pred_vals) = best_item
        pw.clear()
        panel_height = pu.ARTICLE_PANEL_HEIGHT_IN

        summary_ax = pw.Brick(
            figsize=pu.article_brick_size(2.05, panel_height),
            label="article_imputation_summary",
        )
        self.plot_imputation_score_summary(
            results_dict=renderable,
            selected_method=selected_method,
            ax=summary_ax,
            show_legend=False,
        )
        self._apply_article_panel_format(
            summary_ax,
            title="Imputation score\ncontributions",
        )

        scatter_ax = pw.Brick(
            figsize=pu.article_brick_size(2.05, panel_height),
            label="article_imputation_masked_nrmse",
        )
        self._plot_nrmse_scatter(
            true_vals=true_vals,
            pred_vals=pred_vals,
            metrics=metrics,
            method_name=IMPUTATION_METHODS.display_name(method_name),
            compact_title=False,
            show_method_in_title=False,
            show_colorbar=False,
            article_compact=True,
            ax=scatter_ax,
        )
        self._apply_article_panel_format(
            scatter_ax,
            title="Masked reconstruction",
        )

        legend_ax = pw.Brick(
            figsize=pu.article_brick_size(1.40, panel_height),
            label="article_imputation_score_legend",
        )
        self.plot_imputation_article_score_legend(ax=legend_ax)
        return self._finalize_article_dashboard(
            summary_ax | scatter_ax | legend_ax
        )

    def plot_imputation_preservation_article_dashboard(
        self,
        results_dict: dict[
            str, tuple[dict[str, float], np.ndarray, np.ndarray]
        ],
        selected_method: str,
    ) -> object | None:
        """Experimental compact fidelity manuscript panel.

        This article-oriented interface is retained for manuscript revision
        workflows and is not used by the standard pipeline dashboard.
        """
        try:
            import patchworklib as pw
        except ImportError:
            logger.warning(
                "patchworklib not found. Skipping imputation article panel."
            )
            return None

        best_item = self._resolve_article_benchmark_item(
            results_dict, selected_method
        )
        if best_item is None:
            return None

        _, (metrics, true_vals, pred_vals) = best_item
        pw.clear()
        panel_height = pu.ARTICLE_PANEL_HEIGHT_IN

        density_ax = pw.Brick(
            figsize=pu.article_brick_size(2.05, panel_height),
            label="article_imputation_density",
        )
        self._plot_masked_distribution_fidelity(
            true_vals=true_vals,
            pred_vals=pred_vals,
            metrics=metrics,
            ax=density_ax,
            compact_title=False,
            article_compact=True,
            show_legend=False,
        )
        self._apply_article_panel_format(
            density_ax,
            title="Distribution fidelity\n(masked values)",
        )

        sample_ax = pw.Brick(
            figsize=pu.article_brick_size(2.05, panel_height),
            label="article_imputation_sample_structure",
        )
        self._plot_holdout_sample_structure(metrics, sample_ax)
        self._apply_article_panel_format(
            sample_ax,
            title="Sample structure preservation\n(masked evaluation)",
        )

        legend_ax = pw.Brick(
            figsize=pu.article_brick_size(1.40, panel_height),
            label="article_imputation_density_legend",
        )
        self.plot_imputation_article_density_legend(ax=legend_ax)
        return self._finalize_article_dashboard(
            density_ax | sample_ax | legend_ax
        )

    def plot_imputation_dashboard_legend(
        self,
        ax: plt.Axes,
        fontsize: float = pu.DEFAULT_LEGEND_FONTSIZE,
        title_fontsize: float = pu.DEFAULT_LEGEND_TITLE_FONTSIZE,
    ) -> plt.Axes:
        """Draw score-component and masked-density legends in one panel."""
        import matplotlib.lines as mlines
        import matplotlib.patches as mpatches

        score_handles = [
            mpatches.Patch(
                facecolor=spec.color,
                edgecolor="k",
                linewidth=pu.DEFAULT_AXIS_LINEWIDTH,
                label=f"{spec.label} ({spec.weight:.0%})",
            )
            for spec in self._imputation_score_components()
        ]
        density_handles = [
            mlines.Line2D(
                [],
                [],
                color="black",
                linestyle="--",
                linewidth=pu.DEFAULT_GUIDE_LINEWIDTH,
                label="Observed values before masking",
            ),
            mlines.Line2D(
                [],
                [],
                color=pu.PRIMARY_ACCENT_COLOR,
                linestyle="-",
                linewidth=pu.DEFAULT_GUIDE_LINEWIDTH,
                label="Predicted values",
            ),
        ]

        self._plot_grouped_standalone_legends(
            ax=ax,
            legend_groups=[
                *(
                    [("Imputation score components", score_handles)]
                    if score_handles
                    else []
                ),
                ("Masked-value density reference", density_handles),
            ],
            loc="upper left",
            start_bbox=(0.0, 1.0),
            row_gap=0.04,
            max_item_rows=6,
            borderaxespad=0.0,
            fontsize=fontsize,
            title_fontsize=title_fontsize,
        )
        return ax

    def plot_imputation_article_score_legend(self, ax: plt.Axes) -> plt.Axes:
        """Draw an experimental manuscript score legend.

        This revision-oriented interface is excluded from the default pipeline.
        """
        return self.plot_imputation_score_legend(
            ax=ax,
            fontsize=pu.ARTICLE_LEGEND_FONTSIZE,
            title_fontsize=pu.ARTICLE_LEGEND_TITLE_FONTSIZE,
            article_compact=True,
        )

    def plot_imputation_article_density_legend(self, ax: plt.Axes) -> plt.Axes:
        """Draw an experimental manuscript density legend.

        This revision-oriented interface is excluded from the default pipeline.
        """
        import matplotlib.lines as mlines

        ax.axis("off")
        density_handles = [
            mlines.Line2D(
                [],
                [],
                color="black",
                linestyle="--",
                linewidth=0.75,
                label="Observed values before masking",
            ),
            mlines.Line2D(
                [],
                [],
                color=pu.PRIMARY_ACCENT_COLOR,
                linestyle="-",
                linewidth=pu.DEFAULT_GUIDE_LINEWIDTH,
                label="Predicted values",
            ),
        ]
        ax.legend(handles=density_handles)
        self._format_single_legend(
            ax=ax,
            group_title="Masked-value density reference",
            loc="upper left",
            bbox_to_anchor=(0.0, 1.0),
            max_item_rows=6,
            borderaxespad=0.0,
            fontsize=pu.ARTICLE_LEGEND_FONTSIZE,
            title_fontsize=pu.ARTICLE_LEGEND_TITLE_FONTSIZE,
            handlelength=1.0,
            handletextpad=0.3,
            labelspacing=0.25,
            borderpad=0.3,
        )
        self._apply_article_legend_style(
            ax=ax,
            fontsize=pu.ARTICLE_LEGEND_FONTSIZE,
            title_fontsize=pu.ARTICLE_LEGEND_TITLE_FONTSIZE,
        )
        return ax

    def plot_imputation_auto_dashboard(
        self,
        results_dict: dict[
            str, tuple[dict[str, float], np.ndarray, np.ndarray]
        ],
        selected_method: str,
    ) -> object | None:
        """Show AUTO scores and the selected method's masked evaluation."""
        try:
            import patchworklib as pw
        except ImportError:
            logger.warning(
                "Module 'patchworklib' not found. Skipping dashboard."
            )
            return None

        if not results_dict:
            return None

        best_item = self._resolve_article_benchmark_item(
            results_dict, selected_method
        )
        if best_item is None:
            return None
        method_name, (metrics, true_vals, pred_vals) = best_item
        g_min = min(np.min(true_vals), np.min(pred_vals))
        g_max = max(np.max(true_vals), np.max(pred_vals))
        margin = (g_max - g_min) * 0.05 if g_max > g_min else 1.0
        shared_lims = (g_min - margin, g_max + margin)

        pw.clear()
        show_mask = (
            self.payload.evaluation_mask.get("strategy") == "gmm_low_abundance"
        )
        supported = self.payload.scorecard.get("supported_components")
        show_structure = supported is None or "sample_structure" in supported
        layout_width = 12.5 + 3.5 * int(show_mask)
        diagnostic_width = layout_width - 3.5 * int(show_mask)
        diagnostic_scale = diagnostic_width / (
            8.25 + 4.25 * int(show_structure)
        )
        ax_summary = pw.Brick(
            figsize=pu.dashboard_brick_size(4.4, 4.0, layout_width),
            label="imputation_score_summary",
        )
        self.plot_imputation_score_summary(
            results_dict=results_dict,
            selected_method=selected_method,
            ax=ax_summary,
        )
        ax_scorecard = pw.Brick(
            figsize=pu.dashboard_brick_size(4.5, 4.0, layout_width),
            label="imputation_scorecard",
        )
        self.plot_imputation_component_scorecard(
            results_dict=results_dict,
            selected_method=selected_method,
            ax=ax_scorecard,
        )
        ax_legend = pw.Brick(
            figsize=pu.dashboard_brick_size(3.6, 4.0, layout_width),
            label="imputation_dashboard_legend",
        )
        self.plot_imputation_dashboard_legend(ax=ax_legend)
        ax_best_scatter = pw.Brick(
            figsize=pu.dashboard_brick_size(
                4.0 * diagnostic_scale, 4.0, layout_width
            ),
            label="best_nrmse_scatter",
        )
        self._plot_nrmse_scatter(
            true_vals,
            pred_vals,
            metrics,
            method_name=IMPUTATION_METHODS.display_name(method_name),
            axis_lims=shared_lims,
            compact_title=False,
            show_method_in_title=False,
            article_compact=True,
            ax=ax_best_scatter,
        )

        ax_density = pw.Brick(
            figsize=pu.dashboard_brick_size(
                4.25 * diagnostic_scale, 4.0, layout_width
            ),
            label="imputation_masked_density",
        )
        self._plot_masked_distribution_fidelity(
            true_vals=true_vals,
            pred_vals=pred_vals,
            metrics=metrics,
            ax=ax_density,
            compact_title=False,
            article_compact=True,
        )
        top_row = ax_summary | ax_scorecard | ax_legend
        diagnostic_row = ax_best_scatter | ax_density
        if show_structure:
            ax_sample_structure = pw.Brick(
                figsize=pu.dashboard_brick_size(4.25, 4.0, layout_width),
                label="imputation_sample_structure_preservation",
            )
            self._plot_holdout_sample_structure(metrics, ax_sample_structure)
            diagnostic_row = diagnostic_row | ax_sample_structure
        if show_mask:
            ax_mask_support = pw.Brick(
                figsize=pu.dashboard_brick_size(3.5, 4.0, layout_width),
                label="imputation_mask_support",
            )
            self._plot_mask_support_by_abundance(ax=ax_mask_support)
            diagnostic_row = diagnostic_row | ax_mask_support

        dashboard = top_row / diagnostic_row
        return dashboard

    def plot_imputation_method_dashboard(
        self,
        metrics: dict[str, float],
        true_vals: np.ndarray,
        pred_vals: np.ndarray,
        method_name: str,
    ) -> object | None:
        """
        Create a fixed-method imputation dashboard without Auto score panels.
        """
        try:
            import patchworklib as pw
        except ImportError:
            logger.warning(
                "Module 'patchworklib' not found. Skipping dashboard."
            )
            return None

        if true_vals is None or pred_vals is None or len(true_vals) == 0:
            return None

        d_min = min(float(np.nanmin(true_vals)), float(np.nanmin(pred_vals)))
        d_max = max(float(np.nanmax(true_vals)), float(np.nanmax(pred_vals)))
        margin = (d_max - d_min) * 0.05 if d_max > d_min else 1.0
        shared_lims = (d_min - margin, d_max + margin)

        pw.clear()
        show_mask = self.payload.evaluation_mask.get(
            "strategy"
        ) == "gmm_low_abundance" and bool(
            self.payload.evaluation_mask.get("strata")
        )
        layout_width = 8.0 if show_mask else 12.0
        ax_scatter = pw.Brick(
            figsize=pu.dashboard_brick_size(4.0, 4.0, layout_width),
            label="method_nrmse_scatter",
        )
        self._plot_nrmse_scatter(
            true_vals,
            pred_vals,
            metrics,
            method_name=IMPUTATION_METHODS.display_name(method_name),
            axis_lims=shared_lims,
            compact_title=False,
            show_method_in_title=False,
            article_compact=True,
            ax=ax_scatter,
        )

        ax_density = pw.Brick(
            figsize=pu.dashboard_brick_size(4.0, 4.0, layout_width),
            label="method_masked_density",
        )
        self._plot_masked_distribution_fidelity(
            true_vals=true_vals,
            pred_vals=pred_vals,
            metrics=metrics,
            ax=ax_density,
            compact_title=False,
            article_compact=True,
            show_legend=True,
        )

        ax_sample_structure = pw.Brick(
            figsize=pu.dashboard_brick_size(4.0, 4.0, layout_width),
            label="method_sample_structure_preservation",
        )
        self._plot_holdout_sample_structure(metrics, ax_sample_structure)
        if show_mask:
            ax_mask = pw.Brick(
                figsize=pu.dashboard_brick_size(4.0, 4.0, layout_width),
                label="method_mask_support",
            )
            self._plot_mask_support_by_abundance(ax_mask)
            dashboard = (ax_scatter | ax_density) / (
                ax_sample_structure | ax_mask
            )
        else:
            dashboard = ax_scatter | ax_density | ax_sample_structure
        return dashboard

    def plot_imputation_nrmse_appendix_dashboard(
        self,
        results_dict: dict[
            str, tuple[dict[str, float], np.ndarray, np.ndarray]
        ],
        selected_method: str | None = None,
    ) -> object | None:
        """Assemble the candidate reconstruction appendix dashboard.

        Every candidate supplied by the caller is rendered.  Earlier versions
        special-cased four candidates and truncated larger candidate sets to
        six panels, which made methods such as MinProb and QRILC disappear
        from the audit figure when they were evaluated alongside the core
        reconstruction methods.  The layout now uses two columns for compact
        four-method panels and three columns for the full candidate set, with
        a final row padded by blank panels when necessary.
        """
        try:
            import patchworklib as pw
        except ImportError:
            logger.warning(
                "Module 'patchworklib' not found. Skipping dashboard."
            )
            return None

        if not results_dict:
            return None

        def _finite_metric(
            metrics: dict, key: str, default: float = float("nan")
        ) -> float:
            """Return a finite metric for deterministic candidate ordering."""
            try:
                value = float((metrics or {}).get(key, default))
            except (TypeError, ValueError):
                return default
            return value if np.isfinite(value) else default

        def _candidate_sort_key(item):
            metrics = item[1][0] or {}
            score = _finite_metric(metrics, "Auto_Score")
            nrmse = _finite_metric(metrics, "NRMSE_Total")
            return (
                0 if np.isfinite(score) else 1,
                -(score if np.isfinite(score) else 0.0),
                nrmse if np.isfinite(nrmse) else float("inf"),
                IMPUTATION_METHODS.display_name(item[0]),
            )

        sorted_items = sorted(results_dict.items(), key=_candidate_sort_key)
        # Keep failed or unsupported candidates in the dashboard as explicit
        # status panels.  Their arrays are intentionally unavailable, so only
        # successful candidates contribute to the shared scatter limits.
        valid_items = [
            item
            for item in sorted_items
            if (item[1][0] or {}).get("status", "ok") == "ok"
            and item[1][1] is not None
            and item[1][2] is not None
            and len(item[1][1]) > 0
            and len(item[1][2]) > 0
        ]
        if not sorted_items:
            return None
        if valid_items:
            g_min, g_max = float("inf"), float("-inf")
            for _, (_, true_vals, pred_vals) in valid_items:
                finite_true = np.asarray(true_vals, dtype=float)
                finite_pred = np.asarray(pred_vals, dtype=float)
                finite_true = finite_true[np.isfinite(finite_true)]
                finite_pred = finite_pred[np.isfinite(finite_pred)]
                if finite_true.size:
                    g_min = min(g_min, float(finite_true.min()))
                    g_max = max(g_max, float(finite_true.max()))
                if finite_pred.size:
                    g_min = min(g_min, float(finite_pred.min()))
                    g_max = max(g_max, float(finite_pred.max()))
            if not np.isfinite(g_min) or not np.isfinite(g_max):
                valid_items = []
        # Keep status-only panels visible even if every candidate lacks a valid
        # masked benchmark.  Scatter panels are skipped in that case.
        if valid_items:
            margin = (g_max - g_min) * 0.05 if g_max > g_min else 1.0
            shared_lims = (g_min - margin, g_max + margin)
        else:
            shared_lims = (0.0, 1.0)
        selected_key = (
            IMPUTATION_METHODS.canonicalize(selected_method, strict=False)
            if selected_method is not None
            else None
        )
        best_key = selected_key or IMPUTATION_METHODS.canonicalize(
            valid_items[0][0] if valid_items else sorted_items[0][0],
            strict=False,
        )

        pw.clear()
        scatter_bricks: list[object] = []
        columns = 2 if len(sorted_items) <= 4 else 3
        layout_width = 7.2 if columns == 2 else 10.8
        for idx, (method_name, (metrics, true_vals, pred_vals)) in enumerate(
            sorted_items
        ):
            ax_scatter = pw.Brick(
                figsize=pu.dashboard_brick_size(3.6, 3.6, layout_width),
                label=f"nrmse_appendix_scatter_{idx + 1}",
            )
            display_method = IMPUTATION_METHODS.display_name(method_name)
            if (
                IMPUTATION_METHODS.canonicalize(method_name, strict=False)
                == best_key
            ):
                display_method = f"* {display_method}"
            metrics = metrics or {}
            has_arrays = (
                true_vals is not None
                and pred_vals is not None
                and len(true_vals) > 0
                and len(pred_vals) > 0
            )
            complete_pairs = (
                has_arrays
                and np.isfinite(true_vals).all()
                and np.isfinite(pred_vals).all()
            )
            if complete_pairs and metrics.get("status", "ok") == "ok":
                self._plot_nrmse_scatter(
                    np.asarray(true_vals, dtype=float),
                    np.asarray(pred_vals, dtype=float),
                    metrics,
                    method_name=display_method,
                    axis_lims=shared_lims,
                    compact_title=False,
                    ax=ax_scatter,
                )
            else:
                ax_scatter.axis("off")
                status = str(metrics.get("status", "unavailable")).replace(
                    "_", " "
                )
                if status == "unsupported holdout":
                    status = "unranked (incomplete holdout)"
                reason = (
                    metrics.get("reason")
                    or "No valid masked reconstruction was available."
                )
                domain = metrics.get("numerical_domain") or {}
                target_count = metrics.get(
                    "masked_count", domain.get("target_count")
                )
                predicted_count = domain.get("predicted_count")
                coverage = ""
                if target_count is not None and predicted_count is not None:
                    try:
                        coverage = (
                            f"\nCoverage: {int(predicted_count)}/"
                            f"{int(target_count)}"
                        )
                    except (TypeError, ValueError):
                        coverage = ""
                ax_scatter.text(
                    0.5,
                    0.62,
                    display_method
                    + (
                        " (control)"
                        if metrics.get("benchmark_role") == "control"
                        else ""
                    ),
                    ha="center",
                    va="center",
                    fontsize=pu.DEFAULT_TITLE_FONTSIZE,
                    fontweight="bold",
                )
                ax_scatter.text(
                    0.5,
                    0.42,
                    f"Status: {status}{coverage}\n{reason}",
                    ha="center",
                    va="center",
                    wrap=True,
                    fontsize=pu.DEFAULT_ANNOTATION_FONTSIZE,
                    bbox=pu.ai_ready_text_bbox(pad=0.4),
                )
            scatter_bricks.append(ax_scatter)

        # Patchworklib combines bricks pairwise.  Pad the final row only when
        # the number of candidates is not an exact multiple of the chosen
        # column count.  This keeps all candidate panels visible while
        # retaining the compact two-column layout for the common four-method
        # case.
        while len(scatter_bricks) % columns:
            ax_blank = pw.Brick(
                figsize=pu.dashboard_brick_size(3.6, 3.6, layout_width),
                label=f"nrmse_appendix_scatter_blank_{len(scatter_bricks)}",
            )
            ax_blank.axis("off")
            scatter_bricks.append(ax_blank)

        rows = []
        for start in range(0, len(scatter_bricks), columns):
            row = scatter_bricks[start]
            for brick in scatter_bricks[start + 1 : start + columns]:
                row = row | brick
            rows.append(row)
        dashboard = rows[0]
        for row in rows[1:]:
            dashboard = dashboard / row
        return dashboard
