"""Candidate ranking and preservation scorecards for imputation.

The module adapts imputation-specific metrics to the shared score renderers;
dashboard composition remains in ``dashboards.py``.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .. import plot_utils as pu
from ..components import (
    CandidateScoreRenderer,
    MetricScorecardRenderer,
    ScoreComponentSpec,
    ScorecardMetricSpec,
    score_summary_x_upper,
)
from ...processing.imputation.methods import IMPUTATION_METHODS


from ...statistics.weights import effective_score_weights


class ImputationScorecardMixin:
    """Render imputation candidate scores and preservation metrics."""

    def _imputation_score_components(self):
        card = self.payload.scorecard
        if (
            not card.get("default_weights")
            or "supported_components" not in card
        ):
            return []
        active = effective_score_weights(
            card["default_weights"],
            supported_components=card["supported_components"],
        )
        return [
            ScoreComponentSpec(
                key,
                label,
                pu.get_equivalent_hex(color, alpha=alpha),
                active[key],
            )
            for key, label, color, alpha in (
                (
                    "reconstruction",
                    "Masked reconstruction",
                    pu.PRIMARY_ACCENT_COLOR,
                    1.0,
                ),
                ("distribution", "Distribution fidelity", "tab:gray", 0.75),
                (
                    "sample_structure",
                    "Sample structure preservation",
                    "tab:gray",
                    0.5,
                ),
            )
            if key in active and active[key] > 0
        ]

    def plot_imputation_score_summary(
        self,
        results_dict: dict[
            str, tuple[dict[str, float], np.ndarray, np.ndarray]
        ],
        selected_method: str,
        ax: plt.Axes | None = None,
        show_legend: bool = False,
    ) -> plt.Axes:
        """Plot R-route imputation AUTO score components or fallback NRMSE."""
        try:
            import patchworklib as pw
        except ImportError as exc:
            raise ImportError(
                "patchworklib is required for this plot."
            ) from exc

        current_ax = (
            pw.Brick(figsize=(4, 4), label="imputation_nrmse_summary")
            if ax is None
            else ax
        )
        frame = self._imputation_candidate_frame(results_dict, selected_method)
        if frame.empty:
            current_ax.axis("off")
            return current_ax
        has_score = frame["auto_score"].notna().any()
        endpoint = "auto_score" if has_score else "nrmse_total"
        specs = self._imputation_score_components() if has_score else []
        if specs:
            for spec in specs:
                # The production scorer assigns zero on candidate-specific
                # missing components.
                frame[spec.column] = pd.to_numeric(
                    frame[spec.column], errors="coerce"
                ).fillna(0)
            renderer = CandidateScoreRenderer(specs)
            renderer.render(
                current_ax, frame, total_column=endpoint, status_column="status"
            )
            if show_legend:
                current_ax.legend(handles=renderer.legend_handles())
            xlabel = "Weighted contribution to AUTO score"
        else:
            # Older serialized runs may preserve the total but omit its weights.
            values = pd.to_numeric(frame[endpoint], errors="coerce")
            y = np.arange(len(frame))
            current_ax.barh(
                y, values.fillna(0), color=pu.PRIMARY_ACCENT_COLOR, height=0.58
            )
            current_ax.set_yticks(
                y,
                [
                    ("* " if row.selected else "") + row.label
                    for row in frame.itertuples()
                ],
            )
            current_ax.invert_yaxis()
            longest_bar = float(values.max()) if values.notna().any() else 0.0
            current_ax.set_xlim(0, score_summary_x_upper(longest_bar))
            for yi, value in enumerate(values):
                current_ax.text(
                    (value if np.isfinite(value) else 0) + 0.015,
                    yi,
                    f"{value:.3f}" if np.isfinite(value) else "unscored",
                    va="center",
                    fontsize=pu.DEFAULT_ANNOTATION_FONTSIZE,
                )
            xlabel = (
                "AUTO score" if has_score else "Total NRMSE (lower is better)"
            )
        title = (
            "Imputation score contributions"
            if specs
            else "Reconstruction candidates"
        )
        self._apply_standard_format(
            ax=current_ax,
            title=title,
            xlabel=xlabel,
            append_stage=False,
        )
        return current_ax

    @staticmethod
    def _imputation_candidate_frame(results_dict, selected_method):
        """Use identical candidate labels, status and row order in both
        panels.
        """
        best_key = IMPUTATION_METHODS.canonicalize(
            selected_method, strict=False
        )
        rows = []
        for name, (metrics, _, _) in results_dict.items():
            status = metrics.get("status", "ok")
            label = IMPUTATION_METHODS.display_name(name)
            if metrics.get("benchmark_role") == "control":
                label += " (control)"
            scores = metrics if status == "ok" else {}
            rows.append(
                {
                    "label": label,
                    "status": status,
                    "score_note": "incomplete holdout"
                    if status == "unsupported_holdout"
                    else "failed",
                    "selected": IMPUTATION_METHODS.canonicalize(
                        name, strict=False
                    )
                    == best_key,
                    "nrmse_total": scores.get("NRMSE_Total"),
                    "auto_score": scores.get("Auto_Score"),
                    "reconstruction": scores.get("Reconstruction_Score"),
                    "distribution": scores.get(
                        "Distribution_Preservation_Score"
                    ),
                    "sample_structure": scores.get("Sample_Structure_Score"),
                }
            )
        frame = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)
        if frame.empty:
            return frame
        has_score = frame["auto_score"].notna().any()
        endpoint = "auto_score" if has_score else "nrmse_total"
        return frame.sort_values(
            [endpoint, "label"], ascending=[not has_score, True]
        ).reset_index(drop=True)

    def plot_imputation_component_scorecard(
        self, results_dict, selected_method, ax
    ):
        """Show component scores for the imputation candidates on the axis."""
        frame = self._imputation_candidate_frame(results_dict, selected_method)
        if frame.empty:
            ax.axis("off")
            return ax
        labels = {
            "reconstruction": "Masked\nreconstruction",
            "distribution": "Distribution\nfidelity",
            "sample_structure": "Sample structure\npreservation",
        }
        supported = self.payload.scorecard.get("supported_components", labels)
        specs = [
            ScorecardMetricSpec(
                key, label, formatter=lambda value: f"{value:.3f}"
            )
            for key, label in labels.items()
            if key in supported
        ]
        if not specs:
            ax.axis("off")
            return ax
        MetricScorecardRenderer(specs).render(ax, frame)
        self._apply_standard_format(
            ax,
            title="Component scores",
            xlabel="",
            ylabel="",
            append_stage=False,
        )
        ax.tick_params(axis="both", length=0)
        return ax

    def plot_imputation_preservation_scorecard(
        self,
        results_dict: dict[
            str, tuple[dict[str, float], np.ndarray, np.ndarray]
        ],
        selected_method: str,
        ax: plt.Axes | None = None,
    ) -> plt.Axes:
        """
        Plot distribution and sample-structure preservation scores together.
        """
        try:
            import patchworklib as pw
        except ImportError:
            raise ImportError("patchworklib is required for this plot.")

        if ax is None:
            current_ax = pw.Brick(
                figsize=(4.8, 4.0), label="imputation_scorecard"
            )
        else:
            current_ax = ax

        best_key = IMPUTATION_METHODS.canonicalize(
            selected_method, strict=False
        )
        rows = []
        for method_name, (metrics, _, _) in results_dict.items():
            label = IMPUTATION_METHODS.display_name(method_name)
            if metrics.get("benchmark_role") == "control":
                label += " (control)"
            if metrics.get("status", "ok") != "ok":
                metrics = {}
            rows.append(
                {
                    "method": method_name,
                    "label": label,
                    "Jensen-Shannon preservation": metrics.get("JSD_Score"),
                    "Wasserstein preservation": metrics.get(
                        "Wasserstein_Score"
                    ),
                    "Trustworthiness": metrics.get("Trustworthiness"),
                    "Distance rank preservation": metrics.get(
                        "Distance_Rank_Preservation"
                    ),
                    "Distance scale preservation": metrics.get(
                        "Distance_Scale_Preservation"
                    ),
                    "auto_score": metrics.get("Auto_Score"),
                    "selected": (
                        IMPUTATION_METHODS.canonicalize(
                            method_name, strict=False
                        )
                        == best_key
                    ),
                }
            )

        metric_cols = [
            "Jensen-Shannon preservation",
            "Wasserstein preservation",
            "Trustworthiness",
            "Distance rank preservation",
            "Distance scale preservation",
        ]
        metric_labels = [
            "Jensen-Shannon\npreservation",
            "Wasserstein\npreservation",
            "Trustworthiness",
            "Distance-rank\npreservation",
            "Distance-scale\npreservation",
        ]
        metric_df = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)
        for col in ["auto_score", *metric_cols]:
            metric_df[col] = pd.to_numeric(metric_df[col], errors="coerce")
        metric_df = metric_df.sort_values(
            by=["auto_score", "label"], ascending=[False, True]
        ).reset_index(drop=True)

        if metric_df.empty:
            current_ax.axis("off")
            return current_ax

        MetricScorecardRenderer(
            [
                ScorecardMetricSpec(column, label)
                for column, label in zip(metric_cols, metric_labels)
            ]
        ).render(current_ax, metric_df)

        dist_color = pu.get_equivalent_hex("tab:gray", alpha=0.75)
        struct_color = pu.get_equivalent_hex("tab:gray", alpha=0.5)
        group_specs = [
            (-0.5, 2.0, "Distribution fidelity", dist_color),
            (1.5, 3.0, "Sample structure preservation", struct_color),
        ]
        for x_start, width, label, face_color in group_specs:
            # The reusable scorecard bounds cell borders to the data matrix,
            # so each header needs only its own semantic group outline.
            current_ax.add_patch(
                plt.Rectangle(
                    (x_start, -1.05),
                    width,
                    0.38,
                    facecolor=face_color,
                    edgecolor="k",
                    linewidth=pu.DEFAULT_HEATMAP_CELL_LINEWIDTH,
                    zorder=4,
                    clip_on=False,
                )
            )
            current_ax.text(
                x_start + width / 2.0,
                -0.86,
                label,
                ha="center",
                va="center",
                fontsize=pu.DEFAULT_ANNOTATION_FONTSIZE,
                color=pu.get_contrast_color(face_color),
                zorder=5,
                clip_on=False,
            )

        current_ax.set_ylim(len(metric_df) - 0.5, -1.18)
        self._apply_standard_format(
            ax=current_ax,
            title="Candidate Preservation Scorecard",
            xlabel="",
            ylabel="",
            append_stage=False,
            tick_fontsize=pu.DEFAULT_AXIS_TICK_FONTSIZE,
        )
        pu.rotate_xticks_if_overlapping(current_ax)
        for spine in current_ax.spines.values():
            spine.set_visible(False)
        current_ax.tick_params(axis="both", length=0)
        return current_ax

    def plot_imputation_score_legend(
        self,
        ax: plt.Axes,
        legend_cols: int | None = None,
        fontsize: float = pu.DEFAULT_LEGEND_FONTSIZE,
        title_fontsize: float = pu.DEFAULT_LEGEND_TITLE_FONTSIZE,
        article_compact: bool = False,
    ) -> plt.Axes:
        """Draw a standalone legend for R-route imputation score components."""
        import matplotlib.patches as mpatches

        ax.axis("off")
        legend_linewidth = pu.DEFAULT_AXIS_LINEWIDTH
        handles = [
            mpatches.Patch(
                facecolor=pu.get_equivalent_hex(
                    pu.PRIMARY_ACCENT_COLOR, alpha=1.0
                ),
                edgecolor="k",
                linewidth=legend_linewidth,
                label="Masked reconstruction",
            ),
            mpatches.Patch(
                facecolor=pu.get_equivalent_hex("tab:gray", alpha=0.75),
                edgecolor="k",
                linewidth=legend_linewidth,
                label="Distribution fidelity",
            ),
            mpatches.Patch(
                facecolor=pu.get_equivalent_hex("tab:gray", alpha=0.5),
                edgecolor="k",
                linewidth=legend_linewidth,
                label="Sample structure preservation",
            ),
        ]
        ax.legend(handles=handles)
        self._format_single_legend(
            ax=ax,
            group_title="Imputation score components",
            loc="upper left",
            bbox_to_anchor=(0.0, 1.0),
            legend_cols=legend_cols,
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
