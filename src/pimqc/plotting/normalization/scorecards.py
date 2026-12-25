"""Candidate ranking and preservation scorecards for normalization.

The module maps normalization-specific metrics and labels onto the shared
score renderers; dashboard composition remains in ``dashboards.py``.
"""

from __future__ import annotations

import textwrap

import matplotlib.pyplot as plt
import pandas as pd
from loguru import logger
from typing import Any

from .. import plot_utils as pu
from ..components import (
    CandidateScoreRenderer,
    MetricScorecardRenderer,
    ScoreComponentSpec,
    ScorecardMetricSpec,
)
from ...processing.normalization.methods import NORMALIZATION_METHODS
from ...statistics.weights import effective_score_weights


class NormalizationScorecardMixin:
    """Render normalization candidate scores and preservation metrics."""

    def _normalization_component_weights(self):
        """Use the saved run's shared component support for weighted bars."""
        weights = self.payload.score_component_weights
        card = self.payload.selection.get("scorecard") or {}
        supported = card.get("supported_components")
        if not weights:
            return {}
        # Older plot payloads may store ratios (e.g. 3:3:2:2) directly.
        return effective_score_weights(weights, supported_components=supported)

    def _normalization_score_component_style(
        self, candidates=None
    ) -> tuple[
        list[str],
        dict[str, str],
        dict[str, str],
    ]:
        """Return the score-component ordering, labels, and colors."""
        score_cols = [
            "rle_alignment_change_score",
            "variance_stabilization_score",
            "qc_structure_change_score",
            "sample_structure_score",
        ]
        label_map = {
            "rle_alignment_change_score": "QC RLE alignment change",
            "variance_stabilization_score": "QC variance stabilization",
            "qc_structure_change_score": "QC structure distance change",
            "sample_structure_score": "Sample structure preservation",
        }
        if candidates is None:
            candidates = self.payload.selection.get("candidate_results")
        if (
            self.payload.selection.get("qc_rle_reference")
            == "heldout_same_material"
            or "heldout_qc_rle_center_offset_after" in pd.DataFrame(candidates)
        ):
            label_map.update(
                rle_alignment_change_score="Held-out QC alignment",
                variance_stabilization_score="QC repeatability",
                qc_structure_change_score="QC compactness",
            )
        color_map = {
            "rle_alignment_change_score": pu.get_equivalent_hex(
                pu.PRIMARY_ACCENT_COLOR, alpha=1.0
            ),
            "variance_stabilization_score": pu.get_equivalent_hex(
                pu.PRIMARY_ACCENT_COLOR, alpha=0.67
            ),
            "qc_structure_change_score": pu.get_equivalent_hex(
                pu.PRIMARY_ACCENT_COLOR, alpha=0.33
            ),
            "sample_structure_score": pu.get_equivalent_hex(
                "tab:gray", alpha=0.5
            ),
        }
        return score_cols, label_map, color_map

    def plot_normalization_score_summary(
        self,
        auto_summary: list[dict[str, Any]] | pd.DataFrame | None = None,
        figsize: tuple[float, float] = (4.0, 4.0),
        show_legend: bool = True,
    ) -> object | None:
        """Plot Auto normalization weighted score components as stacked bars."""
        if auto_summary is None:
            auto_summary = self.payload.selection.get("candidate_results")
        if auto_summary is None or len(auto_summary) == 0:
            return None

        try:
            import patchworklib as pw
        except ImportError as e:
            logger.warning(f"Skipping Auto normalization stacked bar plot: {e}")
            return None

        score_cols, label_map, color_map = (
            self._normalization_score_component_style(auto_summary)
        )
        contribution_weights = self._normalization_component_weights()
        plot_df = self._normalization_candidate_frame(auto_summary)
        scoreable_mask = (
            plot_df["status"].eq("ok") & plot_df["overall_score"].notna()
        )
        if not scoreable_mask.any():
            return None

        components = [
            ScoreComponentSpec(
                column=column,
                label=label_map[column],
                color=color_map[column],
                weight=contribution_weights[column],
                annotation_threshold=0.09,
            )
            for column in score_cols
            if contribution_weights.get(column, 0.0) > 0.0
        ]
        if not components:
            return None
        saved_card = self.payload.selection.get("scorecard") or {}
        has_shared_support = "supported_components" in saved_card
        if has_shared_support:
            for spec in components:
                # The current rule assigns zero to candidate-specific missing
                # scores.
                plot_df[spec.column] = plot_df[spec.column].fillna(0.0)
        renderer = CandidateScoreRenderer(components)
        ax = pw.Brick(figsize=figsize, label="auto_norm_stacked_bar")
        renderer.render(
            ax,
            plot_df,
            total_column="overall_score",
            status_column="status",
            scale_to_total=not has_shared_support,
            bar_height=0.62,
        )

        if show_legend:
            ax.legend(
                handles=renderer.legend_handles(),
                loc="lower right",
                bbox_to_anchor=None,
            )
            self._format_single_legend(
                ax,
                loc="lower right",
                bbox_to_anchor=None,
                group_title="Normalization score components",
                max_item_rows=6,
            )

        self._apply_standard_format(
            ax=ax,
            title="Normalization score contributions",
            xlabel="Weighted contribution to AUTO score",
            append_stage=False,
        )
        return ax

    def _normalization_candidate_frame(self, auto_summary):
        frame = pd.DataFrame(auto_summary).copy()
        columns, _, _ = self._normalization_score_component_style()
        for key in ["overall_score", *columns]:
            frame[key] = pd.to_numeric(frame.get(key), errors="coerce")
        frame["status"] = frame["status"].fillna("failed")
        frame.loc[~frame["status"].eq("ok"), ["overall_score", *columns]] = (
            float("nan")
        )
        frame["label"] = frame["method"].map(NORMALIZATION_METHODS.display_name)
        reference_mask = frame.get(
            "benchmark_role", pd.Series(index=frame.index, dtype=object)
        ).eq("reference")
        frame.loc[reference_mask, "label"] += " (reference)"
        return frame.sort_values(
            ["overall_score", "method"], ascending=[False, True]
        ).reset_index(drop=True)

    def plot_normalization_component_scorecard(self, auto_summary, ax):
        """Show the same top-level inputs as the weighted contribution bars."""
        frame = self._normalization_candidate_frame(auto_summary)
        _, labels, colors = self._normalization_score_component_style(frame)
        supported = (self.payload.selection.get("scorecard") or {}).get(
            "supported_components", labels
        )
        specs = [
            ScorecardMetricSpec(
                key,
                textwrap.fill(label, width=10, break_long_words=False),
                formatter=lambda value: f"{value:.3f}",
                color=colors[key],
            )
            for key, label in labels.items()
            if key in supported
        ]
        if not specs or frame.empty:
            ax.axis("off")
            return ax
        MetricScorecardRenderer(specs).render(ax, frame)
        pivot_label = (
            r"QC scores of 0.500 match Robust $\log_2$"
            if labels["rle_alignment_change_score"] == "Held-out QC alignment"
            and any(spec.column != "sample_structure_score" for spec in specs)
            else ""
        )
        self._apply_standard_format(
            ax,
            title="Component scores",
            xlabel=pivot_label,
            ylabel="",
            append_stage=False,
        )
        ax.tick_params(axis="both", length=0)
        return ax

    def plot_normalization_preservation_scorecard(
        self,
        auto_summary: list[dict[str, Any]] | pd.DataFrame | None = None,
        ax: plt.Axes | None = None,
    ) -> plt.Axes | None:
        """Plot candidate-level sample-structure preservation scores."""
        if auto_summary is None:
            auto_summary = self.payload.selection.get("candidate_results")
        if not auto_summary:
            return None

        try:
            import patchworklib as pw
        except ImportError as e:
            logger.warning(f"Skipping Auto normalization scorecard plot: {e}")
            return None

        current_ax = (
            pw.Brick(
                figsize=pu.dashboard_brick_size(4.8, 4.0, 8.0),
                label="normalization_preservation_scorecard",
            )
            if ax is None
            else ax
        )
        score_cols = [
            "sample_structure_trustworthiness",
            "sample_structure_rank_preservation",
            "sample_structure_scale_preservation",
        ]
        metric_labels = [
            "Trustworthiness",
            "Distance-rank\npreservation",
            "Distance-scale\npreservation",
        ]

        score_df = pd.DataFrame(auto_summary).copy()
        if score_df.empty:
            current_ax.axis("off")
            return current_ax

        for col in ["overall_score", *score_cols]:
            score_df[col] = pd.to_numeric(score_df[col], errors="coerce")
        score_df = score_df.loc[score_df["status"].eq("ok")].copy()
        score_df = score_df.dropna(subset=score_cols, how="all")
        score_df = score_df.sort_values(
            by=["overall_score", "method"], ascending=[False, True]
        ).reset_index(drop=True)
        if score_df.empty:
            current_ax.axis("off")
            return current_ax

        score_df["label"] = score_df["method"].map(
            NORMALIZATION_METHODS.display_name
        )
        reference_mask = score_df.get(
            "benchmark_role", pd.Series(index=score_df.index, dtype=object)
        ).eq("reference")
        score_df.loc[reference_mask, "label"] += " (reference)"
        MetricScorecardRenderer(
            [
                ScorecardMetricSpec(column, label)
                for column, label in zip(score_cols, metric_labels)
            ]
        ).render(current_ax, score_df)

        self._apply_standard_format(
            current_ax,
            title="Candidate Preservation Scorecard",
            xlabel="",
            ylabel="",
            append_stage=False,
        )
        pu.rotate_xticks_if_overlapping(current_ax)
        current_ax.tick_params(axis="both", length=0)
        return current_ax
