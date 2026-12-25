"""Correction candidate ranking and preservation scorecards.

This module renders the two matrix-like summaries used to compare AUTO
correction candidates. It contains no dashboard assembly or correction
algorithms; those responsibilities remain in sibling plotting and processing
modules respectively.
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from loguru import logger

from ...processing.correction.algorithms import (
    _format_correction_method_label,
)
from .. import plot_utils as pu
from ..components import (
    MetricScorecardRenderer,
    ScorecardMetricSpec,
    score_summary_x_upper,
)


class CorrectionScorecardMixin:
    """Render candidate score contributions and preservation matrices."""

    @staticmethod
    def _correction_candidate_status(result: dict[str, Any]) -> str:
        """Keep selection failures visible without inventing a score."""
        validation = result.get("validation") or {}
        constraint = result.get("oof_constraint") or {}
        status = str(result.get("status") or validation.get("status") or "")
        if result.get("explicit_selection") and status not in {
            "failed",
            "error",
        }:
            return (
                "fixed method / no OOF evidence"
                if constraint.get("status") != "available"
                else "fixed method"
            )
        if (
            result.get("eligible_for_auto") is False
            or validation.get("eligible_for_auto") is False
            or status in {"failed", "error", "ineligible", "unsupported"}
        ):
            return (
                status
                if status in {"failed", "error", "unsupported"}
                else "ineligible"
            )
        mode = result.get("selection_mode")
        if mode == "full_fallback":
            return "Full fallback"
        if mode == "fixed":
            return "fixed method"
        return str(
            constraint.get("status") or ("eligible" if mode else "legacy")
        )

    def _ordered_correction_candidates(self, results_store):
        """Use one row order for scores, evidence and unavailable candidates."""

        def key(item):
            method, result = item
            try:
                score = float(result.get("auto_score"))
            except (TypeError, ValueError):
                score = float("nan")
            failed = self._correction_candidate_status(result) in {
                "failed",
                "error",
                "ineligible",
                "unsupported",
            }
            return (
                failed or not np.isfinite(score),
                -score if np.isfinite(score) else 0,
                method,
            )

        return sorted(results_store.items(), key=key)

    @staticmethod
    def _correction_component_styles(include_oof=True):
        styles = (
            (
                "qc_performance",
                "QC precision",
                pu.get_equivalent_hex(pu.PRIMARY_ACCENT_COLOR, alpha=1.0),
            ),
            (
                "heldout_qc_gain",
                "Held-out QC gain",
                pu.get_equivalent_hex(pu.PRIMARY_ACCENT_COLOR, alpha=0.62),
            ),
            (
                "oof_consistency",
                "Full/OOF agreement",
                pu.get_equivalent_hex("tab:gray", alpha=0.9),
            ),
            (
                "sample_structure",
                "Sample structure preservation",
                pu.get_equivalent_hex("tab:gray", alpha=0.5),
            ),
        )
        return tuple(
            item
            for item in styles
            if include_oof
            or item[0] not in {"heldout_qc_gain", "oof_consistency"}
        )

    @staticmethod
    def _uses_oof_score(results_store):
        return any(
            result.get("selection_mode") != "full_fallback"
            and (
                {"oof_consistency", "heldout_qc_gain"}
                & set(result.get("score_components") or {})
                or result.get("selection_mode") == "oof_scored"
            )
            for result in results_store.values()
        )

    def _eligible_correction_results(
        self,
        results_store: dict[str, dict[str, Any]],
        *,
        context: str,
        include_ineligible: bool = False,
    ) -> dict[str, dict[str, Any]]:
        """Return only candidates that passed the recorded AUTO eligibility.

        A candidate with no usable held-out result must not re-enter a later
        scorecard or diagnostic plot through a descriptive full-model metric.
        This is especially important for MetaNorm-rLOESS on cohorts with too
        few QC injections per batch.  The original result remains untouched;
        the omission is made explicit through a warning so callers can report
        the reason without silently substituting another metric.
        """
        eligible: dict[str, dict[str, Any]] = {}
        skipped: list[str] = []
        warned = getattr(self, "_warned_ineligible_candidates", set())
        for method, result in results_store.items():
            validation = result.get("validation") or {}
            is_ineligible = (
                result.get("eligible_for_auto") is False
                or validation.get("eligible_for_auto") is False
                or result.get("status") == "ineligible"
                or validation.get("status") == "ineligible"
            )
            if (
                not is_ineligible
                or include_ineligible
                or result.get("explicit_selection")
            ):
                eligible[method] = result
                continue
            reason = (
                validation.get("reason")
                or result.get("reason")
                or "candidate failed the recorded AUTO eligibility checks"
            )
            warning_key = (method, str(reason))
            if warning_key not in warned:
                skipped.append(f"{method}: {reason}")
                warned.add(warning_key)

        self._warned_ineligible_candidates = warned
        if skipped:
            logger.warning(
                "Skipping ineligible correction candidates from {}: {}",
                context,
                "; ".join(skipped),
            )
        return eligible

    def plot_correction_score_summary(
        self,
        results_store: dict[str, dict[str, Any]],
        selected_method: str,
        ax: plt.Axes | None = None,
        show_legend: bool = True,
    ) -> plt.Axes:
        """Plot saved contributions exactly; never normalize in the plotter."""
        if ax is None:
            import patchworklib as pw

            ax = pw.Brick(figsize=(9.0, 3.0), label="correction_eval_summary")
        results_store = self._eligible_correction_results(
            results_store, context="correction score summary"
        )
        ordered = self._ordered_correction_candidates(results_store)
        if not ordered:
            ax.axis("off")
            return ax
        styles = self._correction_component_styles(
            self._uses_oof_score(results_store)
        )
        legacy = False
        labels, weight_notes = [], set()
        longest_bar = 0.0
        for row, (method, result) in enumerate(ordered):
            labels.append(
                ("* " if method == selected_method else "")
                + _format_correction_method_label(method)
            )
            status = self._correction_candidate_status(result)
            components = result.get("score_components")
            if not components:
                legacy = True
                old_precision = result.get("technical_precision_score")
                old_d_ratio = result.get("d_ratio_preservation_score")
                old_qc_score = (
                    np.nanmean([old_precision, old_d_ratio])
                    if any(
                        np.isfinite(pd.to_numeric(value, errors="coerce"))
                        for value in (old_precision, old_d_ratio)
                    )
                    else None
                )
                components = {
                    "qc_performance": {
                        "score": old_qc_score,
                        "weight": 0.70,
                        "contribution": old_qc_score * 0.70
                        if old_qc_score is not None
                        else None,
                    },
                    "heldout_qc_gain": {
                        "score": None,
                        "weight": 0.0,
                        "contribution": 0.0,
                    },
                    "oof_consistency": {
                        "score": result.get("oof_consistency_score"),
                        "weight": 0.0,
                        "contribution": 0.0,
                    },
                    "sample_structure": {
                        "score": result.get("sample_structure_score"),
                        "weight": 0.30,
                        "contribution": result.get("sample_structure_score")
                        * 0.30
                        if isinstance(
                            result.get("sample_structure_score"), (int, float)
                        )
                        else None,
                    },
                }
            try:
                total = float(result.get("auto_score"))
            except (TypeError, ValueError):
                total = float("nan")
            valid = status not in {
                "failed",
                "error",
                "ineligible",
                "unsupported",
            } and np.isfinite(total)
            contribution_values = []
            for key, _, _ in styles:
                part = components.get(key, {})
                weight = part.get("weight", 0.0)
                value = part.get("contribution")
                try:
                    contribution_values.append(
                        0.0 if weight == 0 and value is None else float(value)
                    )
                except (TypeError, ValueError):
                    contribution_values.append(float("nan"))
            if valid and (
                not np.all(np.isfinite(contribution_values))
                or any(v < 0 for v in contribution_values)
            ):
                valid, status = False, "incomplete score payload"
            if (
                valid
                and result.get("score_components")
                and not np.isclose(
                    sum(contribution_values), total, rtol=1e-6, atol=1e-8
                )
            ):
                valid, status = False, "score payload mismatch"
            left = 0.0
            if valid:
                for (key, _, color), value in zip(styles, contribution_values):
                    if value > 0:
                        ax.barh(
                            row,
                            value,
                            left=left,
                            height=0.58,
                            color=color,
                            edgecolor="k",
                            linewidth=0.5,
                            zorder=3,
                        )
                        if value >= 0.075:
                            ax.text(
                                left + value / 2,
                                row,
                                f"{value:.2f}",
                                ha="center",
                                va="center",
                                fontsize=pu.DEFAULT_ANNOTATION_FONTSIZE,
                                color=pu.get_contrast_color(color),
                                clip_on=True,
                            )
                    left += value
                longest_bar = max(longest_bar, left)
                ax.text(
                    left + 0.012,
                    row,
                    f"{total:.3f}",
                    va="center",
                    fontsize=pu.DEFAULT_ANNOTATION_FONTSIZE,
                )
                if result.get("selection_mode") == "full_fallback":
                    weights = [
                        components.get(key, {}).get("weight", 0.0)
                        for key in ("qc_performance", "sample_structure")
                    ]
                    weight_notes.add(
                        "Full fallback; no held-out QC evidence. QC/P weights: "
                        + "/".join(f"{w:.3g}" for w in weights)
                    )
            else:
                ax.text(
                    0.015,
                    row,
                    status,
                    va="center",
                    color="0.45",
                    fontsize=pu.DEFAULT_ANNOTATION_FONTSIZE,
                )
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.set_xlim(0, score_summary_x_upper(longest_bar))
        modes = {result.get("selection_mode") for _, result in ordered}
        title = "Correction score contributions"
        if modes == {"full_fallback"}:
            title += " (Full fallback)"
        elif modes == {"fixed"}:
            title = "Specified-method diagnostics (no AUTO ranking)"
        if legacy:
            title += " [legacy fields]"
        self._apply_standard_format(
            ax,
            title=title,
            xlabel="Weighted contribution to AUTO score",
            append_stage=False,
        )
        if weight_notes:
            ax.text(
                0,
                -0.22,
                "\n".join(sorted(weight_notes)),
                transform=ax.transAxes,
                va="top",
                fontsize=pu.DEFAULT_ANNOTATION_FONTSIZE,
            )
        if not ordered:
            ax.text(
                0.5,
                0.5,
                "No candidate results",
                ha="center",
                transform=ax.transAxes,
            )
        if show_legend:
            ax.legend(
                handles=[
                    Patch(facecolor=color, edgecolor="k", label=label)
                    for _, label, color in styles
                ]
            )
            self._format_single_legend(
                ax=ax,
                group_title="Correction score components",
                loc="lower right",
                bbox_to_anchor=None,
                max_item_rows=6,
            )
        ax.tick_params(axis="y", length=0)
        return ax

    def plot_correction_component_scorecard(
        self, results_store, selected_method, ax
    ):
        """Show the saved component scores prior to weighting, in bar order."""
        results = self._eligible_correction_results(
            results_store, context="correction scorecard"
        )
        if not results:
            ax.axis("off")
            return ax
        styles = self._correction_component_styles(
            self._uses_oof_score(results)
        )
        legacy_fields = {
            "qc_performance": "qc_performance_score",
            "heldout_qc_gain": "heldout_qc_gain_score",
            "sample_structure": "sample_structure_score",
            "oof_consistency": "oof_consistency_score",
        }
        rows = []
        for method, result in self._ordered_correction_candidates(results):
            components = result.get("score_components") or {}
            row = {
                "label": _format_correction_method_label(method),
                "selected": method == selected_method,
            }
            for key, _, _ in styles:
                part = components.get(key, {})
                row[key] = (
                    part.get("score", result.get(legacy_fields[key]))
                    if part.get("input_supported", True)
                    else None
                )
            rows.append(row)
        MetricScorecardRenderer(
            [
                ScorecardMetricSpec(
                    key,
                    label.replace(" ", "\n"),
                    formatter=lambda x: f"{x:.3f}",
                    color=pu.PRIMARY_ACCENT_COLOR
                    if key in {"qc_performance", "heldout_qc_gain"}
                    else "tab:gray",
                )
                for key, label, _ in styles
            ]
        ).render(ax, pd.DataFrame(rows))
        self._apply_standard_format(
            ax,
            title="Component scores",
            xlabel="",
            ylabel="",
            append_stage=False,
        )
        return ax

    def plot_correction_oof_scorecard(
        self, results_store, selected_method, ax=None
    ):
        """Standalone diagnostic for paired agreement and its two
        denominators.
        """
        if ax is None:
            import patchworklib as pw

            ax = pw.Brick(figsize=(5.0, 3.0), label="correction_oof_scorecard")
        rows = []
        for method, result in self._ordered_correction_candidates(
            results_store
        ):
            evidence = result.get("oof_constraint") or {}
            rows.append(
                {
                    "label": _format_correction_method_label(method),
                    "selected": method == selected_method,
                    **{
                        key: evidence.get(key)
                        for key in (
                            "conditional_score",
                            "feature_coverage",
                            "coverage",
                            "score",
                        )
                    },
                    "heldout_qc_gain": result.get("heldout_qc_gain_score"),
                }
            )
        if rows:
            MetricScorecardRenderer(
                [
                    ScorecardMetricSpec(
                        "conditional_score",
                        "Paired\nagreement",
                        color=pu.get_equivalent_hex("tab:gray", alpha=0.55),
                    ),
                    ScorecardMetricSpec(
                        "feature_coverage",
                        "Feature\ncoverage",
                        color=pu.get_equivalent_hex("tab:gray", alpha=0.8),
                    ),
                    ScorecardMetricSpec(
                        "coverage",
                        "QC cell\ncoverage",
                        color=pu.get_equivalent_hex("tab:gray", alpha=0.35),
                    ),
                    ScorecardMetricSpec(
                        "heldout_qc_gain",
                        "Held-out QC\ngain",
                        color=pu.get_equivalent_hex(
                            pu.PRIMARY_ACCENT_COLOR, alpha=0.62
                        ),
                    ),
                    ScorecardMetricSpec(
                        "score",
                        "OOF\nconsistency",
                        color=pu.get_equivalent_hex("tab:gray", alpha=1.0),
                    ),
                ]
            ).render(ax, pd.DataFrame(rows))
            self._apply_standard_format(
                ax,
                title="OOF evidence",
                xlabel="",
                ylabel="",
                append_stage=False,
            )
        else:
            ax.axis("off")
        return ax

    def plot_correction_preservation_scorecard(
        self,
        results_store: dict[str, dict[str, Any]],
        selected_method: str,
        ax: plt.Axes | None = None,
    ) -> plt.Axes:
        """Plot actual-sample structure metrics used by AUTO correction."""
        try:
            import patchworklib as pw
        except ImportError:
            raise ImportError("patchworklib is required for this plot.")

        if ax is None:
            current_ax = pw.Brick(
                figsize=(3.6, 4.0), label="correction_preservation_scorecard"
            )
        else:
            current_ax = ax

        results_store = self._eligible_correction_results(
            results_store, context="correction preservation scorecard"
        )
        if not results_store:
            current_ax.axis("off")
            return current_ax

        rows = []
        for method, result in results_store.items():
            method_label = _format_correction_method_label(method)
            rows.append(
                {
                    "method": method,
                    "label": method_label,
                    "selected": method == selected_method,
                    "sample_structure_score": result.get(
                        "sample_structure_score"
                    ),
                    "Trustworthiness": result.get(
                        "sample_structure_metrics", {}
                    ).get("sample_structure_trustworthiness"),
                    "Distance rank preservation": result.get(
                        "sample_structure_metrics", {}
                    ).get("sample_structure_rank_preservation"),
                    "Distance scale preservation": result.get(
                        "sample_structure_metrics", {}
                    ).get("sample_structure_scale_preservation"),
                    "auto_score": result.get("auto_score"),
                }
            )

        summary_df = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)
        metric_cols = [
            "Trustworthiness",
            "Distance rank preservation",
            "Distance scale preservation",
        ]
        metric_labels = [
            "Trustworthiness",
            "Distance-rank\npreservation",
            "Distance-scale\npreservation",
        ]
        for col in ["auto_score", "sample_structure_score", *metric_cols]:
            summary_df[col] = pd.to_numeric(summary_df[col], errors="coerce")
        summary_df = summary_df.dropna(subset=metric_cols, how="all")
        summary_df = summary_df.sort_values(
            by=["auto_score", "label"], ascending=[False, True]
        ).reset_index(drop=True)

        if summary_df.empty:
            current_ax.axis("off")
            return current_ax

        MetricScorecardRenderer(
            [
                ScorecardMetricSpec(column, label)
                for column, label in zip(metric_cols, metric_labels)
            ]
        ).render(current_ax, summary_df)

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
