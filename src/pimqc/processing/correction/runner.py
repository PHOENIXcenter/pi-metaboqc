"""Export and visualize completed signal-correction results.

``CorrectionStageRunner`` delegates numerical work and candidate selection to
``SignalCorrector``, then writes only the selected matrices and renders the
stage-specific dashboard and internal-standard diagnostics.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pandas as pd
from loguru import logger

from ...io import ensure_directory
from ..audit import CorrectionAuditPayload
from ..stage import StageResult, StageRunner
from .algorithms import (
    _format_correction_method_file_label,
    _format_correction_method_label,
)
from ...plotting.correction import CorrectionPlotter

if TYPE_CHECKING:
    from ...core import MetaboDataset

    # Resolve the quoted generic forward reference for static analyzers while
    # avoiding the runtime analysis/runner import cycle.


class CorrectionStageRunner(
    StageRunner["SignalCorrector", dict[str, "MetaboDataset"]]
):
    """Run correction while keeping artifact handling outside the processor."""

    def compute(self) -> StageResult[dict[str, MetaboDataset]]:
        """Evaluate candidates and return the selected correction stages."""
        return self.processor.transform_correction()

    def export(self, result: StageResult[dict[str, MetaboDataset]]) -> None:
        """Write selected correction stages and the fitted QC baseline."""
        assert self.output_dir is not None
        audit = result.require_audit(CorrectionAuditPayload)
        from ...reporting.tables import export_auto_candidate_table

        export_auto_candidate_table(
            result, self.output_dir / "Correction_Auto_Summary.csv"
        )
        method = audit.selected_method
        file_label = _format_correction_method_file_label(method)

        # Export only the stages selected for propagation; the original matrix
        # remains available through the processor and is never duplicated.
        for stage_name, frame in result.data.items():
            clean_name = stage_name.replace("\n", " ")
            prefix = clean_name.removesuffix(" corrected")
            if prefix == method or method in {
                "SERRF",
                "RUV-III",
                "WaveICA 2.0",
                "Cubic spline correction",
            }:
                file_name = f"{file_label}.csv"
            else:
                file_name = f"{prefix.replace(' ', '_')}_{file_label}.csv"
            frame.annotated_frame().to_csv(self.output_dir / file_name)
            if prefix == method:
                # Older single-stage exports repeated the method in the
                # filename.
                (
                    self.output_dir
                    / f"{prefix.replace(' ', '_')}_{file_label}.csv"
                ).unlink(missing_ok=True)

        predicted = audit.selected_prediction
        if predicted is not None:
            predicted.annotated_frame().to_csv(
                self.output_dir / f"QC_Fit_Base_{file_label}.csv"
            )
        self._export_oof_evidence(audit)
        rows = [
            {
                "method": label,
                "implementation": candidate.get("implementation"),
                **batch,
            }
            for label, candidate in audit.candidate_results.items()
            for batch in candidate.get("full_blocks", {}).get("by_batch", [])
        ]
        if rows:
            pd.DataFrame(rows).to_csv(
                self.output_dir / "Correction_Full_Block_Summary.csv",
                index=False,
            )

    def _export_oof_evidence(self, audit: CorrectionAuditPayload) -> None:
        """Write held-out gain and paired Full/OOF evidence with
        denominators.
        """
        summaries, features = [], []
        gain_summaries, gain_units = [], []
        for method, result in audit.plot_payload.candidate_results.items():
            constraint = result.get("oof_constraint") or {}
            gain = result.get("heldout_qc_gain") or {}
            eligible = (result.get("validation") or {}).get("eligible_for_auto")
            participates = (
                audit.is_auto
                and eligible
                and result.get("selection_mode") == "oof_scored"
            )
            summary = {
                "method": method,
                "selection_mode": result.get("selection_mode"),
                "eligible_for_auto": eligible,
                "score_in_auto": (
                    (result.get("score_components") or {}).get(
                        "oof_consistency"
                    )
                    or {}
                ).get("score")
                if participates
                else None,
            }
            for key in (
                "metric_basis",
                "status",
                "reason",
                "score",
                "conditional_score",
                "feature_coverage",
                "expected_feature_count",
                "paired_feature_count",
                "double_zero_feature_count",
                "expected_qc_count",
                "predicted_qc_count",
                "paired_qc_count",
                "rsd_gap",
                "d_ratio_gap",
            ):
                summary[key] = constraint.get(key)
            summary["heldout_qc_cell_coverage"] = constraint.get("coverage")
            for metric, quantiles in (
                constraint.get("directional_deltas") or {}
            ).items():
                for quantile, value in quantiles.items():
                    summary[f"{metric}_oof_minus_full_pp_{quantile}"] = value
            summaries.append(summary)
            features.extend(
                {"method": method, **row}
                for row in constraint.get("feature_evidence", [])
            )
            gain_summary = {
                "method": method,
                "selection_mode": result.get("selection_mode"),
                "eligible_for_auto": eligible,
                "score_in_auto": (
                    (result.get("score_components") or {}).get(
                        "heldout_qc_gain"
                    )
                    or {}
                ).get("score")
                if participates
                else None,
                "metric_basis": gain.get("metric_basis"),
                "status": gain.get("status"),
                "reason": gain.get("reason"),
                "score": gain.get("score"),
                "ci95_lower": (gain.get("ci95") or [None, None])[0],
                "ci95_upper": (gain.get("ci95") or [None, None])[1],
                "expected_unit_count": gain.get("expected_unit_count"),
                "scored_unit_count": gain.get("scored_unit_count"),
                "feature_score_count": gain.get("feature_score_count"),
                "feature_coverage": gain.get("feature_coverage"),
                "expected_qc_count": gain.get("expected_qc_count"),
                "predicted_qc_count": gain.get("predicted_qc_count"),
                "prediction_coverage": gain.get("prediction_coverage"),
                "score_by_batch": gain.get("score_by_batch"),
            }
            gain_summaries.append(gain_summary)
            gain_units.extend(
                {"method": method, **row}
                for row in gain.get("feature_evidence", [])
            )
        pd.DataFrame(summaries).to_csv(
            self.output_dir / "Correction_OOF_Consistency.csv", index=False
        )
        pd.DataFrame(
            features,
            columns=[
                "method",
                "feature_id",
                "paired",
                "expected_qc_count",
                "predicted_qc_count",
                "paired_qc_count",
                "full_qc_rsd",
                "oof_qc_rsd",
                "full_d_ratio",
                "oof_d_ratio",
                "double_zero_qc_rsd",
                "double_zero_d_ratio",
                "agreement",
            ],
        ).to_csv(self.output_dir / "Correction_OOF_Features.csv", index=False)
        pd.DataFrame(gain_summaries).to_csv(
            self.output_dir / "Correction_Heldout_QC_Gain.csv", index=False
        )
        pd.DataFrame(
            gain_units,
            columns=[
                "method",
                "feature_id",
                "batch",
                "fold_id",
                "raw_qc_count",
                "predicted_qc_count",
                "raw_qc_rsd",
                "heldout_qc_rsd",
                "relative_rsd_improvement",
                "gain_score",
                "complete_prediction",
            ],
        ).to_csv(
            self.output_dir / "Correction_Heldout_QC_Gain_FeatureBatchFold.csv",
            index=False,
        )

    def render(self, result: StageResult[dict[str, MetaboDataset]]) -> None:
        """Render the selected-method and candidate correction diagnostics."""
        assert self.output_dir is not None
        audit = result.require_audit(CorrectionAuditPayload)
        payload = audit.plot_payload
        plotter = CorrectionPlotter(payload)
        label = audit.selected_label
        method = audit.selected_method
        file_label = _format_correction_method_file_label(method)
        dashboard_label = file_label.replace(" ", "_")
        is_auto = audit.is_auto

        logger.info("Assembling correction diagnostic dashboard...")
        dashboard = plotter.plot_correction_dashboard(
            payload.candidate_results,
            label,
            include_auto_summary=(
                is_auto and len(payload.candidate_results) > 1
            ),
        )
        if dashboard is not None:
            path = self.output_dir / (
                f"Correction_Dashboard_{dashboard_label}.svg"
            )
            plotter.save_and_show_pw(
                pw_obj=dashboard,
                file_path=str(path),
            )

        if is_auto and len(payload.candidate_results) > 1:
            # Candidate comparison is an AUTO-only artifact; fixed-method runs
            # retain the smaller selected-method dashboard.
            candidate_dashboard = plotter.plot_correction_candidate_dashboard(
                results_store=payload.candidate_results,
                selected_method=label,
            )
            if candidate_dashboard is not None:
                path = self.output_dir / (
                    f"Correction_Candidate_Dashboard_{dashboard_label}.svg"
                )
                plotter.save_and_show_pw(
                    pw_obj=candidate_dashboard,
                    file_path=str(path),
                )
                logger.info(f"Correction candidate dashboard saved as: {path}")

        self._render_internal_standards(result, plotter, file_label)
        display_label = _format_correction_method_label(label)
        logger.success(f"Signal drift correction ({display_label}) completed.")

    def _render_internal_standards(
        self,
        result: StageResult[dict[str, MetaboDataset]],
        plotter: CorrectionPlotter,
        file_label: str,
    ) -> None:
        """Render internal-standard diagnostics using explicit stage context."""
        audit = result.require_audit(CorrectionAuditPayload)
        payload = audit.plot_payload
        if not payload.internal_standard_ids:
            return

        assert self.output_dir is not None
        method = audit.selected_method
        display_label = _format_correction_method_label(audit.selected_label)
        predicted = (
            payload.selected_prediction.annotated_frame()
            if payload.selected_prediction is not None
            else None
        )
        # Reconstruct the visual stage sequence without adding Original to the
        # exported StageResult payload.
        stage_dfs = {
            "Original": payload.source_data.annotated_frame(),
            **{
                name: dataset.annotated_frame()
                for name, dataset in payload.selected_stages.items()
            },
        }
        directory = ensure_directory(
            self.output_dir / "Internal_Standard_Scatters"
        )

        logger.info(f"Generating IS plots for {display_label}...")
        for feature, figure in plotter.plot_is_int_order_scatter(
            stage_dfs,
            predicted,
            payload.internal_standard_ids,
            audit.sample_type_column,
            audit.batch_column,
            audit.injection_order_column,
            audit.qc_label,
            audit.actual_label,
            payload.boundary_type,
        ):
            safe_feature = re.sub(r"[^a-zA-Z0-9]", "_", feature)
            path = directory / f"IS_Scatter_{safe_feature}_{file_label}.svg"
            plotter.save_and_show_pw(
                pw_obj=figure,
                file_path=str(path),
                show_plot=False,
            )

        if method in {"SERRF", "RUV-III", "WaveICA 2.0"} or predicted is None:
            logger.info(
                f"Bypassing IS baseline prediction for {display_label}."
            )
            return

        baseline = plotter.plot_pred_baseline_is(
            payload.source_data.annotated_frame(),
            predicted,
            payload.internal_standard_ids,
            audit.sample_type_column,
            audit.batch_column,
            audit.injection_order_column,
            audit.qc_label,
            audit.actual_label,
            method=method,
        )
        if baseline is not None:
            path = self.output_dir / f"Pred_Base_IS_{file_label}.svg"
            plotter.save_and_show_pw(
                pw_obj=baseline,
                file_path=str(path),
                show_plot=False,
            )
