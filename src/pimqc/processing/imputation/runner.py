"""Export and visualize completed missing-value imputation results.

The runner keeps benchmark arrays and candidate metrics in ``StageResult`` and
uses them to render the selected method or AUTO diagnostics. The processor
therefore remains responsible for transformation rather than file operations.
"""

from __future__ import annotations

import pandas as pd
from loguru import logger

from ..audit import ImputationAuditPayload
from ..stage import StageResult, StageRunner
from ...plotting.imputation import ImputationPlotter
from ...core import MetaboDataset
from .holdout_diagnostics import DIAGNOSTIC_FIELDS


class ImputationStageRunner(StageRunner["MissingValueImputer", MetaboDataset]):
    """Run imputation while keeping calculation artifacts in StageResult."""

    def compute(self) -> StageResult[MetaboDataset]:
        """Compute the completed matrix and retain benchmark arrays."""
        return self.processor.transform_imputation()

    def export(self, result: StageResult[MetaboDataset]) -> None:
        """Write the completed matrix using the selected method label."""
        assert self.output_dir is not None
        audit = result.require_audit(ImputationAuditPayload)
        from ...reporting.tables import export_auto_candidate_table

        export_auto_candidate_table(
            result, self.output_dir / "Imputation_Auto_Summary.csv"
        )
        filename = (
            "Imputed_Data_NotRequired.csv"
            if audit.skipped
            else f"Imputed_Data_{audit.selected_label}.csv"
        )
        result.data.annotated_frame().to_csv(self.output_dir / filename)
        audit.route_entries.to_csv(
            self.output_dir / "Imputation_Cell_Routes.csv", index=False
        )
        completion = audit.metrics.get("missingness_routing", {}).get(
            "completion", {}
        )
        completion_tables = {
            "Features": [
                "feature",
                "reason",
                "original_subject_observations",
                "original_qc_observations",
                "unresolved_analytical_cells",
            ],
            "Samples": ["sample", "reason", "batch", "role"],
        }
        for axis, fields in completion_tables.items():
            path = self.output_dir / f"Imputation_Excluded_{axis}.csv"
            records = completion.get(f"excluded_{axis.lower()}", [])
            if records:
                pd.DataFrame(records, columns=fields).to_csv(path, index=False)
            else:
                path.unlink(missing_ok=True)
        from .sensitivity import export_mask_sensitivity

        export_mask_sensitivity(result.mask_sensitivity, self.output_dir)
        mask = audit.metrics.get("evaluation_mask", {})
        predictions_path = (
            self.output_dir / "Imputation_Holdout_Predictions.csv.gz"
        )
        snapshots = []
        if not audit.mask_entries.empty:
            coordinates = audit.mask_entries.loc[
                audit.mask_entries.status.eq("held_out")
            ]
            for method, (
                metrics,
                truth,
                predicted,
            ) in audit.candidate_results.items():
                source = metrics.get("prediction_source")
                if source is not None and len(source) == len(coordinates):
                    snapshots.append(
                        coordinates.drop(columns="status").assign(
                            method=method,
                            source=source,
                            truth_log2p1=truth,
                            predicted_log2p1=predicted,
                        )
                    )
        if snapshots:
            pd.concat(snapshots, ignore_index=True).to_csv(
                predictions_path, index=False
            )
        else:
            predictions_path.unlink(missing_ok=True)
        diagnostics_path = (
            self.output_dir / "Imputation_Holdout_Diagnostics.csv"
        )
        if snapshots:
            rows = [
                {
                    "method": item["method"],
                    **(item.get("holdout_diagnostics") or {}),
                }
                for item in audit.metrics["selection"]["candidate_results"]
            ]
            pd.DataFrame(rows, columns=["method", *DIAGNOSTIC_FIELDS]).to_csv(
                diagnostics_path, index=False
            )
        else:
            diagnostics_path.unlink(missing_ok=True)
        if mask:
            settings = {
                k: mask[k] for k in ("strategy", "seed", "requested_fraction")
            }
            if "model_seed" in mask:
                settings["model_seed"] = mask["model_seed"]
            pd.DataFrame(mask["strata"]).assign(**settings).to_csv(
                self.output_dir / "Imputation_Mask_Support.csv",
                index=False,
            )
            audit.mask_entries.to_csv(
                self.output_dir / "Imputation_Mask_Cells.csv",
                index=False,
            )
        else:
            for name in (
                "Imputation_Mask_Support.csv",
                "Imputation_Mask_Cells.csv",
            ):
                (self.output_dir / name).unlink(missing_ok=True)

    def render(self, result: StageResult[MetaboDataset]) -> None:
        """Render selected-method and candidate diagnostics."""
        assert self.output_dir is not None
        audit = result.require_audit(ImputationAuditPayload)
        if audit.skipped:
            return
        logger.info("Generating diagnostic plots for imputation...")
        if audit.plot_payload is None:
            raise ValueError("Imputation plot payload is unavailable.")
        plotter = ImputationPlotter(audit.plot_payload)
        selected_method = audit.selected_method
        selected_label = audit.selected_label
        renderable = {
            method: candidate
            for method, candidate in audit.candidate_results.items()
            if candidate[0].get("status", "ok") == "ok"
            and len(candidate[1]) > 0
            and len(candidate[2]) > 0
        }
        if selected_method not in renderable:
            logger.info(
                "No supported masked benchmark for the selected imputer; "
                "skipping its benchmark dashboard. See the audit instead."
            )
            dashboard = plotter.plot_imputation_routing_dashboard()
            if dashboard is not None:
                plotter.save_and_show_pw(
                    pw_obj=dashboard,
                    file_path=str(self.output_dir / "Imputation_Routing.svg"),
                )
            dashboard = None
        elif audit.is_auto:
            dashboard = plotter.plot_imputation_auto_dashboard(
                audit.candidate_results,
                selected_method=selected_method,
            )
        else:
            metrics, true_values, predicted_values = renderable[selected_method]
            dashboard = plotter.plot_imputation_method_dashboard(
                metrics=metrics,
                true_vals=true_values,
                pred_vals=predicted_values,
                method_name=selected_label,
            )
        if dashboard is not None:
            path = self.output_dir / (
                f"Imputation_Dashboard_{selected_label}.svg"
            )
            plotter.save_and_show_pw(
                pw_obj=dashboard,
                file_path=str(path),
            )
            logger.info(f"Imputation dashboard saved as: {path}")

        appendix = (
            # The appendix requires the complete candidate cache, including
            # unsupported candidates.  The dashboard renders those candidates
            # as explicit status panels instead of silently dropping them.
            plotter.plot_imputation_nrmse_appendix_dashboard(
                audit.candidate_results,
                selected_method=selected_method,
            )
            if audit.is_auto and audit.has_candidate_cache
            else None
        )
        if appendix is not None:
            path = self.output_dir / (
                f"Imputation_Candidate_Dashboard_{selected_label}.svg"
            )
            plotter.save_and_show_pw(
                pw_obj=appendix,
                file_path=str(path),
            )
            logger.info(f"Imputer candidate NRMSE grid saved as: {path}")
