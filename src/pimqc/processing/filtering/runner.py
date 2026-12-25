"""Export and visualize completed sample and feature filtering results.

The runners keep high-missing sample removal, R/S-route assignment, and
low-quality feature rules inside ``FeatureFilter`` while moving CSV output and
dashboard construction into explicit post-transformation lifecycle phases.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Mapping

import pandas as pd
from loguru import logger

from ..audit import (
    MissingValueFilterAuditPayload,
    QualityFilterAuditPayload,
    SampleFilterAuditPayload,
)
from ..stage import StageResult, StageRunner
from ...plotting.filtering import FilteringPlotter
from ...core import MetaboDataset

if TYPE_CHECKING:
    from .analysis import FeatureFilter


def _export_missingness_diagnostics(
    path: Path, audit: MissingValueFilterAuditPayload
):
    for key, filename, include_index in (
        (
            "missingness_distribution_diagnostics",
            "Missingness_Distribution_Diagnostics.csv",
            False,
        ),
        ("subject_test_summary", "Subject_Test_Summary.csv", True),
        ("batch_absence_evidence", "Batch_Absence_Evidence.csv", False),
    ):
        table = audit.tables.get(key)
        output = path / filename
        if isinstance(table, pd.DataFrame) and not table.empty:
            table.to_csv(output, index=include_index)
        else:
            output.unlink(missing_ok=True)


def _render_missingness_dashboard(
    path: Path, audit: MissingValueFilterAuditPayload
):
    """Publish the thresholds and routing flow once for either Step 02 entry
    point.
    """
    payload = audit.plot_payload
    plotter = FilteringPlotter(payload)
    dashboard = plotter.plot_mv_filtering_dashboard(
        tracking_df=audit.feature_tracking,
        active_base_tol=payload.active_base_tolerance,
        mnar_group_mv_tol=payload.mnar_group_mv_tolerance,
        mnar_qc_mv_tol=payload.mnar_qc_mv_tolerance,
        mnar_int_threshold=payload.mnar_intensity_threshold,
        mnar_intensity_pct=payload.mnar_intensity_percentile,
    )
    for suffix in (".pdf", ".svg"):
        (path / f"MV_Threshold_Diagnostics{suffix}").unlink(missing_ok=True)
        if dashboard is None:
            (path / f"MV_Classification_Dashboard{suffix}").unlink(
                missing_ok=True
            )
    if dashboard is not None:
        target = path / "MV_Classification_Dashboard.svg"
        plotter.save_and_show_pw(pw_obj=dashboard, file_path=str(target))
        logger.info(f"MV classification dashboard saved as: {target}")


def feature_filtering_decisions(
    missingness: pd.DataFrame, quality: pd.DataFrame
) -> pd.DataFrame:
    """Link full Step 02 tracking with the two sequential Step 04 gates."""
    screened_out = missingness["Stage1_Status"].eq("INVALID")
    expected_ids = missingness.index[~screened_out]
    if (
        not missingness.index.is_unique
        or not quality.index.is_unique
        or not expected_ids.symmetric_difference(quality.index).empty
    ):
        raise ValueError(
            "Step 04 IDs must match the unique features retained by Step 02."
        )
    result = missingness.join(quality, how="left", validate="one_to_one")
    decision = pd.Series("removed_missingness", index=result.index)
    dropped = result["Stage2_Status"].eq("Drop")
    decision.loc[result["Stage2_Status"].eq("Keep")] = "retained"
    # Step 04 skips the RSD check for any feature dropped at the Blank/QC gate,
    # including an unevaluable ratio. Its detailed reason remains in
    # Ratio_Check.
    decision.loc[dropped & result["RSD_Check"].eq("Skipped")] = (
        "removed_blank_qc"
    )
    decision.loc[dropped & result["RSD_Check"].ne("Skipped")] = "removed_qc_rsd"
    if (
        not result.loc[expected_ids, "Stage2_Status"]
        .isin(["Keep", "Drop"])
        .all()
    ):
        raise ValueError(
            "Step 04 tracking contains an unknown quality decision."
        )
    result.insert(0, "final_decision", decision)
    return result


class SampleFilteringStageRunner(StageRunner["FeatureFilter", MetaboDataset]):
    """Run and export the sample-level high-missingness filter."""

    def compute(self) -> StageResult[MetaboDataset]:
        """Remove high-missingness analytical samples."""
        return self.processor.filter_samples_by_missingness()

    def export(self, result: StageResult[MetaboDataset]) -> None:
        """Write the retained sample matrix and its attrition table."""
        assert self.output_dir is not None
        result.data.annotated_frame().to_csv(
            self.output_dir / "Filtered_Data_High-MV_Samples.csv"
        )
        audit = result.require_audit(SampleFilterAuditPayload)
        audit.sample_tracking.to_csv(
            self.output_dir / "Filtering_Tracking_High-MV_Samples.csv"
        )

    def render(self, result: StageResult[MetaboDataset]) -> None:
        """Keep the sample action tabular; its panel belongs to Feature MV.

        A sample missingness action remains independently executable and
        produces a typed audit plus CSV artifacts. Its diagnostic is not an
        independent one-panel dashboard: when a Feature MV action receives
        this result explicitly, that action composes the sample panel into
        its multi-step filtering dashboard.
        """
        result.require_audit(SampleFilterAuditPayload)


class MissingValueFilteringStageRunner(
    StageRunner["FeatureFilter", MetaboDataset]
):
    """Run missingness classification and its feature-retention dashboard."""

    def compute(self) -> StageResult[MetaboDataset]:
        """Assign and retain accepted R-route or S-route features."""
        return self.processor.filter_missing_values()

    def export(self, result: StageResult[MetaboDataset]) -> None:
        """Write sample and feature filtering matrices and tracking tables."""
        assert self.output_dir is not None
        audit = result.require_audit(MissingValueFilterAuditPayload)
        # Preserve both attrition levels because the feature stage is computed
        # from the already sample-filtered matrix.
        audit.sample_filtered_data.annotated_frame().to_csv(
            self.output_dir / "Filtered_Data_High-MV_Samples.csv"
        )
        audit.sample_tracking.to_csv(
            self.output_dir / "Filtering_Tracking_High-MV_Samples.csv"
        )
        result.data.annotated_frame().to_csv(
            self.output_dir / "Filtered_Data_High-MV_Features.csv"
        )
        audit.feature_tracking.to_csv(
            self.output_dir / "Filtering_Tracking_High-MV_Features.csv"
        )
        _export_missingness_diagnostics(self.output_dir, audit)

    def render(self, result: StageResult[MetaboDataset]) -> None:
        """Render operational route assignment and feature retention."""
        assert self.output_dir is not None
        audit = result.require_audit(MissingValueFilterAuditPayload)
        _render_missingness_dashboard(self.output_dir, audit)
        logger.success("High-missing value feature filtering completed.")


class FeatureMissingValueFilteringStageRunner(
    StageRunner["FeatureMissingValueFilter", MetaboDataset]
):
    """Run feature-level missingness filtering on a prepared table."""

    def compute(self) -> StageResult[MetaboDataset]:
        """Classify and filter features without re-running sample filtering."""
        return self.processor.filter_features_by_missingness()

    def export(self, result: StageResult[MetaboDataset]) -> None:
        """Write feature filtering outputs and tracking tables."""
        assert self.output_dir is not None
        audit = result.require_audit(MissingValueFilterAuditPayload)
        audit.feature_tracking.to_csv(
            self.output_dir / "Filtering_Tracking_MV_Features.csv"
        )
        _export_missingness_diagnostics(self.output_dir, audit)
        result.data.annotated_frame().to_csv(
            self.output_dir / "Filtered_Data_MV_Features.csv"
        )

    def render(self, result: StageResult[MetaboDataset]) -> None:
        """Render the feature-level missingness dashboard."""
        assert self.output_dir is not None
        audit = result.require_audit(MissingValueFilterAuditPayload)
        _render_missingness_dashboard(self.output_dir, audit)
        logger.success("Feature missing-value filtering completed.")


class QualityFilteringStageRunner(StageRunner["FeatureFilter", MetaboDataset]):
    """Run blank-ratio and QC-RSD filtering and render its dashboard."""

    def __init__(
        self,
        processor: "FeatureFilter",
        output_dir: str | None,
        *,
        idx_mar: pd.Index | list[object] | None,
        idx_mnar: pd.Index | list[object] | None,
        missingness_tracking: pd.DataFrame | None = None,
        runtime_overrides: Mapping[str, object] | None = None,
        allowed_override_keys: frozenset[str] | set[str] | None = None,
    ) -> None:
        """Initialize the quality-filtering lifecycle.

        Args:
            processor: Filtering processor containing the source matrix.
            output_dir: Optional directory for tables and dashboards.
            idx_mar: Legacy name for optional R-route feature identifiers.
            idx_mnar: Legacy name for optional S-route feature identifiers.
            missingness_tracking: Optional complete Feature MV audit table used
                to render explicit cross-stage retention history.
            runtime_overrides: Named threshold overrides for this execution.
            allowed_override_keys: Permitted runtime configuration names.
        """
        super().__init__(
            processor,
            output_dir,
            runtime_overrides=runtime_overrides,
            allowed_override_keys=allowed_override_keys,
        )
        self.idx_mar = idx_mar
        self.idx_mnar = idx_mnar
        self.missingness_tracking = (
            None
            if missingness_tracking is None
            else missingness_tracking.copy(deep=True)
        )

    def compute(self) -> StageResult[MetaboDataset]:
        """Apply the low-quality feature rules."""
        return self.processor.filter_features_by_quality(
            idx_mar=self.idx_mar,
            idx_mnar=self.idx_mnar,
            missingness_tracking=self.missingness_tracking,
        )

    def export(self, result: StageResult[MetaboDataset]) -> None:
        """Write the retained matrix and feature-level audit table."""
        assert self.output_dir is not None
        audit = result.require_audit(QualityFilterAuditPayload)
        path = self.output_dir / "Filtered_Data_Low-quality_Features.csv"
        result.data.annotated_frame().to_csv(
            path, encoding="utf-8-sig", na_rep="NA"
        )
        audit.feature_tracking.to_csv(
            self.output_dir / "Filtering_Tracking_Low-quality_Features.csv",
            na_rep="N/A",
        )
        audit.tables["quality_filtering_summary"].to_csv(
            self.output_dir / "Quality_Filtering_Summary.csv"
        )
        decisions_path = self.output_dir / "Feature_Filtering_Decisions.csv"
        if self.missingness_tracking is not None:
            decisions = feature_filtering_decisions(
                self.missingness_tracking, audit.feature_tracking
            )
            # The per-stage tracking tables retain the underlying measurements.
            # This decision sheet follows each original feature through the
            # gates.
            mv_reason = decisions.get(
                "Reference_Basis",
                pd.Series("Missingness rules failed", index=decisions.index),
            )
            reasons = mv_reason.where(
                decisions.final_decision.eq("removed_missingness")
            )
            for decision, check, failure in (
                (
                    "removed_blank_qc",
                    "Ratio_Check",
                    "Blank/QC ratio exceeds the configured limit",
                ),
                (
                    "removed_qc_rsd",
                    "RSD_Check",
                    "QC-RSD exceeds the configured limit",
                ),
            ):
                matches = decisions.final_decision.eq(decision)
                reasons.loc[matches] = decisions.loc[matches, check].replace(
                    "Failed", failure
                )
            reader = decisions.reindex(
                columns=[
                    "quality_route",
                    "Zero_Detection_Batches",
                    "Ratio_Check",
                    "RSD_Check",
                    "Quality-filtering status",
                    "final_decision",
                ]
            ).copy()
            reader.loc[
                reader.final_decision.eq("removed_missingness"),
                "Quality-filtering status",
            ] = "Not reached"
            reader["exclusion_reason"] = reasons
            reader.to_csv(decisions_path)
        else:
            decisions_path.unlink(missing_ok=True)
        logger.info(
            f"Data after low-quality features filtering saved as: {path}"
        )

    def render(self, result: StageResult[MetaboDataset]) -> None:
        """Render the low-quality filtering dashboard."""
        assert self.output_dir is not None
        audit = result.require_audit(QualityFilterAuditPayload)
        plotter = FilteringPlotter(audit.plot_payload)
        # Rendering failures should not invalidate an already completed and
        # exported filtering transformation.
        try:
            dashboard = plotter.plot_quality_filtering_dashboard()
            if dashboard:
                path = self.output_dir / "Low-quality_Filtering_Dashboard.svg"
                plotter.save_and_show_pw(
                    pw_obj=dashboard,
                    file_path=str(path),
                )
                logger.info(
                    f"Low-quality Filter summary dashboard saved as: {path}"
                )
        except Exception as error:
            logger.error(
                "Grid of low-quality features filtering generation failed: "
                f"{error}"
            )
        logger.success("Low-quality features filtering completed.")
