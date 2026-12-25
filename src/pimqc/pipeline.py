"""End-to-end orchestration from input tables to structured stage results.

``run_pipeline`` constructs the dataset, executes QA checkpoints, runs the
three explicit filtering actions, correction, imputation, and normalization,
then builds the report input. Every processing and assessment call returns a
``StageResult``; the pipeline keeps stage tables, results, assessments, and
metrics in explicit mappings. With no ``output_dir`` it performs the complete
calculation in memory and skips filesystem export, plotting, and reporting.
The pipeline dispatches mask sensitivity after imputation and reweights the
completed AUTO scorecards before report compilation.
"""

from dataclasses import dataclass, field
from collections.abc import Mapping
from datetime import datetime
import os
from pathlib import Path
from typing import Any

import pandas as pd
from loguru import logger

from ._version import __version__
from .core import MetaboDataset
from .config import WeightSensitivityConfig, validate_pipeline_params
from .io import ensure_directory
from .runtime import log_execution_time
from .reporting import ReportInput
from .reporting import utils as ru
from .dataset import MetaboDatasetBuilder
from .processing.assessment import AssessmentDiagnostics, QualityAssessor
from .processing.filtering import FilteringOrchestrator
from .processing.correction import SignalCorrector
from .processing.imputation import MissingValueImputer
from .processing.normalization import DataNormalizer
from .processing.stage import StageResult


_AUTO_STAGES = {
    "correction": ("signal_correction", "03_Corrected_Data"),
    "imputation": ("missing_value_imputation", "05_Imputation"),
    "normalization": ("normalization", "06_Normalized_Data"),
}


def run_weight_sensitivity(
    stage_results: Mapping[str, StageResult | None],
    *,
    output_dir: str | Path | None = None,
    config: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Re-rank the frozen AUTO scorecards of completed pipeline stages.

    Supply the stage-result mapping used by the report and, optionally, the
    pipeline output root and its WeightSensitivity configuration. An explicit
    call runs the configured stages regardless of the automatic enable flag.
    Deferred stages have no result and are omitted. Attach each analysis to
    its original StageResult so subsequent report generation can include it.
    """
    from .statistics.sensitivity_output import run_stage_weight_sensitivity

    settings = WeightSensitivityConfig.model_validate(config or {})
    analyses = {}
    for stage in settings.stages:
        key, folder = _AUTO_STAGES[stage]
        result = stage_results.get(key)
        if result is not None:
            result.weight_sensitivity = run_stage_weight_sensitivity(
                result,
                stage=stage,
                config={"step": settings.step},
                output_dir=Path(output_dir) / folder
                if output_dir is not None
                else None,
            )
            analyses[stage] = result.weight_sensitivity
    return analyses


@dataclass
class PipelineResult:
    """Carry all in-memory products of one end-to-end pipeline execution."""

    stage_tables: dict[str, MetaboDataset]
    stage_results: dict[str, StageResult[Any]]
    assessments: dict[str, StageResult[AssessmentDiagnostics]]
    pipeline_metrics: dict[str, Any]
    qa_metrics: dict[str, Any]
    report_input: ReportInput
    output_dir: Path | None = None
    report_generated: bool = False
    filtering_results: dict[str, StageResult[Any]] = field(default_factory=dict)

    @property
    def data(self) -> MetaboDataset:
        """Return normalized data, or the imputed matrix when target gaps
        remain.
        """
        if "normalized" in self.stage_tables:
            return self.stage_tables["normalized"]
        return self.stage_tables["imputed"]

    @property
    def weight_sensitivity(self) -> dict[str, dict[str, Any]]:
        """Return enabled stage analyses without copying frozen scorecards."""
        return {
            stage: result.weight_sensitivity
            for stage, (key, _) in _AUTO_STAGES.items()
            if (result := self.stage_results.get(key)) is not None
            and result.weight_sensitivity is not None
        }

    @property
    def mask_sensitivity(self) -> dict[str, Any] | None:
        """Return the optional Step 05 artificial mask sensitivity tables."""
        result = self.stage_results.get("missing_value_imputation")
        return result.mask_sensitivity if result is not None else None


def normalization_skip_reason(
    imputation_result: StageResult[MetaboDataset],
) -> str | None:
    """Explain a deferred normalization using the imputer's target-cell
    audit.
    """
    routing = imputation_result.audit.metrics.get("missingness_routing", {})
    count = routing.get("retained_target_na_count", 0)
    if count:
        entries = imputation_result.audit.route_entries
        retained = entries.loc[entries["action"].eq("retained_na")]
        affected = retained["feature"].nunique()
        explanation = ""
        if routing.get("policy") == "joint_tests":
            deferred = retained["reason"].str.startswith("joint_tests_").sum()
            explanation = (
                f"The paired Subject tests deferred {deferred} original "
                "cell(s) for sensitivity analysis. "
            )
        return (
            f"Imputation retained {count} missing QC or Subject target cell(s) "
            f"across {affected} feature(s). "
            f"{explanation}"
            "Normalization requires a complete target matrix. "
            "The imputation cell audit lists the affected features and samples."
        )
    return None


def compile_stage_report(
    stage_results: Mapping[str, StageResult],
    assessments: Mapping[str, StageResult],
    params: Mapping[str, Any],
    output_dir: str | Path | None = None,
    *,
    export_pdf: bool = True,
) -> tuple[ReportInput, bool]:
    """Assemble completed stages in processing order and optionally write their
    report.
    """
    pipeline_metrics = {
        key: result.audit.metrics for key, result in stage_results.items()
    }
    if "normalization" not in stage_results:
        reason = normalization_skip_reason(
            stage_results["missing_value_imputation"]
        )
        pipeline_metrics["normalization"] = {
            "execution_status": "not_run",
            "reason": reason,
        }

    correction_keys = {
        "Intra-batch corrected": "intra_batch_correction",
        "Inter-batch corrected": "inter_batch_correction",
    }
    qa_metrics = {}
    qa_audits = {}
    for key, result in assessments.items():
        audit = result.audit
        if key.startswith("signal_correction/"):
            name = key.split("/", 1)[1]
            qa_metrics[correction_keys.get(name, "global_correction")] = (
                audit.metrics
            )
        else:
            name = (
                key
                if audit.skipped
                else audit.plot_payload.data.context.pipeline_stage or key
            )
            qa_metrics[key] = audit.metrics
        if not audit.skipped:
            qa_audits[name] = audit

    raw = stage_results["raw_dataset"]
    resolved_config = dict(params)
    weights_run = {
        name: stage_results[key].weight_sensitivity
        for name, (key, _) in _AUTO_STAGES.items()
        if key in stage_results
        and stage_results[key].weight_sensitivity is not None
    }
    if weights_run and not params.get("WeightSensitivity", {}).get("enabled"):
        resolved_config["WeightSensitivity"] = {
            **params.get("WeightSensitivity", {}),
            "enabled": True,
            "stages": list(weights_run),
        }
        steps = {payload.get("step") for payload in weights_run.values()}
        if len(steps) == 1 and None not in steps:
            resolved_config["WeightSensitivity"]["step"] = steps.pop()
    elif not weights_run and params.get("WeightSensitivity", {}).get("enabled"):
        resolved_config["WeightSensitivity"] = {
            **params["WeightSensitivity"],
            "enabled": False,
        }
    mask_run = (
        stage_results["missing_value_imputation"].mask_sensitivity is not None
    )
    if mask_run != bool(
        params.get("MissingValueImputer", {}).get("mask_sensitivity")
    ):
        resolved_config["MissingValueImputer"] = {
            **params.get("MissingValueImputer", {}),
            "mask_sensitivity": mask_run,
        }
    folder = "07_Report_Summary"
    assets = {}
    if output_dir is not None:
        assets = ru.VisualAssetReporter(
            base_dir=str(output_dir)
        ).compile_assessor_report(
            audits=qa_audits,
            stage_results=stage_results,
            report_folder=folder,
            is_multi_batch=raw.data.is_multi_batch,
        )
    report = ReportInput(
        pipeline_metrics=pipeline_metrics,
        qa_metrics=qa_metrics,
        resolved_config=resolved_config,
        metadata={
            "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "version": __version__,
            "mode": raw.audit.metrics.get("mode", "N/A"),
            "is_multi_batch": raw.data.is_multi_batch,
        },
        asset_manifest=assets,
    )
    if output_dir is None:
        return report, False
    reporter = ru.NarrativeStatsReporter(base_dir=str(output_dir))
    reporter.generate_markdown(report, report_folder=folder)
    generated = export_pdf and bool(
        reporter.export_report(pdf_engine="weasyprint")
    )
    return report, generated


@log_execution_time
def _run_pipeline(
    meta_df: pd.DataFrame,
    int_df: pd.DataFrame,
    params: dict,
    output_dir: str | Path | None = None,
    *,
    weight_sensitivity: bool | None = None,
    mask_sensitivity: bool | None = None,
) -> PipelineResult:
    """Run the complete pi-metaboqc pipeline.

    Executes dataset construction, QA checkpoints, the three explicit
    filtering actions, signal correction, missingness-aware imputation,
    normalization when target cells are complete, and optional reporting.
    If target gaps remain under the selected policy, the last matrix is the
    imputed matrix
    and the report records why normalization was deferred. Omitting
    ``output_dir`` returns these products in memory.

    Args:
        meta_df (pd.DataFrame): The metadata pandas DataFrame.
        int_df (pd.DataFrame): The intensity pandas DataFrame.
        params (dict): The pipeline parameters dict.
        output_dir: Optional root directory for exported artifacts.
        weight_sensitivity: Optional override of ``WeightSensitivity.enabled``.
            None follows TOML/JSON; True enables and False disables the
            analysis.
            The configured step and stage subset are preserved. Enabled AUTO
            stages reuse their own scores, returning analyses through
            ``PipelineResult.weight_sensitivity`` and saving dashboards in
            their ordinary stage directories when output_dir is provided.
        mask_sensitivity: Optional override of
            ``MissingValueImputer.mask_sensitivity``.
            Refit the imputation candidates on additional artificial masks and
            return diagnostics through ``PipelineResult.mask_sensitivity``.

    Returns:
        Structured stage tables, diagnostics, metrics, and report status.
    """
    logger.info(f"pi-metaboqc version: {__version__}")

    # Normalize the in-memory configuration through the same strict schema as
    # TOML/JSON loading. This makes old section names and misspelled fields
    # fail before any stage starts and guarantees one precedence surface.
    if weight_sensitivity is not None and not isinstance(
        weight_sensitivity, bool
    ):
        raise TypeError("weight_sensitivity must be True, False, or None.")
    if mask_sensitivity is not None and not isinstance(mask_sensitivity, bool):
        raise TypeError("mask_sensitivity must be True, False, or None.")
    params = validate_pipeline_params(params)
    if weight_sensitivity is not None:
        # Validation produces a detached configuration. An execution override
        # must not mutate the caller's dictionary or reset precision/stages.
        params["WeightSensitivity"]["enabled"] = weight_sensitivity
    if mask_sensitivity is not None:
        params.setdefault("MissingValueImputer", {})["mask_sensitivity"] = (
            mask_sensitivity
        )

    # =========================================================================
    # Step 00: Environment Initialization
    # **Purpose & Function**:
    # Creates the root output directory only when artifacts are requested.
    # These explicit mappings are the hand-off contract between stages:
    # tables carry matrices, results carry metrics/audits, and assessments
    # carry observational QA diagnostics. With exports enabled, each stage
    # owns a dedicated subdirectory and follows compute -> export -> render.
    # =========================================================================
    logger.info("Step 00: Environment Initialization...")
    root_dir = ensure_directory(output_dir) if output_dir is not None else None
    if root_dir is None:
        logger.info("Running the pipeline without filesystem artifacts.")
    else:
        logger.info(f"Pipeline workspace securely mounted at: {root_dir}")

    def stage_dir(name: str) -> Path | None:
        """Resolve a stage artifact directory without creating it eagerly."""
        return (
            Path(os.path.join(root_dir, name)) if root_dir is not None else None
        )

    stage_results: dict[str, StageResult[Any]] = {}
    filtering_results: dict[str, StageResult[Any]] = {}
    assessments: dict[str, StageResult[AssessmentDiagnostics]] = {}
    stage_tables: dict[str, MetaboDataset] = {}

    # =========================================================================
    # Step 01: Dataset Construction
    # **Purpose & Function**:
    # Validates metadata and peak-table consistency, resolves duplicated
    # features and injection-order issues, aligns intensity columns to
    # metadata, and builds the composition-based `MetaboDataset` object.
    # Explicit zero intensities are converted to missing values. When an
    # output directory is supplied, the builder exports the raw matrix and
    # renders the global acquisition overview as part of this stage. The
    # builder returns its own DatasetAuditPayload with composition metrics
    # and a detached plot payload, just like the downstream processing actors.
    # =========================================================================
    logger.info("Step 01: Dataset Construction...")
    step1_dir = stage_dir("01_Raw_Data")
    dataset_builder = MetaboDatasetBuilder(
        meta_info=meta_df,
        int_df=int_df,
        pipeline_params=params,
    )
    raw_result = dataset_builder.run_build(output_dir=step1_dir)
    raw_data = raw_result.data
    stage_results["raw_dataset"] = raw_result
    stage_tables["raw"] = raw_data

    # =========================================================================
    # QA-Step 01: Quality Assessment of Raw Data
    # **Evaluation Logic**:
    # Establishes the unprocessed baseline with the fixed QA suite: QC and
    # batch correlation, QC RSD distribution, PCA and multivariate outlier
    # diagnostics, plus optional internal-standard or outlier-reference-
    # feature evaluations and control charts. These metrics provide the
    # comparison point for all later transformations.
    # =========================================================================
    logger.info("QA-Step 01: Quality Assessment of Raw Data...")
    qa_step1_dir = stage_dir("QA_01_Raw_Data")
    qa_raw_engine = QualityAssessor(data=raw_data, pipeline_params=params)
    qa_raw_result = qa_raw_engine.run_assessment(output_dir=qa_step1_dir)
    assessments["raw_dataset"] = qa_raw_result

    # =========================================================================
    # Step 02: Missing-Value Filtering
    # **Purpose & Function**:
    # Runs two explicit but dependent actions. First, pooled-QC and Actual
    # samples are screened by sample-level missingness; Blank and other
    # non-target roles remain intact. Second, the retained sample matrix is
    # evaluated for global, pooled-QC, and biological-group missingness.
    # Feature routing applies R-route eligibility, group/QC S-route rescue, or
    # exclusion. The independent sample and feature Audits retain counts,
    # reasons, thresholds, and plot payloads. The complete feature tracking
    # table is reused later by quality filtering and imputation.
    # =========================================================================
    logger.info("Step 02: Sample and Feature Missing-Value Filtering...")
    step2_dir = stage_dir("02_MV_Filtered")
    filtering_orchestrator = FilteringOrchestrator(
        data=raw_data,
        pipeline_params=params,
    )
    missingness_results = filtering_orchestrator.run_missingness(
        output_dir=step2_dir,
    )
    sample_mv_result = missingness_results.sample_result
    mv_filter_result = missingness_results.feature_result
    mv_filter_data = mv_filter_result.data
    filtering_results["sample_missing_value_filtering"] = sample_mv_result
    filtering_results["feature_missing_value_filtering"] = mv_filter_result
    stage_tables["sample_mv_filtered"] = sample_mv_result.data
    stage_results["sample_missing_value_filtering"] = sample_mv_result
    stage_results["high_mv_feature_filtering"] = mv_filter_result
    stage_tables["high_mv_filtered"] = mv_filter_data

    # =========================================================================
    # QA-Step 02: Quality Assessment of High-MV Filtered Data
    # **Evaluation Logic**:
    # Compares the post-filter matrix with the raw baseline to reveal the
    # effect of sample attrition and R/S routing on QC consistency, RSD,
    # PCA geometry, multivariate outliers, and reference-feature behaviour.
    # Filtering labels and attrition reasons remain authoritative in the
    # preceding processing Audits; this checkpoint describes only the state
    # of the retained matrix.
    # =========================================================================
    logger.info("QA-Step 02: Quality Assessment of High-MV Filtered Data...")
    qa_step2_dir = stage_dir("QA_02_MV_Filtered")
    qa_mv_filter_engine = QualityAssessor(
        data=mv_filter_data, pipeline_params=params
    )
    qa_mv_filter_result = qa_mv_filter_engine.run_assessment(
        output_dir=qa_step2_dir
    )
    assessments["high_mv_feature_filtering"] = qa_mv_filter_result

    # =========================================================================
    # Step 03: Signal Drift & Batch Effect Correction
    # **Purpose & Function**:
    # Evaluates one configured QC-anchored/global method or, in `Auto` mode,
    # compares SERRF, RUV-III, WaveICA 2.0, QC-RLSC, MetaNorm-rLOESS, QC-SVR,
    # MetaNorm-rGAM, MetaNorm-tGAM, TIGER, Cubic spline, and batch QC-RFSC
    # using the correction scorecard. QC-RLSC, QC-SVR,
    # and QC-RFSC fit feature-wise drift from QC samples; multi-batch runs
    # also evaluate batch alignment where applicable. Only the selected
    # method's stage matrices cross the StageResult boundary; candidate
    # metrics remain in `CorrectionAuditPayload.candidate_results`. Blanks are
    # excluded from fitting where supported and receive frozen-model
    # corrections in output.
    # =========================================================================
    logger.info("Step 03: Signal Drift & Batch Effect Correction...")
    step3_dir = stage_dir(_AUTO_STAGES["correction"][1])
    sc_engine = SignalCorrector(data=mv_filter_data, pipeline_params=params)
    correction_result = sc_engine.run_signal_correction(output_dir=step3_dir)
    corrected_stages = correction_result.data
    stage_results["signal_correction"] = correction_result
    for stage_name, stage_data in corrected_stages.items():
        stage_tables[f"corrected/{stage_name}"] = stage_data
    final_corr_data = list(corrected_stages.values())[-1]

    # =========================================================================
    # QA-Step 03: Quality Assessment of Signal Corrected Data
    # **Evaluation Logic**:
    # Assesses every selected correction stage, rather than every candidate
    # evaluated internally. The comparison shows whether drift and batch
    # effects improved, while checking for unintended changes to sample
    # structure and reference-feature behaviour.
    # =========================================================================
    logger.info("QA-Step 03: Quality Assessment of Signal Corrected Data...")
    qa_step3_dir = stage_dir("QA_03_Corrected_Data")
    for stage_name, stage_data in corrected_stages.items():
        logger.info(
            f"QA-Step 03: Quality Assessment for corrected stage "
            f"'{stage_name}'..."
        )
        qa_corr_engine = QualityAssessor(
            data=stage_data, pipeline_params=params
        )
        qa_corr_result = qa_corr_engine.run_assessment(
            output_dir=(
                Path(os.path.join(qa_step3_dir, stage_name))
                if qa_step3_dir is not None
                else None
            )
        )
        assessments[f"signal_correction/{stage_name}"] = qa_corr_result

    # =========================================================================
    # Step 04: Low-Quality Feature Filtering
    # **Purpose & Function**:
    # Uses the previous pass's explicit R/S-route labels. It first removes
    # features whose mean Blank/QC ratio exceeds its tolerance. The QC-RSD
    # screen applies to R-route features and to S-route features when
    # rescued_qc_rsd_policy resolves to "evaluate". The audit table records
    # both checks, any exemption and the resulting retention decision.
    # =========================================================================
    logger.info("Step 04: Low-Quality Feature Filtering...")
    step4_dir = stage_dir("04_Quality_Filtered")
    filtering_orchestrator.run_quality(
        data=final_corr_data,
        output_dir=step4_dir,
    )
    assert filtering_orchestrator.result is not None
    low_quality_filter_result = filtering_orchestrator.result.quality_result
    assert low_quality_filter_result is not None
    low_quality_filter_data = low_quality_filter_result.data
    filtering_results["feature_quality_filtering"] = low_quality_filter_result
    stage_results["low_quality_feature_filtering"] = low_quality_filter_result
    stage_tables["quality_filtered"] = low_quality_filter_data

    # =========================================================================
    # QA-Step 04: Quality Assessment of Quality Filtered Data
    # **Evaluation Logic**:
    # Checks whether Blank/QC and RSD-based feature removal changed QC
    # consistency or sample structure before imputation. The retained-feature
    # set and removal reasons are documented by the preceding StageResult.
    # =========================================================================
    logger.info(
        "QA-Step 04: Quality Assessment of Low-Quality Filtered Data..."
    )
    qa_step4_dir = stage_dir("QA_04_Quality_Filtered")
    qa_low_quality_filter_engine = QualityAssessor(
        data=low_quality_filter_data, pipeline_params=params
    )
    qa_low_quality_filter_result = qa_low_quality_filter_engine.run_assessment(
        output_dir=qa_step4_dir
    )
    assessments["low_quality_feature_filtering"] = qa_low_quality_filter_result

    # =========================================================================
    # Step 05: Missing Value Imputation
    # **Purpose & Function**:
    # Route each target gap using its origin, role, batch, observed support
    # and declared censoring evidence. AUTO compares candidate reconstructions
    # of held-out observations. Blank columns are preserved.
    # =========================================================================
    logger.info("Step 05: Missing Value Imputation...")
    step5_dir = stage_dir(_AUTO_STAGES["imputation"][1])
    imp_engine = MissingValueImputer(
        data=low_quality_filter_data, pipeline_params=params
    )
    imputation_result = imp_engine.run_imputation(output_dir=step5_dir)
    if params["MissingValueImputer"]["mask_sensitivity"]:
        imp_engine.run_mask_sensitivity(imputation_result, output_dir=step5_dir)
    imputed_data = imputation_result.data
    stage_results["missing_value_imputation"] = imputation_result
    stage_tables["imputed"] = imputed_data

    # =========================================================================
    # QA-Step 05: Quality Assessment of Imputed Data
    # **Evaluation Logic**:
    # Checks whether completing missing values introduced distributional,
    # QC-consistency, or sample-structure shifts. The imputation StageResult,
    # rather than QA, carries the selected method and candidate benchmarks.
    # =========================================================================
    logger.info("QA-Step 05: Quality Assessment of Imputed Data...")
    qa_step5_dir = stage_dir("QA_05_Imputed_Data")
    qa_imp_engine = QualityAssessor(data=imputed_data, pipeline_params=params)
    qa_imp_result = qa_imp_engine.run_assessment(output_dir=qa_step5_dir)
    assessments["missing_value_imputation"] = qa_imp_result

    # =========================================================================
    # Step 06: Data Normalization
    # **Purpose & Function**:
    # Removes sample-wise scale effects and stabilizes intensity variance using
    # robust-log-only, TIC, Median, PQN, MDFC, Quantile, or VSN processing.
    # TIC/Median/PQN/MDFC apply robust Log2 afterward; Quantile operates on a
    # robust-logged view; VSN applies its intrinsic generalized log. `Auto`
    # scores fixed candidates with QC RLE, variance/structure diagnostics, and
    # sample-structure preservation, then selects one conservative method.
    # Blank samples are permanently excluded from the normalized output, and
    # the Auto passport is kept in the processing StageResult and optional CSV.
    # =========================================================================
    skip_reason = normalization_skip_reason(imputation_result)
    if skip_reason:
        logger.info(f"Step 06 deferred. {skip_reason}")
    else:
        logger.info("Step 06: Data Normalization...")
        norm_engine = DataNormalizer(imputed_data, pipeline_params=params)
        normalization_result = norm_engine.run_normalization(
            output_dir=stage_dir(_AUTO_STAGES["normalization"][1])
        )
        normalized_data = normalization_result.data
        stage_results["normalization"] = normalization_result
        stage_tables["normalized"] = normalized_data

        logger.info("QA-Step 06: Quality Assessment of Normalized Data...")
        assessments["normalization"] = QualityAssessor(
            data=normalized_data, pipeline_params=params
        ).run_assessment(output_dir=stage_dir("QA_06_Norm_Data"))

    # =========================================================================
    # Step 07: Sequential Audit Report Compilation
    # **Purpose & Function**:
    # Draws four cross-stage QA dashboards directly from saved assessment
    # Audits, in processing order, without recalculating distances or reading
    # intermediate SVG panels. RSD, PCA, correlation, and outlier grids each
    # share their project-wide legend. ReportInput then combines stage metrics,
    # QA metrics, the validated configuration, package version, metadata, and
    # the asset manifest for comprehensive and brief Markdown reports plus the
    # configured PDF output. Without an output folder, ReportInput remains
    # available but no report files are generated.
    # =========================================================================
    if params["WeightSensitivity"]["enabled"]:
        run_weight_sensitivity(
            stage_results,
            output_dir=root_dir,
            config=params["WeightSensitivity"],
        )
    report_input, report_generated = compile_stage_report(
        stage_results, assessments, params, root_dir
    )

    logger.success("PI-METABOQC PIPELINE COMPLETED SUCCESSFULLY.")
    pipeline_result = PipelineResult(
        stage_tables=stage_tables,
        stage_results=stage_results,
        assessments=assessments,
        pipeline_metrics=report_input.pipeline_metrics,
        qa_metrics=report_input.qa_metrics,
        report_input=report_input,
        output_dir=root_dir,
        report_generated=report_generated,
        filtering_results=filtering_results,
    )
    return pipeline_result


def run_pipeline(
    meta_df,
    int_df,
    params,
    output_dir=None,
    *,
    weight_sensitivity=None,
    mask_sensitivity=None,
    checkpoint_dir=None,
    resume=True,
):
    """Run the standard pipeline with optional trusted local stage checkpoints.

    Explicit checkpoint_dir saves each computed StageResult atomically before
    export and rendering. resume verifies stage inputs, settings and code before
    reuse. Passing resume=False recomputes and replaces these checkpoints.
    """
    from .runtime.checkpoints import pipeline_checkpoints

    with pipeline_checkpoints(checkpoint_dir, output_dir, resume):
        return _run_pipeline(
            meta_df,
            int_df,
            params,
            output_dir,
            weight_sensitivity=weight_sensitivity,
            mask_sensitivity=mask_sensitivity,
        )
