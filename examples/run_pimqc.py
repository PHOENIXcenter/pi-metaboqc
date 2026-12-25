#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Automated Orchestration CLI for pi-metaboqc Pipeline.

This script provides a standardized command-line interface (CLI) to
execute the full metabolomics quality control workflow in a non-interactive,
headless terminal environment.

Examples from the repository root:

    python examples/run_pimqc.py --base-config \\
        src/pimqc/resources/demo/pipeline_parameters.toml
    python examples/run_pimqc.py -c study/config.toml -m study/meta.csv \\
        -i study/intensity.csv -o study/results
    python examples/run_pimqc.py -c study/config.toml -m study/meta.csv \\
        -i study/intensity.csv --quiet

Add --weight-sensitivity or --mask-sensitivity to enable either experiment.
"""

import argparse
import os
import sys
from importlib.resources import files

from loguru import logger

# =============================================================================
# PRE-FLIGHT CONFIGURATION & BACKEND INITIALIZATION
# -----------------------------------------------------------------------------
# Explicitly set the Matplotlib backend to 'Agg' (Anti-Grain Geometry).
# This is critical for headless server-side execution to prevent GUI
# dependencies and X11 display-related crashes during automated plotting.
# =============================================================================
import matplotlib as mpl

mpl.use("Agg")

# Import internal modules after backend initialization
import pimqc
from pimqc.io import load_pipeline_config, read_project_tables
from pimqc.pipeline import run_pipeline


def parse_arguments(argv=None) -> argparse.Namespace:
    """
    Constructs and parses the command-line arguments for the CLI.

    Returns:
        argparse.Namespace: An object containing parsed arguments.
    """
    # Resolve package data directory and default output directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = str(files("pimqc") / "resources" / "demo")
    default_out = os.path.join(script_dir, "tutorial_output")

    parser = argparse.ArgumentParser(
        description=(
            "pi-metaboqc CLI: Automated Metabolomics QC Pipeline. "
            "Optimized for headless deployment and batch processing."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "-m",
        "--meta",
        type=str,
        default=os.path.join(data_dir, "project_meta.csv"),
        help="Path to the metadata CSV file.",
    )
    parser.add_argument(
        "-i",
        "--intensity",
        type=str,
        default=os.path.join(data_dir, "project_intensity.csv"),
        help="Path to the intensity matrix CSV file.",
    )
    parser.add_argument(
        "--base-config",
        "--config",
        "-c",
        dest="config",
        type=str,
        required=True,
        help=(
            "Path to the study's base TOML or standalone JSON. A base TOML "
            "may name a relative advanced_config for method settings."
        ),
    )
    parser.add_argument(
        "--basic-only",
        action="store_true",
        help=(
            "Use primary settings and package defaults for omitted method "
            "parameters."
        ),
    )
    parser.add_argument(
        "-o",
        "--outdir",
        type=str,
        default=default_out,
        help="Directory for exporting analytical results and reports.",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress progress and non-error console logs.",
    )
    parser.add_argument(
        "--weight-sensitivity",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Override the configured weight analysis switch. Re-rank fitted "
            "AUTO scores for the configured stages and grid step."
        ),
    )

    parser.add_argument(
        "--mask-sensitivity",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Override the configured mask sweep switch. Refit candidates on "
            "the configured masks."
        ),
    )

    parser.add_argument(
        "--n-jobs",
        type=int,
        default=None,
        help="Override the correction and normalization CPU budgets.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="Trusted local directory for atomic stage checkpoints.",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse checkpoints with matching inputs, settings and code.",
    )
    return parser.parse_args(argv)


def main(argv=None, *, raise_errors=False):
    """
    Main execution function orchestrating data ingestion and pipeline flow.
    """
    # 1. Parse command-line inputs before initializing optional runtime
    # diagnostics. Argument defaults point to the packaged demonstration data.
    args = parse_arguments() if argv is None else parse_arguments(argv)

    # 2. Configure logging, progress reporting, and hardware checks. Report the
    # installed package version before loading data or running any stage.
    if args.quiet:
        pimqc.init(check_hardware=False, log_level="ERROR", show_progress=False)
    else:
        pimqc.init(check_hardware=True, log_level="INFO", show_progress=True)
    logger.info(f"pimqc.__version__: {pimqc.__version__}")

    # 3. Normalize user-supplied paths.
    # -------------------------------------------------------------------------
    # Absolute paths remove redundant '..' segments, make log messages
    # unambiguous, and keep report assets rooted in one output workspace.
    clean_meta = os.path.abspath(args.meta)
    clean_intensity = os.path.abspath(args.intensity)
    clean_config = os.path.abspath(args.config)
    clean_outdir = os.path.abspath(args.outdir)

    # 4. Log an execution header before any filesystem or data access.
    logger.info("=" * 79)
    logger.info("Starting pi-metaboqc Automated Quality Control Pipeline")
    logger.info("-" * 79)
    logger.info(f">>> Metadata   : {clean_meta}")
    logger.info(f">>> Intensity  : {clean_intensity}")
    logger.info(f">>> Config     : {clean_config}")
    logger.info(f">>> Output Dir : {clean_outdir}")
    logger.info("=" * 79)

    # 6. Load validated configuration and aligned input tables.
    try:
        logger.info("Ingesting configuration and raw data matrices...")

        params = load_pipeline_config(
            config_path=clean_config, use_advanced=not args.basic_only
        )
        if getattr(args, "n_jobs", None) is not None:
            for stage in ("SignalCorrector", "DataNormalizer"):
                params[stage]["n_jobs"] = args.n_jobs
        meta_df, int_df = read_project_tables(
            clean_meta,
            clean_intensity,
            sample_name=params.get("Dataset", {}).get(
                "sample_name", "Sample Name"
            ),
        )

    except FileNotFoundError as fnf_err:
        if raise_errors:
            raise
        logger.error(f"File not found: {fnf_err}")

        sys.exit(1)
    except Exception as e:
        if raise_errors:
            raise
        logger.error(f"Data ingestion failed: {e}")
        sys.exit(1)

    # 7. Execute the complete native orchestration path.
    try:
        logger.info("Triggering algorithmic core. Processing...")

        # MetaboDatasetBuilder constructs the raw dataset and typed Audit.
        # The runner then performs independent sample and
        # feature missingness filtering, signal correction, feature-quality
        # filtering, imputation, normalization, QA, and report generation.
        # Its PipelineResult retains the final MetaboDataset, every typed
        # StageResult/Audit, cross-stage QA metrics, and report metadata.

        checkpoint_options = {}
        if getattr(args, "checkpoint_dir", None) is not None:
            checkpoint_options.update(
                checkpoint_dir=args.checkpoint_dir, resume=args.resume
            )
        pipeline_result = run_pipeline(
            meta_df=meta_df,
            int_df=int_df,
            params=params,
            output_dir=clean_outdir,
            weight_sensitivity=getattr(args, "weight_sensitivity", None),
            mask_sensitivity=getattr(args, "mask_sensitivity", None),
            **checkpoint_options,
        )

        for stage, sensitivity in getattr(
            pipeline_result, "weight_sensitivity", {}
        ).items():
            logger.info(
                f"{stage.capitalize()} weight sensitivity: "
                f"{sensitivity.get('status', 'unknown')}"
            )
            artifacts = sensitivity.get("artifacts", {})
            for key in ("dashboard_svg", "dashboard_pdf", "result"):
                if artifacts.get(key):
                    logger.info(f"   {key}: {artifacts[key]}")

        mask_scan = getattr(pipeline_result, "mask_sensitivity", None)
        if mask_scan is not None:
            logger.info(
                "Imputation mask sensitivity: {} scenarios",
                len(mask_scan["scenarios"]),
            )
            for key, path in mask_scan["artifacts"].items():
                logger.info("   {}: {}", key, path)

        if not pipeline_result.report_generated:
            logger.error(
                "Scientific processing completed, but report export failed. "
                f"Stage outputs remain available at {clean_outdir}."
            )
            if raise_errors:
                raise RuntimeError(
                    "Scientific processing completed, but report export failed."
                )
            sys.exit(2)

        logger.success("=" * 79)
        logger.success(
            "Execution successful! Audit reports generated successfully."
        )
        logger.success(
            "Final output matrix: "
            f"{pipeline_result.data.intensity.shape[0]} features x "
            f"{pipeline_result.data.intensity.shape[1]} samples."
        )
        logger.success(f"   --> {clean_outdir}")
        logger.success("=" * 79)

    except Exception as e:
        if raise_errors:
            raise
        logger.error(f"Pipeline runtime exception: {e}")
        sys.exit(1)

    return pipeline_result


if __name__ == "__main__":
    # Entry point for CLI execution
    main()
