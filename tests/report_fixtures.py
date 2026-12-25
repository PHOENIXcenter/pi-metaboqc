"""Shared compact report payloads for Python and R report tests."""

from pimqc.reporting import ReportInput


def _report_input() -> ReportInput:
    """Return the smallest complete report input accepted by both templates."""
    return ReportInput(
        pipeline_metrics={
            "raw_dataset": {
                "mode": "POS",
                "pi-metaboqc_version": "test-version",
                "features": {"total": 2, "internal_standards": []},
                "samples": {"total": 3, "qc": 1, "blank": 1, "actual": 1},
                "batches": {"batch_count": 1, "batch_distribution": {}},
            },
            "high_mv_feature_filtering": {
                "sample_wise": {
                    "thresholds": {"sample_mv_tol": 0.42},
                    "feature_retention": {
                        "total_checked": 3,
                        "retained_count": 3,
                        "retention_rate_pct": 100.0,
                    },
                },
                "feature_wise": {
                    "filtering_level": "Group",
                    "thresholds": {
                        "mv_group_tol": 0.31,
                        "mv_qc_tol": 0.27,
                        "mnar_group_mv_tol": 0.73,
                        "mnar_qc_mv_tol": 0.19,
                    },
                    "missing_classification": {
                        "mar_count": 1,
                        "mnar_total": 1,
                    },
                    "feature_retention": {
                        "pre_mv_filter_count": 2,
                        "retention_rate_pct": 100.0,
                    },
                },
            },
            "signal_correction": {
                "correction_status": "Completed",
                "overall_performance": {},
                "stages_executed": [
                    {
                        "stage_name": "Global correction",
                        "algorithm": "LOESS",
                        "parameters": {"loess_span": 0.61},
                    }
                ],
            },
            "low_quality_feature_filtering": {
                "feature_retention": {
                    "pre_stage2": {"mar_count": 1, "mnar_count": 1},
                    "post_blank_check": {
                        "mar_count": 1,
                        "mnar_count": 1,
                    },
                    "post_rsd_check": {
                        "mar_count": 1,
                        "mnar_count": 1,
                    },
                },
                "thresholds": {
                    "blank_qc_ratio_tol": 0.17,
                    "qc_rsd_tol": 0.25,
                },
                "filtering_breakdown": {},
            },
            "missing_value_imputation": {
                "imputation_status": "Completed",
                "strategies": {
                    "mnar_method": "row-wise",
                    "mnar_fraction": 0.5,
                },
                "feature_distribution": {"mar_count": 1, "mnar_count": 1},
                "selection": {
                    "requested_method": "KNN",
                    "selected_method": "KNN",
                    "selected_label": "KNN",
                    "is_auto": False,
                    "candidate_results": [
                        {
                            "method": "KNN",
                            "selected": True,
                            "status": "ok",
                            "nrmse_low": 0.12,
                            "nrmse_total": 0.08,
                            "jsd_total": 0.125,
                            "wasserstein_normalized": 0.375,
                        }
                    ],
                },
            },
            "normalization": {
                "strategies": {
                    "normalization_method": "QUANTILE",
                    "log_transform_active": True,
                },
                "selection": {
                    "requested_method": "QUANTILE",
                    "selected_method": "QUANTILE",
                    "selected_label": "QUANTILE",
                    "is_auto": False,
                },
            },
        },
        qa_metrics={
            "raw_dataset": {
                "pca": {"scaling_method": "unit-test-scaling"},
                "correlation": {"method": "pearson"},
            }
        },
        metadata={"date": "2026-08-18 12:00", "mode": "POS"},
        resolved_config={"Dataset": {"mode": "POS"}},
        asset_manifest={"pca": "assets/02_PCA_Scatter_Dashboard.svg"},
    )
