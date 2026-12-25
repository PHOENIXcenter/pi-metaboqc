"""Focused contracts for stage report contracts."""

from pathlib import Path

import pandas as pd
import pytest

from pimqc.reporting import NarrativeStatsReporter
from tests.report_fixtures import _report_input


@pytest.mark.parametrize("imputation_status", ["Skipped", "Completed"])
def test_skipped_mv_and_mnar_only_reports_omit_unproduced_figures(
    tmp_path, imputation_status
):
    """Render current audit states even if an older dashboard file exists."""
    report = _report_input()
    metrics = report.pipeline_metrics
    metrics["high_mv_feature_filtering"]["feature_wise"].update(
        {"execution_status": "skipped", "skip_reason": "No missing values."}
    )
    imputation = metrics["missing_value_imputation"]
    imputation["imputation_status"] = imputation_status
    imputation["feature_distribution"] = {"mar_count": 0, "mnar_count": 2}
    reporter = NarrativeStatsReporter(base_dir=str(tmp_path))
    reporter.generate_markdown(report, report_folder="report")
    text = (tmp_path / "report" / "Report_Comprehensive.md").read_text(
        encoding="utf-8"
    )
    assert "MV_Classification_Dashboard.svg" not in text
    assert "Imputation_Dashboard_" not in text
    assert "Imputation_Candidate_Dashboard_" not in text
    assert "Automatic R-route Imputation Selection" not in text


def test_imputation_dashboards_follow_selection_evidence(
    tmp_path: Path,
) -> None:
    """Place candidate dashboard before the selected-method dashboard."""
    report_input = _report_input()
    selection = report_input.pipeline_metrics["missing_value_imputation"][
        "selection"
    ]
    selection["requested_method"] = "AUTO"
    selection["is_auto"] = True

    reporter = NarrativeStatsReporter(base_dir=str(tmp_path))
    reporter.generate_markdown(report_input, report_folder="report")

    comprehensive = (tmp_path / "report" / "Report_Comprehensive.md").read_text(
        encoding="utf-8"
    )
    assert comprehensive.index("Masked-Value Distribution Fidelity") < (
        comprehensive.index("R-route Imputation Candidate Comparison")
    )
    assert comprehensive.index("R-route Imputation Candidate Comparison") < (
        comprehensive.index("AUTO selection for imputation (KNN)")
    )
    assert comprehensive.index("R-route Imputation Candidate Dashboard") < (
        comprehensive.index("AUTO selection for imputation (KNN)")
    )
    assert "Imputation_Candidate_Dashboard_KNN.svg" in comprehensive
    assert "KNN (selected)" in comprehensive


@pytest.mark.parametrize("benchmark_available", [True, False])
def test_imputation_dashboard_paths_preserve_spaces(
    tmp_path, benchmark_available
):
    """Preserve spaces in report paths to imputation dashboards."""
    report_input = _report_input()
    label = "No eligible primary method"
    report_input.pipeline_metrics["missing_value_imputation"][
        "selection"
    ].update(
        requested_method="AUTO",
        is_auto=True,
        selected_label=label,
        benchmark_available=benchmark_available,
    )
    reporter = NarrativeStatsReporter(base_dir=str(tmp_path))
    reporter.generate_markdown(report_input, report_folder="report")
    markdown = tmp_path / "report" / "Report_Comprehensive.md"
    image_lines = [
        line
        for line in markdown.read_text(encoding="utf-8").splitlines()
        if line.startswith("![")
        and "05_Imputation/Imputation_" in line
        and label in line
    ]
    prefixes = ["Imputation_Candidate_Dashboard"]
    if benchmark_available:
        prefixes.append("Imputation_Dashboard")
    assert len(image_lines) == len(prefixes)
    assets = tmp_path / "05_Imputation"
    assets.mkdir()
    for prefix in prefixes:
        (assets / f"{prefix}_{label}.svg").write_text(
            "<svg/>", encoding="utf-8"
        )
    excerpt = markdown.with_name("imputation-images.md")
    excerpt.write_text("\n".join(image_lines), encoding="utf-8")
    reporter._validate_markdown_source(excerpt)


def test_auto_normalization_renders_candidate_comparison(
    tmp_path: Path,
) -> None:
    """Render a compact AUTO comparison from the unified candidate contract."""
    report_input = _report_input()
    selection = report_input.pipeline_metrics["normalization"]["selection"]
    selection.update(
        {
            "requested_method": "AUTO",
            "is_auto": True,
            "selected_score": 0.71,
            "selection_margin": 0.05,
            "candidate_results": [
                {
                    "method": "ROBUST_LOG_ONLY",
                    "selected": False,
                    "status": "ok",
                    "overall_score": 0.5,
                    "rle_alignment_change_score": 0.5,
                    "variance_stabilization_score": 0.5,
                    "qc_structure_change_score": 0.5,
                    "sample_structure_score": 0.5,
                },
                {
                    "method": "PQN",
                    "selected": True,
                    "status": "ok",
                    "overall_score": 0.71,
                    "rle_alignment_change_score": 1.0,
                    "variance_stabilization_score": 0.5,
                    "qc_structure_change_score": 0.86,
                    "sample_structure_score": 0.46,
                },
            ],
        }
    )

    reporter = NarrativeStatsReporter(base_dir=str(tmp_path))
    reporter.generate_markdown(report_input, report_folder="report")

    comprehensive = (tmp_path / "report" / "Report_Comprehensive.md").read_text(
        encoding="utf-8"
    )
    assert "Normalization Candidate Comparison" in comprehensive
    assert "PQN (selected)" in comprehensive
    assert comprehensive.index("PQN (selected)") < comprehensive.index(
        "| Robust Log2"
    )
    assert "QC RLE alignment change" in comprehensive


def test_fixed_imputation_reports_heldout_metrics_without_auto_language(
    tmp_path,
):
    """Report held-out metrics for fixed methods without implying selection."""
    report_input = _report_input()
    report_input.pipeline_metrics["missing_value_imputation"]["selection"][
        "candidate_results"
    ][0]["auto_score"] = 0.8
    reporter = NarrativeStatsReporter(base_dir=str(tmp_path))
    reporter.generate_markdown(report_input, report_folder="report")
    report = (tmp_path / "report" / "Report_Comprehensive.md").read_text(
        encoding="utf-8"
    )
    imputation = report.split("### 1.5 Missing Value Imputation", 1)[1].split(
        "### 1.6 Normalization", 1
    )[0]
    assert (
        "total normalized root mean square error (NRMSE) of **0.08**"
        in imputation
    )
    assert "Imputation with KNN" in imputation
    assert "AUTO" not in imputation
    brief = (tmp_path / "report" / "Report_Brief.md").read_text(
        encoding="utf-8"
    )
    assert "R-route reconstruction used **KNN**" in brief
    assert "AUTO scoring used total NRMSE" not in brief


def test_candidate_skip_details_remain_in_comprehensive_report(tmp_path):
    """Keep reasons for skipped candidates in the comprehensive report."""
    report_input = _report_input()
    selection = report_input.pipeline_metrics["signal_correction"].setdefault(
        "selection", {}
    )
    selection.update(
        requested_method="AUTO",
        is_auto=True,
        skipped_candidates=[
            {
                "method": "QC-RLSC",
                "minimum_qc_required": 4,
                "minimum_batch_qc_count": 3,
                "reason": (
                    "requires at least 4 QC samples in every Batch, the "
                    "least-supported Batch has 3"
                ),
            }
        ],
    )
    reporter = NarrativeStatsReporter(base_dir=str(tmp_path))
    reporter.generate_markdown(report_input, report_folder="report")
    brief = (tmp_path / "report" / "Report_Brief.md").read_text(
        encoding="utf-8"
    )
    assert "Correction methods were skipped during AUTO evaluation" not in brief
    detailed = (tmp_path / "report" / "Report_Comprehensive.md").read_text(
        encoding="utf-8"
    )
    assert "QC-RLSC" in detailed
    assert "minimum observed 3" in detailed


@pytest.mark.parametrize(
    ("stage", "table", "score_key"),
    [
        ("signal_correction", "correction", "auto_score"),
        ("missing_value_imputation", "imputation", "auto_score"),
        ("normalization", "normalization", "overall_score"),
    ],
)
def test_auto_candidate_tables_sort_scores_before_formatting(
    tmp_path, stage, table, score_key
):
    """Rank numeric scores before formatting the displayed values."""
    selection = {
        "requested_method": "AUTO",
        "selected_method": "Winner",
        "candidate_results": [
            {"method": "Failed", "status": "failed", score_key: 0.99},
            {"method": "Missing", score_key: float("nan")},
            {"method": "Zero", score_key: 0},
            {"method": "Tie B", score_key: 0.80001},
            {"method": "Tie A", score_key: "0.80001"},
            {"method": "Winner", score_key: 0.80002},
            {
                "method": "Comparator",
                "benchmark_role": "control",
                score_key: 0.9,
            },
        ],
    }
    reporter = NarrativeStatsReporter(base_dir=str(tmp_path))
    build_table = getattr(reporter, f"_create_{table}_candidate_table")
    rendered = build_table({stage: {"selection": selection}})
    lines = [
        line.split("|")[1].strip()
        for line in rendered.splitlines()
        if line.startswith("|")
    ]
    assert lines[2:] == [
        "Comparator (control)",
        "Winner (selected)",
        "Tie B",
        "Tie A",
        "Zero",
        "Failed (failed)",
        "Missing",
    ]
    assert [
        cell.strip()
        for cell in rendered.strip().splitlines()[0].split("|")[1:3]
    ] == [
        "Candidate",
        "AUTO score",
    ]
    assert "0.0000" in rendered
    assert "0.9900" not in rendered
    assert selection["candidate_results"][0]["method"] == "Failed"


def test_correction_report_uses_saved_components_and_effective_weights(
    tmp_path,
):
    """New AUTO reports must use recorded scores even when old diagnostics
    coexist.
    """
    report = _report_input()
    correction = report.pipeline_metrics["signal_correction"]
    keys = [
        "qc_performance",
        "heldout_qc_gain",
        "oof_consistency",
        "sample_structure",
    ]
    correction["selection"] = {
        "requested_method": "AUTO",
        "selected_method": "TIGER",
        "selection_mode": "oof_scored",
        "scorecard": {
            "components": keys,
            "default_weights": dict(zip(keys, (2, 1, 3, 4))),
        },
        "candidate_results": [
            {
                "method": "QC-RSC",
                "auto_score": 0.54,
                "technical_precision_score": 0.97,
                "d_ratio_preservation_score": 0.96,
                "qc_performance_score": 0.95,
                "heldout_qc_gain_score": 0,
                "oof_consistency_score": 0.1,
                "sample_structure_score": 0.8,
            },
            {
                "method": "TIGER",
                "auto_score": 0.73,
                "selected": True,
                "heldout_qc_gain": {"score": 0.2, "ci95": [0.14823, 0.2617]},
                "score_components": {
                    key: {"score": value, "contribution": 0.0123}
                    for key, value in zip(keys, (0.7, 0.2, 0.7, 0.9))
                },
            },
            {
                "method": "SERRF",
                "status": "ineligible",
                "reason": "No held-out estimate",
                "qc_performance_score": 0.8,
                "heldout_qc_gain_score": None,
            },
        ],
    }
    correction["overall_performance"] = {
        "median_qc_rsd_baseline": 0.24,
        "median_qc_rsd_current_full": 0.05,
        "median_qc_rsd_current_oof": 0.11,
    }
    reporter = NarrativeStatsReporter(base_dir=tmp_path)
    reporter.generate_markdown(report, report_folder="report")
    text = (tmp_path / "report" / "Report_Comprehensive.md").read_text(
        encoding="utf-8"
    )
    before, table = text.split("Table: Correction Candidate Comparison")
    assert "**Held-out QC gain**" in before and "20%, 10%, 30%, 40%" in before
    assert (
        "For TIGER, the gain was **0.2000** (95% CI from feature resampling, "
        "0.1482 to 0.2617)" in before
    )
    assert "OOF predictions was **11.0%**" in before
    assert "primary AUTO performance terms" not in before
    lines = [
        [v.strip() for v in line.split("|")[1:-1]]
        for line in table.strip().split("\n\n")[0].splitlines()
    ]
    assert lines[0] == [
        "Candidate",
        "AUTO score",
        "QC performance",
        "Held-out QC gain",
        "Full/OOF agreement",
        "Study-sample structure",
        "Status / QC support",
    ]
    assert lines[2] == [
        "TIGER (selected)",
        "0.7300",
        "0.7000",
        "0.2000",
        "0.7000",
        "0.9000",
        "Evaluated",
    ]
    assert lines[3][1:6] == ["0.5400", "0.9500", "0.0000", "0.1000", "0.8000"]
    assert lines[4][1:4] == ["N/A", "0.8000", "N/A"]
    assert "No held-out estimate" in lines[4][-1]


def test_correction_report_full_fallback_omits_both_oof_terms(tmp_path):
    """Full-only audits retain both Full components and no OOF columns or
    weights.
    """
    report = _report_input()
    report.pipeline_metrics["signal_correction"]["selection"] = {
        "requested_method": "AUTO",
        "selected_method": "SERRF",
        "scorecard": {
            "profile": "full_fallback",
            "components": ["qc_performance", "sample_structure"],
            "default_weights": {"qc_performance": 3, "sample_structure": 1},
        },
        "candidate_results": [
            {
                "method": "SERRF",
                "auto_score": 0.8,
                "technical_precision_score": 0.7,
                "qc_performance_score": 0.8,
                "sample_structure_score": 0.8,
                "heldout_qc_gain_score": None,
                "oof_consistency_score": None,
            }
        ],
    }
    NarrativeStatsReporter(base_dir=tmp_path).generate_markdown(
        report, report_folder="report"
    )
    text = (tmp_path / "report" / "Report_Comprehensive.md").read_text(
        encoding="utf-8"
    )
    section = text.split("### 1.3 ")[1].split("### 1.4 ")[0]
    assert "Full fallback" in section and "75%, 25%" in section
    assert "QC performance" in section and "Study-sample structure" in section
    assert (
        "Held-out QC gain" not in section
        and "Full/OOF agreement" not in section
    )
    assert "0.7000" not in section


def test_correction_table_reads_a_frozen_scorecard_without_candidate_results(
    tmp_path,
):
    """Use a portable scorecard's recorded support and raw ratios when replaying
    it.
    """
    from pimqc.statistics.sensitivity import build_scorecard

    card = build_scorecard(
        pd.DataFrame(
            [
                {
                    "method": "SERRF",
                    "qc_performance": 0.5,
                    "heldout_qc_gain": 0.0,
                    "oof_consistency": 0.75,
                    "sample_structure": 1.0,
                }
            ]
        ),
        stage="correction",
        profile="oof_scored",
        weights={
            "qc_performance": 2,
            "heldout_qc_gain": 1,
            "oof_consistency": 1,
            "sample_structure": 1,
        },
        supported_components=[
            "qc_performance",
            "heldout_qc_gain",
            "oof_consistency",
        ],
    )
    selection = {"is_auto": True, "scorecard": card}
    reporter = NarrativeStatsReporter(base_dir=tmp_path)
    assert reporter._correction_profile(selection)["percentages"] == [
        "50%",
        "25%",
        "25%",
    ]
    rendered = reporter._create_correction_candidate_table(
        {"signal_correction": {"selection": selection}}
    )
    assert (
        "Held-out QC gain" in rendered
        and "Study-sample structure" not in rendered
    )
    assert (
        "SERRF (selected)" in rendered
        and "0.4375" in rendered
        and "0.0000" in rendered
    )
    assert "candidate_results" not in selection


def test_correction_profile_without_scorecard_keeps_combined_scores(tmp_path):
    """Preserve combined scores and the saved ratios for a compact audit."""
    selection = {
        "requested_method": "AUTO",
        "candidate_results": [
            {
                "method": "SERRF",
                "auto_score": 0.75,
                "selection_mode": "full_fallback",
                "technical_precision_score": 0.9,
                "d_ratio_preservation_score": 0.5,
                "score_weights": {"qc_performance": 3, "sample_structure": 1},
                "score_components": {
                    "qc_performance": {"score": 0.7},
                    "sample_structure": {"score": 0.9},
                },
            },
        ],
    }
    reporter = NarrativeStatsReporter(base_dir=tmp_path)
    profile = reporter._correction_profile(selection)
    assert profile["full_only"] and profile["percentages"] == ["75%", "25%"]
    table = reporter._create_correction_candidate_table(
        {"signal_correction": {"selection": selection}}
    )
    assert "QC performance" in table and "0.7000" in table
    assert "Held-out QC gain" not in table and "D-ratio" not in table


def test_correction_table_preserves_historical_separate_qc_scores(tmp_path):
    """A historical run cannot supply held-out gain from its two Full
    diagnostics.
    """
    selection = {
        "requested_method": "AUTO",
        "candidate_results": [
            {
                "method": "SERRF",
                "auto_score": 0.6,
                "technical_precision_score": 0.5,
                "d_ratio_preservation_score": 0.7,
                "oof_consistency_score": 0.8,
                "sample_structure_score": 0.4,
            },
        ],
    }
    reporter = NarrativeStatsReporter(base_dir=tmp_path)
    table = reporter._create_correction_candidate_table(
        {"signal_correction": {"selection": selection}}
    )
    assert "QC technical precision" in table and "D-ratio" in table
    assert "Held-out QC gain" not in table and "QC performance" not in table
    assert "0.5000" in table and "0.7000" in table


def test_correction_table_includes_candidates_that_failed_before_scoring(
    tmp_path,
):
    """Include correction failures that occurred before scores were
    available.
    """
    selection = {
        "requested_method": "AUTO",
        "selection_mode": "full_fallback",
        "candidate_results": [{"method": "SERRF", "auto_score": 0.8}],
        "failed_candidates": [
            {"method": "QC-RLSC", "status": "failed", "error": "fit failed"}
        ],
    }
    reporter = NarrativeStatsReporter(base_dir=str(tmp_path))
    rendered = reporter._create_correction_candidate_table(
        {"signal_correction": {"selection": selection}}
    )
    assert rendered.index("SERRF") < rendered.index("QC-RLSC (failed)")
    assert "Full/OOF agreement" not in rendered
    assert "Held-out QC gain" not in rendered


def test_correction_table_reports_skipped_methods_and_qc_requirements(tmp_path):
    """Show the required QC count for each skipped correction method."""
    selection = {
        "requested_method": "AUTO",
        "selection_mode": "full_fallback",
        "candidate_results": [{"method": "RUV-III", "auto_score": 0.8}],
        "skipped_candidates": [
            {
                "method": "QC-RLSC",
                "status": "skipped",
                "minimum_qc_required": 4,
                "minimum_batch_qc_count": 3,
                "reason": (
                    "requires at least 4 QC samples in every Batch, the "
                    "least-supported Batch has 3"
                ),
            }
        ],
    }
    reporter = NarrativeStatsReporter(base_dir=str(tmp_path))
    rendered = reporter._create_correction_candidate_table(
        {"signal_correction": {"selection": selection}}
    )
    assert "QC-RLSC (skipped)" in rendered
    assert "Requires 4 QC per Batch, minimum observed 3" in rendered
    assert "least-supported Batch has 3" in rendered
    assert "Full/OOF agreement" not in rendered
    assert "Held-out QC gain" not in rendered
