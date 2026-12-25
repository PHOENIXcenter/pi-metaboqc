"""Focused contracts for report metric contracts."""

import copy
from pathlib import Path

import pytest

from pimqc.reporting import NarrativeStatsReporter
from tests.report_fixtures import _report_input


def test_reporter_does_not_render_missing_metrics_as_zero(
    tmp_path: Path,
) -> None:
    """Show unavailable correction and VSN metrics without numeric fallbacks."""
    report_input = _report_input()
    report_input.pipeline_metrics["signal_correction"][
        "stages_executed"
    ].append(
        {
            "stage_name": "Final correction",
            "algorithm": "LOESS",
            "parameters": {},
        }
    )
    report_input.pipeline_metrics["normalization"]["strategies"][
        "normalization_method"
    ] = "VSN"

    reporter = NarrativeStatsReporter(base_dir=str(tmp_path))
    reporter.generate_markdown(report_input, report_folder="report")

    report_dir = tmp_path / "report"
    brief = (report_dir / "Report_Brief.md").read_text(encoding="utf-8")
    comprehensive = (report_dir / "Report_Comprehensive.md").read_text(
        encoding="utf-8"
    )

    assert "QC RSD metrics are unavailable" in brief
    assert "without a reportable QC RSD summary" in comprehensive
    assert "0.000e+00" not in comprehensive
    assert "geometric mean of sample slopes" in comprehensive
    assert "Optimization convergence was not recorded" in comprehensive
    assert "structural scale factor" not in comprehensive


@pytest.mark.parametrize("kind", ["Brief", "Comprehensive"])
def test_report_names_vsn_rsd_view_without_claiming_raw_inverse(tmp_path, kind):
    """Label the positive VSN RSD view without calling it a raw-intensity
    inverse.
    """
    report = _report_input()
    distribution = {
        "qc": {"0-10%": 2, ">30%": 1},
        "actual": {"0-10%": 1, ">30%": 2},
    }
    report.qa_metrics["raw_dataset"].update(
        rsd_distribution=distribution,
        rsd_evaluation={
            "qc": {
                "input_scale": "raw_positive",
                "evaluation_scale": "raw intensity",
            }
        },
    )
    report.qa_metrics["normalization"] = {
        "rsd_distribution": distribution,
        "rsd_evaluation": {
            "qc": {
                "input_scale": "vsn_glog",
                "evaluation_scale": (
                    "exponentiated VSN diagnostic (not raw inverse)"
                ),
            }
        },
    }
    NarrativeStatsReporter(base_dir=str(tmp_path)).generate_markdown(
        report, report_folder="report"
    )
    text = (tmp_path / "report" / f"Report_{kind}.md").read_text("utf-8")
    assert "exponentiated VSN diagnostic (not raw inverse)" in text
    assert "direct precision" in text
    assert "consistent with preservation" not in text


def test_report_handles_correction_gaps_on_mnar_only_features(tmp_path):
    """Report correction-created gaps when only the low-detection route
    remains.
    """
    report = _report_input()
    imputation = report.pipeline_metrics["missing_value_imputation"]
    imputation["feature_distribution"] = {"mar_count": 0, "mnar_count": 2}
    imputation["missingness_routing"] = {"correction_reconstruction_count": 3}
    imputation["selection"]["benchmark_available"] = False
    NarrativeStatsReporter(base_dir=str(tmp_path)).generate_markdown(
        report, report_folder="report"
    )
    text = (tmp_path / "report" / "Report_Comprehensive.md").read_text("utf-8")
    assert "introduced **3** missing intensity cells" in text
    assert "not automatically assigned a lower-tail imputation strategy" in text
    assert "Imputation_Dashboard_" not in text
    assert "Imputation_Candidate_Dashboard_" not in text


@pytest.mark.parametrize("kind", ["Comprehensive", "Brief"])
def test_native_report_retains_existing_behavior(kind, tmp_path):
    """No R provider or R suffix is fabricated for a native execution."""
    report = _report_input()
    original = copy.deepcopy(report.to_dict())
    reporter = NarrativeStatsReporter(base_dir=str(tmp_path))
    reporter.generate_markdown(report, report_folder="report")
    text = (tmp_path / "report" / f"Report_{kind}.md").read_text(
        encoding="utf-8"
    )
    assert "Original R implementation" not in text
    assert "no original-package call" not in text
    if kind == "Comprehensive":
        assert "Normalization_Dashboard_QUANTILE_Log2.svg" in text
    for stage, values in original["pipeline_metrics"].items():
        assert report.pipeline_metrics[stage] == values


@pytest.mark.parametrize("converged", [True, False, None])
def test_native_vsn_reports_real_model_and_convergence(tmp_path, converged):
    """No shared-scale description or fabricated convergence for affine VSN."""
    report = _report_input()
    normalization = report.pipeline_metrics["normalization"]
    normalization["strategies"]["normalization_method"] = "VSN"
    normalization["selection"].update(
        implementation="python", selected_method="VSN", selected_label="VSN"
    )
    normalization["vsn_parameters"] = {
        "vsn_scale": 0.01,
        "vsn_shift": 3.0,
        "vsn_converged": converged,
    }
    NarrativeStatsReporter(base_dir=str(tmp_path)).generate_markdown(
        report, report_folder="report"
    )
    text = (tmp_path / "report" / "Report_Comprehensive.md").read_text("utf-8")
    assert "sample-specific affine calibrations" in text
    assert "geometric mean of sample slopes" in text
    assert "structural scale factor" not in text
    if converged is True:
        assert "All recorded optimization rounds converged" in text
    elif converged is False:
        assert "At least one optimization round did not converge" in text
    else:
        assert "Optimization convergence was not recorded" in text
