"""Reports describe actually executed R providers and reference R assets."""

import pytest

from pimqc.reporting import NarrativeStatsReporter
from tests.report_fixtures import _report_input
from tests.runtime_fixtures import check_backend_label as _check_backend_label


def _provenance(method, package, function):
    """Create representative JSON-native provenance returned by the bridge."""
    return {
        "implementation": "r",
        "method": method,
        "package": package,
        "package_version": "2.1-test",
        "function": function,
        "r_version": "R version 4.5.2 (test)",
        "rpy2_version": "3.6.7-test",
        "seed": 37,
        "parameters": {"test_param": 0.125, "sample_vector": [1, 2, 3]},
        "warnings": ["Example upstream warning"],
    }


def _r_report_input():
    """Populate all three R-capable stages using their real report nesting."""
    report = _report_input()
    metrics = report.pipeline_metrics
    correction = metrics["signal_correction"]
    correction["stages_executed"][0]["algorithm"] = "MetaNorm-rLOESS"
    correction["selection"] = {
        "requested_method": "MetaNorm-rLOESS",
        "selected_method": "MetaNorm-rLOESS",
        "is_auto": False,
        "implementation": "r",
        "implementation_provenance": [
            _provenance(
                "MetaNorm-rLOESS", "metanorm", "metanorm::metanormWorker"
            )
        ],
    }
    imputation = metrics["missing_value_imputation"]
    bpca = _provenance(
        "BPCA", "pcaMethods", "pcaMethods::pca / pcaMethods::completeObs"
    )
    imputation["strategies"] = {"mnar_method": "QRILC", "mnar_fraction": None}
    imputation["selection"].update(
        {
            "requested_method": "BPCA",
            "selected_method": "BPCA",
            "selected_label": "BPCA",
            "implementation": "r",
            "implementation_provenance": [
                {**bpca, "phase": "evaluation_mar"},
                {**bpca, "phase": "final_mar"},
                _provenance("QRILC", "imputeLCMD", "imputeLCMD::impute.QRILC"),
            ],
        }
    )
    normalization = metrics["normalization"]
    normalization["strategies"]["normalization_method"] = "VSN"
    normalization["selection"].update(
        {
            "requested_method": "VSN",
            "selected_method": "VSN",
            "selected_label": "VSN",
            "implementation": "r",
            "implementation_provenance": [
                _provenance("VSN", "vsn", "vsn::vsn2 / vsn::predict")
            ],
        }
    )
    return report


@pytest.mark.parametrize("kind", ["Comprehensive", "Brief"])
def test_reports_include_actual_r_providers(kind, tmp_path):
    """Report functions, versions, seeds and warnings without duplicate fits."""
    reporter = NarrativeStatsReporter(base_dir=str(tmp_path))
    reporter.generate_markdown(_r_report_input(), report_folder="report")
    text = (tmp_path / "report" / f"Report_{kind}.md").read_text(
        encoding="utf-8"
    )
    if kind == "Brief":
        assert "Delivered stage methods" in text
        assert "MetaNorm-rLOESS" in text and "BPCA" in text and "VSN" in text
        assert "rpy2 3.6.7-test" not in text
        return
    for function in (
        "metanorm::metanormWorker",
        "pcaMethods::pca / pcaMethods::completeObs",
        "imputeLCMD::impute.QRILC",
        "vsn::vsn2 / vsn::predict",
    ):
        assert text.count(function) == 1
    assert "R version 4.5.2 (test)" in text
    assert "rpy2 3.6.7-test" in text
    assert "random seed: 37" in text
    assert "test_param=0.125" in text
    assert "sample_vector=" not in text
    assert "Example upstream warning" in text
    assert "structural scale factor" not in text
    assert "generalized baseline shift" not in text
    if kind == "Comprehensive":
        assert "Normalization_Dashboard_VSN_R.svg" in text
        assert "Normalization_Dashboard_VSN.svg" not in text


def test_skipped_r_request_does_not_claim_package_was_executed(tmp_path):
    """No-data skips may request R without initializing any original package."""
    report = _r_report_input()
    imputation = report.pipeline_metrics["missing_value_imputation"]
    imputation["imputation_status"] = "Skipped"
    imputation["selection"]["implementation_provenance"] = []
    reporter = NarrativeStatsReporter(base_dir=str(tmp_path))
    reporter.generate_markdown(report, report_folder="report")
    for kind in ("Comprehensive", "Brief"):
        text = (tmp_path / "report" / f"Report_{kind}.md").read_text(
            encoding="utf-8"
        )
        if kind == "Comprehensive":
            assert "no original-package call was recorded" in text
        assert "pcaMethods::pca" not in text


@pytest.mark.parametrize("kind", ["Comprehensive", "Brief"])
def test_r_auto_reports_evaluated_provider_when_python_wins(kind, tmp_path):
    """R evaluation provenance remains visible even for a native winner."""
    report = _report_input()
    selection = report.pipeline_metrics["normalization"]["selection"]
    selection.update(
        requested_method="Auto",
        is_auto=True,
        requested_implementation="r",
        implementation="python",
        selected_method="ROBUST_LOG_ONLY",
        selected_label="ROBUST_LOG_ONLY",
        implementation_provenance=[],
        candidate_results=[
            {
                "method": "VSN",
                "implementation": "r",
                "implementation_provenance": [
                    _provenance("VSN", "vsn", "vsn::vsn2 / vsn::predict")
                ],
            },
            {
                "method": "ROBUST_LOG_ONLY",
                "implementation": "python",
                "selected": True,
            },
        ],
    )
    NarrativeStatsReporter(base_dir=str(tmp_path)).generate_markdown(
        report, report_folder="report"
    )
    text = (tmp_path / "report" / f"Report_{kind}.md").read_text("utf-8")
    if kind == "Brief":
        assert "ROBUST_LOG_ONLY" in text
        assert "vsn::vsn2 / vsn::predict" not in text
        return
    assert text.count("vsn::vsn2 / vsn::predict") == 1
    assert "recorded implementation is **python**" in text
    assert "AUTO may also evaluate Python-only candidates" in text
    if kind == "Comprehensive":
        assert "Implementation" in text


def test_stage_logs_and_timing_share_backend():
    """Carry the R backend label through the inner and timing logs."""

    _check_backend_label("r", "[R ORIGINAL]")


def test_backend_context_is_restored_after_failure():
    """Stage errors preserve their exception and restore logging context."""
    from loguru import logger

    from pimqc.runtime.logging import _format_record
    from pimqc.runtime.timing import log_execution_time

    records = []
    sink = logger.add(lambda message: records.append(message.record))

    class Stage:
        config = {"implementation": "r"}

        @log_execution_time
        def run(self):
            logger.warning("stage failure")
            raise ValueError("original error")

    try:
        with pytest.raises(ValueError, match="original error"):
            Stage().run()
        logger.info("after failure")
    finally:
        logger.remove(sink)

    assert records[0]["extra"]["implementation"] == "r"
    assert "implementation" not in records[1]["extra"]
    assert "[R ORIGINAL]" not in _format_record(records[1])
    assert "[PYTHON]" not in _format_record(records[1])


def test_auto_candidate_table_preserves_production_ranks_and_exclusions():
    """Keep both provider labels and the recorded rank on mixed AUTO tables."""
    from types import SimpleNamespace

    from pimqc.reporting.tables import auto_candidate_table

    selection = {
        "candidate_results": [
            {
                "method": "QC-RUV",
                "implementation": "python",
                "rank": 2,
                "auto_score": 0.8,
                "selected": False,
                "status": "ok",
            },
            {
                "method": "MetaNorm-rGAM",
                "implementation": "r",
                "rank": 1,
                "auto_score": 0.8,
                "selected": True,
                "status": "ok",
            },
        ],
        "skipped_candidates": [
            {
                "method": "TIGER",
                "status": "skipped",
                "reason": "insufficient QC",
            }
        ],
    }
    result = SimpleNamespace(
        audit=SimpleNamespace(metrics={"selection": selection})
    )
    table = auto_candidate_table(result)
    assert list(table.index) == ["MetaNorm-rGAM", "QC-RUV", "TIGER"]
    assert list(table["rank"].dropna()) == [1, 2]
    assert list(table["implementation"].dropna()) == ["r", "python"]
    assert table.loc["TIGER", "reason"] == "insufficient QC"
    assert table.loc["MetaNorm-rGAM", "selected"]
