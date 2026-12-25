"""Focused contracts for report export contracts."""

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from pimqc.reporting import NarrativeStatsReporter
from pimqc.reporting.tables import (
    imputation_delivery_table,
    normalization_diagnostics_table,
    show_tables,
)
from tests.report_fixtures import _report_input


def test_tutorial_tables_preserve_gap_counts_and_qc_measurements():
    """Retain original gap counts and measured QC values in tutorial tables."""
    completion = {
        "delivery_by_role": {
            "Subject": {"primary": 3, "fallback": 1},
            "QC": {"excluded_feature": 2},
        }
    }
    imputed = SimpleNamespace(
        audit=SimpleNamespace(
            metrics={"missingness_routing": {"completion": completion}}
        )
    )
    delivery = imputation_delivery_table(imputed)
    assert list(delivery["original_gaps"]) == [2, 4]
    assert delivery.loc["Study sample", "fallback"] == 1
    rows = [
        {
            "method": "PQN",
            "rank": 2,
            "heldout_qc_rle_center_offset_before": 0.25,
        },
        {"method": "TIC", "rank": 1, "qc_dispersion_median_after": 0.02},
    ]
    normalized = SimpleNamespace(
        audit=SimpleNamespace(
            metrics={"selection": {"candidate_results": rows}}
        )
    )
    measures = normalization_diagnostics_table(normalized)
    assert list(measures.index) == ["TIC", "PQN"]
    assert measures.loc["PQN", ("QC RLE center offset", "before")] == 0.25
    assert measures.loc["TIC", ("Median QC dispersion", "after")] == 0.02
    assert pd.isna(measures.loc["PQN", ("QC RLE center offset", "after")])


def test_show_tables_escapes_data_and_captions_and_skips_missing_tables(
    monkeypatch,
):
    """Escape table content and omit absent tables from notebook display."""
    import IPython.display
    import pimqc.reporting.tables as tables

    shown = []
    monkeypatch.setattr(tables, "is_jupyter", lambda: True)
    monkeypatch.setattr(IPython.display, "display", shown.append)
    show_tables(
        ("QC & study", pd.DataFrame({"method": ["<sample>"]})),
        ("Skipped", None),
    )
    assert len(shown) == 1
    assert (
        "QC &amp; study" in shown[0].data and "&lt;sample&gt;" in shown[0].data
    )
    assert "overflow-x:auto" in shown[0].data and "Skipped" not in shown[0].data


def test_report_input_writes_a_portable_json_snapshot(tmp_path: Path) -> None:
    """Persist report state without retaining DataFrame or processor objects."""
    output_path = _report_input().write_json(tmp_path / "Report_Input.json")

    payload = json.loads(output_path.read_text(encoding="utf-8"))

    assert payload["metadata"]["mode"] == "POS"
    assert payload["resolved_config"]["Dataset"]["mode"] == "POS"
    assert payload["asset_manifest"]["pca"].endswith(".svg")


def test_reporter_renders_markdown_from_report_input(tmp_path: Path) -> None:
    """Use the structured report contract as the only narrative input."""
    reporter = NarrativeStatsReporter(base_dir=str(tmp_path))

    reporter.generate_markdown(_report_input(), report_folder="report")

    report_dir = tmp_path / "report"
    comprehensive = (report_dir / "Report_Comprehensive.md").read_text(
        encoding="utf-8"
    )
    assert (report_dir / "Report_Input.json").is_file()
    assert "Ionization Mode:** POS" in comprehensive
    assert "test-version" in comprehensive
    assert "0.42" in comprehensive
    assert "0.31" in comprehensive
    assert "0.27" in comprehensive
    assert "0.73" in comprehensive
    assert "0.19" in comprehensive
    assert "0.17" in comprehensive
    assert "0.25" in comprehensive
    assert "LOESS" in comprehensive
    assert "KNN" in comprehensive
    assert "QUANTILE" in comprehensive
    assert "unit-test-scaling" in comprehensive
    assert "Pearson" in comprehensive
    assert "MV_Classification_Dashboard.svg" in comprehensive
    assert "Missing-Value Classification Dashboard" in comprehensive
    assert "MV_Feature_Classification_Dashboard.svg" not in comprehensive
    assert "**Imputation of S-route Features**\n\nFor" in comprehensive
    assert "**Configured R-route Imputation Method**\n\nFor" in comprehensive
    assert "Jensen-Shannon distance of **0.125**" in comprehensive
    assert "normalized Wasserstein distance of **0.375**" in comprehensive


def test_missing_pandoc_never_downloads_or_installs(tmp_path, monkeypatch):
    """Report export is a conversion operation, not environment provisioning."""
    import pypandoc

    source = tmp_path / "Report_Comprehensive.md"
    source.write_text("# Report\n", encoding="utf-8")
    reporter = NarrativeStatsReporter(base_dir=str(tmp_path))
    reporter._generated_md_paths = [str(source)]

    def missing():
        raise OSError("Pandoc unavailable")

    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected download")

    monkeypatch.setattr(pypandoc, "get_pandoc_version", missing)
    monkeypatch.setattr(pypandoc, "download_pandoc", forbidden)
    assert not reporter.export_report()


def test_conda_library_bin_is_added_before_report_tool_probe(
    tmp_path, monkeypatch
):
    """Repair the kernel PATH before Pandoc lookup and HTML conversion."""
    import pimqc.reporting.utils as reporting_utils
    import pypandoc

    library_bin = tmp_path / "Library" / "bin"
    library_bin.mkdir(parents=True)
    source = tmp_path / "report.md"
    source.write_text("# Report\n", encoding="utf-8")
    reporter = NarrativeStatsReporter(tmp_path)
    reporter._generated_md_paths = [source]
    monkeypatch.setattr(reporting_utils.sys, "platform", "win32")
    monkeypatch.setattr(reporting_utils.sys, "prefix", str(tmp_path))
    monkeypatch.setenv("PATH", "existing-entry")
    monkeypatch.setenv("PYPANDOC_PANDOC", "user-selected-pandoc.exe")

    def version():
        entries = reporting_utils.os.environ["PATH"].split(
            reporting_utils.os.pathsep
        )
        assert entries == [str(library_bin), "existing-entry"]
        assert (
            reporting_utils.os.environ["PYPANDOC_PANDOC"]
            == "user-selected-pandoc.exe"
        )
        return "3.13"

    def convert_file(*, outputfile, **kwargs):
        Path(outputfile).write_text("<h1>Report</h1>", encoding="utf-8")

    monkeypatch.setattr(pypandoc, "get_pandoc_version", version)
    monkeypatch.setattr(pypandoc, "convert_file", convert_file)
    assert reporter.export_report(pdf_engine="html")
    assert source.with_suffix(".html").is_file()
    # Repeated exports must not accumulate duplicate PATH entries.
    assert reporter.export_report(pdf_engine="html")


def test_partial_markdown_generation_cannot_claim_export_success(
    tmp_path, monkeypatch
):
    """An earlier successful report cannot mask a failed current template."""
    reporter = NarrativeStatsReporter(base_dir=str(tmp_path))
    reporter.generate_markdown(_report_input(), report_folder="report")
    original = reporter.env.get_template

    def template(name, *args, **kwargs):
        if "brief" in name:
            raise ValueError("Broken template")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(reporter.env, "get_template", template)
    monkeypatch.setattr(reporter, "_debug_template_errors", lambda *args: None)
    reporter.generate_markdown(_report_input(), report_folder="report")
    assert len(reporter._generated_md_paths) == 1
    assert not reporter.export_report()


def test_all_comprehensive_tables_have_pandoc_captions(
    tmp_path: Path,
) -> None:
    """Keep generated tables in the numbered PDF caption system."""
    report_input = _report_input()
    report_input.pipeline_metrics["signal_correction"]["selection"] = {
        "requested_method": "AUTO",
        "selected_method": "LOESS",
        "selected_label": "LOESS",
        "is_auto": True,
        "candidate_results": [
            {
                "method": "LOESS",
                "selected": True,
                "status": "ok",
                "auto_score": 0.8,
            }
        ],
    }
    report_input.pipeline_metrics["missing_value_imputation"]["selection"][
        "requested_method"
    ] = "AUTO"
    report_input.pipeline_metrics["missing_value_imputation"]["selection"][
        "is_auto"
    ] = True
    report_input.pipeline_metrics["normalization"]["selection"].update(
        {
            "requested_method": "AUTO",
            "is_auto": True,
            "candidate_results": [
                {
                    "method": "QUANTILE",
                    "selected": True,
                    "status": "ok",
                    "overall_score": 0.7,
                }
            ],
        }
    )

    reporter = NarrativeStatsReporter(base_dir=str(tmp_path))
    reporter.generate_markdown(report_input, report_folder="report")
    comprehensive = (tmp_path / "report" / "Report_Comprehensive.md").read_text(
        encoding="utf-8"
    )

    assert "Table: Correction Candidate Comparison" in comprehensive
    assert "Table: R-route Imputation Candidate Comparison" in comprehensive
    assert "Table: Normalization Candidate Comparison" in comprehensive
    lines = comprehensive.splitlines()
    table_count = sum(
        bool(NarrativeStatsReporter._TABLE_SEPARATOR.fullmatch(line))
        for line in lines
    )
    caption_count = sum(line.startswith("Table: ") for line in lines)
    assert table_count == caption_count


def test_final_gap_outcome_table_passes_export_preflight(tmp_path):
    """Check that the gap outcome table can be exported."""
    reporter = NarrativeStatsReporter(base_dir=str(tmp_path))
    content = reporter.env.get_template("imputation_routing.md.j2").render(
        routing={
            "policy": "joint_tests",
            "completion": {
                "original_gap_count": 7,
                "delivery_counts": {"primary": 4, "fallback": 3},
                "delivery_by_role": {"Subject": {"primary": 4, "fallback": 3}},
            },
        }
    )
    assert "| Actual sample | 4 | 3 | 0 | 0 |" in content
    assert "Planned gap" not in content
    report = tmp_path / "joint-routing.md"
    report.write_text(content, encoding="utf-8")
    reporter._validate_markdown_source(report)


def test_export_preflight_rejects_unresolved_assets_and_table_titles(
    tmp_path: Path,
) -> None:
    """Reject blank figures and unnumbered tables before PDF conversion."""
    asset = tmp_path / "figure.svg"
    asset.write_text(
        "<svg xmlns='http://www.w3.org/2000/svg'/>", encoding="utf-8"
    )
    markdown = tmp_path / "report.md"
    markdown.write_text(
        "Table: Parsed values\n\n"
        "| Parameter | Value |\n"
        "| --- | --- |\n"
        "| method | AUTO |\n\n"
        "![Dashboard](figure.svg)\n",
        encoding="utf-8",
    )

    NarrativeStatsReporter._validate_markdown_source(markdown)

    asset.unlink()
    with pytest.raises(FileNotFoundError, match="figure.svg"):
        NarrativeStatsReporter._validate_markdown_source(markdown)

    asset.write_text(
        "<svg xmlns='http://www.w3.org/2000/svg'/>", encoding="utf-8"
    )
    markdown.write_text(
        "| Parameter | Value |\n"
        "| --- | --- |\n"
        "| method | AUTO |\n\n"
        "![Dashboard](figure.svg)\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="lack a caption"):
        NarrativeStatsReporter._validate_markdown_source(markdown)
