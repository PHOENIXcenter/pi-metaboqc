"""Focused contracts for sensitivity report contracts."""

from types import SimpleNamespace

import pandas as pd

from pimqc.reporting.tables import workflow_summary_table


def test_sensitivity_report_uses_only_current_evaluated_stages(
    tmp_path, monkeypatch
):
    """Include only sensitivity figures produced by evaluated stages in the
    current run.
    """
    from types import SimpleNamespace
    from pimqc.reporting import VisualAssetReporter
    from pimqc.reporting import utils

    monkeypatch.setattr(
        utils, "render_assessment_comparison", lambda *a, **kw: {}
    )
    reporter = VisualAssetReporter(tmp_path)
    stale = tmp_path / "assets" / "imputation_Weight_Sensitivity.svg"
    stale.parent.mkdir()
    stale.write_text("<svg/>")
    source = tmp_path / "correction.svg"
    source.write_text("<svg/>")
    results = {
        "signal_correction": SimpleNamespace(
            weight_sensitivity={
                "status": "evaluated",
                "stage": "correction",
                "artifacts": {"dashboard_svg": str(source)},
                "analysis": {
                    "baseline": {"winner": "QC-SVR"},
                    "baseline_winner_fraction": 0.5,
                    "scored_point_count": 30,
                },
            }
        ),
        "normalization": SimpleNamespace(
            weight_sensitivity={"status": "not_evaluated"}
        ),
        "missing_value_imputation": SimpleNamespace(
            weight_sensitivity=None,
            mask_sensitivity={
                "scenarios": pd.DataFrame(
                    {
                        "status": ["scored", "no_holdout"],
                        "selected_method": ["KNN", None],
                    }
                ),
                "summary": pd.DataFrame(),
                "artifacts": {"dashboard_svg": str(source)},
            },
        ),
    }
    manifest = reporter.compile_assessor_report(
        {}, report_folder=".", stage_results=results
    )
    rows = manifest["weight_sensitivity"]
    assert manifest["mask_sensitivity"] == {
        "runs": 2,
        "scored": 1,
        "winners": "KNN (1)",
        "figure": "assets/Imputation_Mask_Sensitivity.svg",
    }
    assert (tmp_path / manifest["mask_sensitivity"]["figure"]).is_file()
    assert len(rows) == 1 and rows[0]["stage"] == "correction"
    assert (tmp_path / rows[0]["figure"]).read_bytes() == source.read_bytes()
    assert not stale.exists()
    custom_svg = tmp_path / "assets" / "User_Sensitivity.svg"
    custom_svg.touch()
    assert "weight_sensitivity" not in reporter.compile_assessor_report(
        {}, report_folder="."
    )
    assert set(path.name for path in stale.parent.iterdir()) == {
        custom_svg.name
    }


def test_mask_table_keeps_failed_and_single_candidate_seeds():
    """Retain failed and single-candidate seeds in the masking summary."""
    from pimqc.reporting import mask_sensitivity_tables

    summary = pd.DataFrame(
        [
            dict(
                scope="all_observed",
                strategy="random",
                requested_fraction=0.075,
                mask_seeds=5,
                scored_seeds=3,
                paired_seeds=1,
                competitive_modal_method="KNN",
                competitive_win_count=1,
                runner_up_counts="LLS 1",
                input_missing_fraction=0.12,
                mean_masked_input_missing_fraction=0.18,
                mean_margin=0.013,
                margin_ci_half_width=None,
                single_candidate_seeds=2,
            )
        ]
    )
    caption, table = mask_sensitivity_tables(summary)[0]
    assert "12.00% initially missing" in caption
    assert table.iloc[0].tolist() == [
        "7.5%",
        "18.0%",
        "KNN 1/1",
        "LLS 1",
        "0.0130",
        2,
        2,
    ]


def test_mask_report_replays_cached_partial_deliveries(tmp_path, monkeypatch):
    """Rebuild the report from cached partial imputation deliveries."""
    from types import SimpleNamespace
    from pimqc.reporting import VisualAssetReporter, utils

    monkeypatch.setattr(
        utils, "render_assessment_comparison", lambda *a, **kw: {}
    )
    base = dict(scope="all_observed", strategy="random", requested_fraction=0.7)
    recovery = pd.DataFrame(
        [
            dict(
                base,
                method="LLS",
                benchmark_role="production",
                delivered_coverage=0.1,
                delivered_log2p1_rmse=0.123,
                native_log2p1_rmse=0.123,
            ),
            dict(
                base,
                method="Median",
                benchmark_role="production",
                delivered_coverage=1.0,
                delivered_log2p1_rmse=1.173225,
                native_log2p1_rmse=1.173225,
            ),
        ]
    )
    stale = tmp_path / "legacy.svg"
    stale.write_text("outdated primary-only plot", encoding="utf-8")
    scan = dict(
        recovery=recovery,
        artifacts={"dashboard_svg": str(stale)},
        summary=pd.DataFrame(
            [dict(base, input_missing_fraction=0.1, mask_seeds=1)]
        ),
        scenarios=pd.DataFrame(
            [dict(base, status="scored", selected_method="Median")]
        ),
    )
    result = SimpleNamespace(weight_sensitivity=None, mask_sensitivity=scan)
    manifest = VisualAssetReporter(tmp_path).compile_assessor_report(
        {},
        report_folder=".",
        stage_results={"missing_value_imputation": result},
    )
    report = manifest["mask_sensitivity"]
    table = report["tables"][0]["markdown"]
    assert "1.173" in table and "10.0%" in table and "—" in table
    assert "Native" not in table and "0.123" not in table
    assert "Mean final NRMSE" in (tmp_path / report["figure"]).read_text(
        encoding="utf-8"
    )


def test_workflow_summary_uses_delivered_cells_and_role_denominators():
    """Use delivered cells and role-specific denominators in the summary."""
    matrix = pd.DataFrame({"sample": [1.0, None], "blank": [None, None]})
    roles = {"actual": ["sample"], "qc": [], "blank": ["blank"]}
    data = SimpleNamespace(intensity=matrix, role_sample_ids=roles.__getitem__)
    delivered = SimpleNamespace(
        intensity=matrix.fillna({"sample": 2.0}),
        role_sample_ids=roles.__getitem__,
    )
    result = SimpleNamespace(data=data, audit=SimpleNamespace(metrics={}))
    imputed = SimpleNamespace(
        data=delivered,
        audit=SimpleNamespace(
            metrics={
                "selection": {"selected_method": "Median"},
                "missingness_routing": {
                    "completion": {
                        "delivery_counts": {"primary": 1, "fallback": 0}
                    }
                },
            }
        ),
    )
    summary = workflow_summary_table(
        {"raw_dataset": result, "missing_value_imputation": imputed}
    )
    assert summary.loc["01 Input", "Study missing"] == "1 / 2 (50.00%)"
    assert summary.loc["01 Input", "QC missing"] == "N/A"
    assert summary.loc["05 Imputation", "Study missing"] == "0 / 2 (0.00%)"
    assert summary.loc["05 Imputation", "Method"] == "Median"
    assert "Primary fills: 1" in summary.loc["05 Imputation", "Outcome"]
