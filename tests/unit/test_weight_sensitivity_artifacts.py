"""User-facing frozen sensitivity artifacts preserve the production contract."""

import copy
import json
from types import SimpleNamespace

import matplotlib.pyplot as plt
import pandas as pd
import patchworklib as pw
import pytest

from pimqc.statistics.sensitivity import build_scorecard, reweight_scorecard
from pimqc.statistics.sensitivity_output import (
    export_weight_sensitivity,
    run_stage_weight_sensitivity,
)
from pimqc.plotting.sensitivity import plot_weight_sensitivity_dashboard


@pytest.fixture(autouse=True)
def _isolated_patchwork_canvas():
    """Patchwork has a shared canvas; keep figure-only tests independent."""
    pw.clear()
    yield
    pw.clear()
    plt.close("all")


def _card(four=False, supported=None, eligible=None):
    """Replay historical three-axis cards and current four-axis OOF cards."""
    weights = {"technical_precision": 4, "d_ratio": 4, "sample_structure": 3}
    if four:
        weights["oof_consistency"] = 3
    frame = pd.DataFrame(
        [
            {
                "method": "A",
                "technical_precision": 0.9,
                "d_ratio": 0.4,
                "sample_structure": 0.6,
                "oof_consistency": 0.3,
            },
            {
                "method": "B",
                "technical_precision": 0.5,
                "d_ratio": 0.8,
                "sample_structure": 0.5,
                "oof_consistency": 0.9,
            },
            {
                "method": "failed",
                "technical_precision": 1,
                "d_ratio": None,
                "sample_structure": 1,
                "oof_consistency": None,
            },
        ]
    )
    if four:
        names = {
            "technical_precision": "qc_performance",
            "d_ratio": "heldout_qc_gain",
        }
        frame = frame.rename(columns=names)
        weights = {names.get(k, k): v for k, v in weights.items()}
    return build_scorecard(
        frame,
        stage="correction",
        profile="oof_scored" if four else "full_fallback",
        weights=weights,
        supported_components=supported,
        eligible_mask=eligible or [True, True, False],
    )


def test_export_has_replayable_scorecard_and_strict_json_tables_figures(
    tmp_path,
):
    """Replay the exported scorecard and check the JSON, tables, and figure
    files.
    """
    card = _card()
    original = copy.deepcopy(card)
    result = export_weight_sensitivity(card, tmp_path, resolution=2)
    assert result["status"] == "evaluated"
    assert card == original
    assert result["analysis"]["baseline"] == reweight_scorecard(card)
    for path in result["artifacts"].values():
        from pathlib import Path

        assert Path(path).is_file()
        assert Path(path).stat().st_size > 0
    saved = json.loads(
        (tmp_path / "Correction_Weight_Sensitivity.json").read_text()
    )
    assert saved["analysis"]["point_count"] == 6
    assert "full_simplex" not in saved
    assert "configured_slice" not in saved
    assert saved["analysis_aliases"] == {
        "full_simplex": "analysis",
        "configured_slice": "analysis",
    }
    grid = pd.read_csv(result["artifacts"]["grid"])
    summary = pd.read_csv(result["artifacts"]["summary"])
    configured = summary.set_index("method")
    for row in result["analysis"]["baseline"]["candidates"]:
        if row["eligible"]:
            assert configured.at[
                row["method"], "configured_score"
            ] == pytest.approx(row["score"])
            assert (
                configured.at[row["method"], "configured_rank"] == row["rank"]
            )
    assert (
        configured.loc["failed", ["configured_score", "configured_rank"]]
        .isna()
        .all()
    )
    assert (
        configured.at["failed", "ineligibility_reason"]
        == "Exclusion reason not recorded."
    )
    assert len(grid) == 18
    assert summary["win_fraction"].sum() == pytest.approx(1)
    assert not grid.loc[grid.method == "failed", "eligible"].any()
    assert grid.loc[grid.method == "failed", "rank"].isna().all()
    assert (
        "<text"
        in (
            tmp_path / "Correction_Weight_Sensitivity_Dashboard.svg"
        ).read_text()
    )
    # The stage writes one complete dashboard; paths remain reusable in CSV.
    assert result["dashboard_layout"] == "three_component_ternary"
    assert result["configured_slice"] == result["analysis"]
    assert result["full_simplex"] == result["analysis"]
    assert result["one_weight_paths"]["paths"]
    assert (
        result["coverage"]["configured_slice"]["point_count"]
        == result["analysis"]["point_count"]
    )
    assert (tmp_path / "Correction_Weight_Sensitivity_Dashboard.svg").is_file()
    assert (tmp_path / "Correction_Weight_Sensitivity_Dashboard.pdf").is_file()
    assert not (
        tmp_path / "Correction_Weight_Sensitivity_Dashboard.png"
    ).exists()
    assert "One-weight path" in (
        tmp_path / "Correction_Weight_Sensitivity_Dashboard.svg"
    ).read_text(encoding="utf-8").replace("\u2013", "-")


def test_compact_four_component_json_is_directly_replottable(tmp_path):
    """Render a four-component dashboard from compact JSON without inline grid
    points.
    """
    result = export_weight_sensitivity(_card(four=True), tmp_path, step=0.5)
    saved = json.loads(
        (tmp_path / "Correction_Weight_Sensitivity.json").read_text()
    )
    assert saved["analysis_aliases"] == {
        "full_simplex": "analysis",
        "configured_slice": "slices[1].analysis",
    }
    assert "points" not in saved["analysis"]
    assert saved["analysis"]["points_storage"] == "grid_csv"
    assert saved["analysis"]["grid_scope"] == "full_simplex"
    assert all("points" not in item["analysis"] for item in saved["slices"])
    assert saved["analysis"] == result["analysis"]
    assert "points" not in result["full_simplex"]
    assert "points" not in result["configured_slice"]
    dashboard = plot_weight_sensitivity_dashboard(saved)
    assert len(dashboard._pimqc_sensitivity_panels["simplex"]) == 3


def test_compact_reexport_keeps_or_copies_complete_grid_table(tmp_path):
    """Preserve every row of the external grid when re-exporting compact
    results.
    """
    from pathlib import Path
    from pimqc.statistics.sensitivity_output import _write_outputs

    original_dir, copy_dir = tmp_path / "original", tmp_path / "copy"
    first = export_weight_sensitivity(_card(four=True), original_dir, step=0.5)
    original_csv = Path(first["artifacts"]["grid"]).read_bytes()
    saved = json.loads(Path(first["artifacts"]["result"]).read_text())
    # Legacy compact files store individual ranks only in their external grid.
    del saved["analysis"]["rank_frequency"]
    for row in saved["analysis"]["candidate_summary"]:
        for column in (
            "configured_rank",
            "configured_score",
            "ineligibility_reason",
        ):
            del row[column]
    for candidate in saved["analysis"]["baseline"]["candidates"]:
        candidate.pop("ineligibility_reason", None)
    _write_outputs(saved, original_dir)
    assert (
        saved["analysis"]["candidate_summary"]
        == first["analysis"]["candidate_summary"]
    )
    assert (
        saved["analysis"]["rank_frequency"]
        == first["analysis"]["rank_frequency"]
    )
    assert Path(saved["artifacts"]["grid"]).read_bytes() == original_csv
    _write_outputs(saved, copy_dir)
    assert Path(saved["artifacts"]["grid"]).read_bytes() == original_csv
    assert len(pd.read_csv(saved["artifacts"]["grid"])) == (10 + 3 * 6) * 3


def test_compact_reexport_reports_missing_external_grid(tmp_path):
    """Raise an explicit error when compact results refer to a missing grid
    file.
    """
    from pimqc.statistics.sensitivity_output import _write_outputs

    payload = export_weight_sensitivity(_card(), step=0.5)
    payload["analysis"].pop("points")
    payload["analysis"]["points_storage"] = "grid_csv"
    payload["analysis"]["grid_scope"] = "full_simplex"
    payload["artifacts"]["grid"] = str(tmp_path / "missing.csv")
    with pytest.raises(FileNotFoundError, match="source table is required"):
        _write_outputs(payload, tmp_path / "new")


def test_two_axis_export_retains_small_inline_points_for_replotting(tmp_path):
    """Retain the small two-axis grid inline for standalone plotting."""
    from pathlib import Path

    payload = export_weight_sensitivity(
        _card(supported=["technical_precision", "d_ratio"]),
        tmp_path,
        step=0.5,
    )
    saved = json.loads(Path(payload["artifacts"]["result"]).read_text())
    assert len(saved["analysis"]["points"]) == 3
    assert "points_storage" not in saved["analysis"]


def test_stage_hook_forwards_explicit_step_without_a_second_resolution(
    tmp_path,
):
    """Carry the configured step into the stage grid and one-weight paths."""
    card = _card()
    result = SimpleNamespace(
        audit=SimpleNamespace(metrics={"selection": {"scorecard": card}})
    )
    payload = run_stage_weight_sensitivity(
        result, stage="correction", config={"step": 0.25}
    )
    assert payload["analysis"]["point_count"] == 15
    assert payload["one_weight_paths"]["resolution"] == 5


def test_payload_separates_full_simplex_configured_slice_paths_and_coverage(
    tmp_path,
):
    """Preserve full-grid, slice, path, and coverage evidence in separate
    outputs.
    """
    result = export_weight_sensitivity(_card(), tmp_path, resolution=2)
    assert result["dashboard_layout"] == "three_component_ternary"
    assert result["full_simplex"] == result["analysis"]
    assert result["configured_slice"] == result["analysis"]
    assert len(result["one_weight_paths"]["paths"]) == 3
    assert result["coverage"]["full_simplex"]["scored_point_count"] == 6
    assert "coverage" not in result["artifacts"]
    summary = pd.read_csv(result["artifacts"]["summary"])
    assert summary["is_configured_slice"].all()
    assert set(summary["baseline_winner"]) == {
        result["analysis"]["baseline"]["winner"]
    }
    assert "dashboard_svg" in result["artifacts"]
    assert "path_dashboard_svg" not in result["artifacts"]
    assert "Baseline score contributions" not in (
        tmp_path / "Correction_Weight_Sensitivity_Dashboard.svg"
    ).read_text(encoding="utf-8")


def test_stage_hook_extracts_audit_and_writes_stage_subfolder(tmp_path):
    """Read the stage audit and export sensitivity files under its output
    directory.
    """
    card = _card()
    result = SimpleNamespace(
        audit=SimpleNamespace(metrics={"selection": {"scorecard": card}})
    )
    payload = run_stage_weight_sensitivity(
        result,
        stage="correction",
        config={"resolution": 2},
        output_dir=tmp_path,
    )
    assert (
        tmp_path / "Weight_Sensitivity" / "Correction_Weight_Sensitivity.json"
    ).exists()
    assert (
        payload["analysis"]["baseline"]["winner"]
        == reweight_scorecard(card)["winner"]
    )


def test_missing_auto_scorecard_is_an_explicit_status_artifact(tmp_path):
    """A skipped evaluation replaces stale package files with its status
    JSON.
    """
    directory = tmp_path / "Weight_Sensitivity"
    directory.mkdir()
    for suffix in ("Coverage.csv", "Grid.csv", "Dashboard.svg"):
        (directory / f"Imputation_Weight_Sensitivity_{suffix}").touch()
    result = SimpleNamespace(audit=SimpleNamespace(metrics={}))
    payload = run_stage_weight_sensitivity(
        result, stage="imputation", config={}, output_dir=tmp_path
    )
    assert payload["status"] == "not_evaluated"
    assert payload["reason"] == "no_auto_scorecard"
    assert payload["scorecard"] is None
    assert set(payload["artifacts"]) == {"result"}
    assert {path.name for path in directory.iterdir()} == {
        "Imputation_Weight_Sensitivity.json"
    }
    assert (
        "not_evaluated"
        in (
            tmp_path
            / "Weight_Sensitivity"
            / "Imputation_Weight_Sensitivity.json"
        ).read_text()
    )
