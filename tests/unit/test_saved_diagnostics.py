"""Scientific diagnostics are computed once, then survive portable rendering."""

import json
from dataclasses import fields, replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from pimqc import (
    DataNormalizer,
    MissingValueImputer,
    QualityAssessor,
    SignalCorrector,
)
from pimqc.plotting.assessment import render_assessment_comparison
from pimqc.plotting.correction import CorrectionPlotter
from pimqc.plotting.imputation import ImputationPlotter
from pimqc.plotting.normalization import NormalizationPlotter
from pimqc.plotting.sample_structure import plot_sample_structure_change_map
from pimqc.serialization import read_audit_payload, write_audit_payload
from pimqc.statistics import sample_structure
from tests.plot_fixtures import diagnostic_dataset as _dataset


def _forbid(*args, **kwargs):
    raise AssertionError("Rendering must not recompute scientific diagnostics")


@pytest.mark.parametrize("stage", ["normalization", "imputation", "correction"])
def test_saved_audit_renders_without_distance_or_qc_recalculation(
    stage, tmp_path, monkeypatch
):
    """
    Round-trip real stage evidence and forbid scientific work during drawing.
    """
    data = _dataset()
    if stage == "normalization":
        result = DataNormalizer(
            data, norm_method="PQN", n_jobs=1
        ).run_normalization()
    elif stage == "imputation":
        missing = data.intensity.copy()
        missing.iloc[0, 3] = np.nan
        result = MissingValueImputer(
            data.with_intensity(missing), mar_method="Median"
        ).run_imputation()
    else:
        result = SignalCorrector(
            data,
            base_est="QC-RLSC",
            rlsc_min_qc=3,
            cv_folds=2,
            n_jobs=1,
        ).run_signal_correction()
    artifact = write_audit_payload(result.audit, tmp_path / "audit")
    audit = read_audit_payload(artifact)
    payload = audit.plot_payload
    diagnostic = (
        audit.candidate_results[audit.selected_label]["sample_structure"]
        if stage == "correction"
        else payload.sample_structure
    )
    assert list(diagnostic["samples"].columns) == [
        "scale_shift",
        "rank_rho",
        "local_trust",
    ]
    assert len(diagnostic["samples"]) == 8
    assert diagnostic["pair_density"]["counts"].sum() == 8 * 7 // 2
    assert diagnostic["pair_density"]["n_neighbors"] == 3
    assert np.isfinite(
        diagnostic["metrics"]["sample_structure_composite_preservation"]
    )
    # Neither live processor methods nor pairwise geometry may run after
    # loading.
    monkeypatch.setattr(
        sample_structure, "calc_sample_structure_arrays", _forbid
    )
    monkeypatch.setattr(
        DataNormalizer, "_calc_qc_variance_stabilization_values", _forbid
    )
    monkeypatch.setattr(DataNormalizer, "_calc_qc_structure_values", _forbid)
    monkeypatch.setattr(SignalCorrector, "extract_qc_rsd_series", _forbid)
    monkeypatch.setattr("scipy.stats.wilcoxon", _forbid)
    monkeypatch.setattr(
        "pimqc.statistics.normalization.calculate_rle_diagnostics", _forbid
    )
    if stage == "normalization":
        assert payload.qc_diagnostics.keys() == {"Before Norm", "After Norm"}
        assert audit.selection is payload.selection
        assert audit.candidate_results is payload.selection.get(
            "candidate_results"
        )
        plotter = NormalizationPlotter(payload)
        dashboard = plotter.plot_normalization_dashboard()
    elif stage == "imputation":
        plotter = ImputationPlotter(payload)
        metrics, true, pred = audit.candidate_results[audit.selected_method]
        holdout = metrics["holdout_sample_structure"]
        assert isinstance(holdout["samples"], pd.DataFrame)
        assert list(holdout["samples"].columns) == list(
            diagnostic["samples"].columns
        )
        assert metrics["Sample_Structure_Score"] == pytest.approx(
            holdout["metrics"]["sample_structure_composite_preservation"]
        )
        dashboard = plotter.plot_imputation_method_dashboard(
            metrics=metrics,
            true_vals=true,
            pred_vals=pred,
            method_name=audit.selected_label,
        )
    else:
        assert audit.candidate_results is payload.candidate_results
        assert audit.selected_prediction is payload.selected_prediction
        plotter = CorrectionPlotter(payload)
        dashboard = plotter.plot_correction_dashboard(
            audit.candidate_results, audit.selected_label
        )
    assert dashboard is not None
    if stage == "correction":
        # The held-out folds have no complete predictions in this small
        # fixture. A zero gain cannot serve as an observed OOF QC-RSD.
        evidence = audit.candidate_results[audit.selected_label][
            "heldout_qc_gain"
        ]["feature_evidence"]
        assert evidence and not any(
            row["complete_prediction"] for row in evidence
        )
        assert set(dashboard.bricks_dict) == {
            "correction_eval_summary",
            "correction_component_scorecard",
            "correction_dashboard_legend",
            "selected_correction_qc_performance",
            "selected_correction_sample_structure",
        }
        structure_ax = dashboard.bricks_dict[
            "selected_correction_sample_structure"
        ]
        assert structure_ax.collections[0].get_array().sum() == 8 * 7 // 2
        qc_ax = dashboard.bricks_dict["selected_correction_qc_performance"]
        assert [tick.get_text() for tick in qc_ax.get_xticklabels()] == [
            "QC-RSD",
            "D-ratio",
        ]
    plotter.save_and_show_pw(
        dashboard, file_path=str(tmp_path / f"{stage}.svg"), show_plot=False
    )
    assert (tmp_path / f"{stage}.svg").stat().st_size > 1000
    if stage == "correction":
        method_dashboard = plotter.plot_correction_dashboard(
            audit.candidate_results,
            audit.selected_label,
            include_auto_summary=False,
        )
        assert set(method_dashboard.bricks_dict) == {
            "selected_correction_qc_performance",
            "selected_correction_sample_structure",
        }
        plotter.save_and_show_pw(
            method_dashboard,
            file_path=str(tmp_path / "correction_method.svg"),
            show_plot=False,
        )
        assert (tmp_path / "correction_method.svg").stat().st_size > 1000
        candidates = plotter.plot_correction_candidate_dashboard(
            audit.candidate_results, audit.selected_label
        )
        assert set(candidates.bricks_dict) == {
            "candidate_qc_rsd_comparison",
            "candidate_d_ratio_comparison",
            "correction_mode_legend",
        }
        rsd_labels = [
            tick.get_text()
            for tick in candidates.bricks_dict[
                "candidate_qc_rsd_comparison"
            ].get_yticklabels()
        ]
        assert len(rsd_labels) == 2  # Baseline and one final candidate result.
        assert all("Intra" not in label for label in rsd_labels)
        assert all("Inter" not in label for label in rsd_labels)
        assert all(
            "OOF" not in label and "Full" not in label for label in rsd_labels
        )
        np.testing.assert_allclose(
            candidates.bricks_dict["candidate_qc_rsd_comparison"].get_yticks(),
            candidates.bricks_dict["candidate_d_ratio_comparison"].get_yticks(),
        )
        plotter.save_and_show_pw(
            candidates,
            file_path=str(tmp_path / "correction_candidates.svg"),
            show_plot=False,
        )
        assert (tmp_path / "correction_candidates.svg").stat().st_size > 1000
    if stage != "imputation":
        names = {item.name for item in fields(audit)}
        assert "candidate_results" not in names
        assert "selection" not in names
        assert "selected_prediction" not in names
        wire = json.loads(
            (artifact / "payload.json").read_text(encoding="utf-8")
        )
        assert "candidate_results" not in wire["fields"]
    plt.close("all")


def test_structure_score_uses_study_samples_and_common_scale():
    """Use the same intensity scale and actual samples for structure
    comparisons.
    """
    data = _dataset()
    normalizer = DataNormalizer(data)
    raw = normalizer.frame
    transformed = raw.copy()
    subjects = raw.columns.get_level_values("Sample Type") == "Sample"
    transformed.loc[:, subjects] *= np.linspace(0.7, 1.8, subjects.sum())

    common = sample_structure.calc_sample_structure_preservation(
        raw, transformed
    )
    score = normalizer.calc_auto_norm_candidate_results(transformed)[
        "sample_structure_score"
    ]
    assert 0 < score < 1
    assert score == pytest.approx(
        common["sample_structure_composite_preservation"]
    )

    qc_only = raw.loc[:, ~subjects]
    missing = sample_structure.calc_sample_structure_preservation(
        qc_only, qc_only
    )
    assert np.isnan(missing["sample_structure_composite_preservation"])


def test_sample_structure_scores_and_plot_coordinates_share_one_geometry(
    monkeypatch,
):
    """
    Keep plot coordinates and unchanged scores aligned to one distance pass.
    """
    data = _dataset().annotated_frame()
    calls = []
    original = sample_structure.calc_sample_structure_arrays

    def counted(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(result)
        return result

    monkeypatch.setattr(
        sample_structure, "calc_sample_structure_arrays", counted
    )
    diagnostic = sample_structure.calc_sample_structure_diagnostics(data, data)
    assert len(calls) == 1
    assert diagnostic["metrics"][
        "sample_structure_composite_preservation"
    ] == pytest.approx(1)
    np.testing.assert_allclose(
        diagnostic["samples"]["scale_shift"], 0, atol=1e-10
    )
    np.testing.assert_allclose(diagnostic["samples"]["rank_rho"], 1)
    monkeypatch.setattr(
        sample_structure, "calc_sample_structure_arrays", _forbid
    )
    fig, ax = plt.subplots()
    plot_sample_structure_change_map(ax, diagnostic)
    np.testing.assert_allclose(
        ax.collections[0].get_offsets(),
        diagnostic["samples"][["scale_shift", "rank_rho"]],
    )
    plt.close(fig)


def test_saved_qa_comparison_and_validation(tmp_path, monkeypatch):
    """Draw restored audits in stage order without a live quality assessor."""
    data = _dataset()
    before = QualityAssessor(data).run_assessment().audit
    normalized = (
        DataNormalizer(data, norm_method="PQN").run_normalization().data
    )
    after = QualityAssessor(normalized).run_assessment().audit
    audits = {}
    for label, audit in (("Before", before), ("After", after)):
        path = write_audit_payload(audit, tmp_path / label)
        audits[label] = read_audit_payload(path)
    original_stage = audits["Before"].plot_payload.data.context.pipeline_stage
    monkeypatch.setattr(QualityAssessor, "run_assessment", _forbid)
    assets = render_assessment_comparison(audits, tmp_path / "comparison")
    assert set(assets) == {
        "01_QC_Sample_RSD_Dashboard",
        "02_PCA_Scatter_Dashboard",
        "03_QC_Correlation_Dashboard",
        "04_Outlier_Diagnosis_Dashboard",
    }
    for path in assets.values():
        text = path.read_text(encoding="utf-8")
        assert "Before" in text and "After" in text
        assert text.index("Before") < text.index("After")
    assert (
        audits["Before"].plot_payload.data.context.pipeline_stage
        == original_stage
    )
    single = render_assessment_comparison(
        {"Only": audits["Before"]}, tmp_path / "single"
    )
    assert len(single) == 4
    assert all(path.is_file() for path in single.values())
    skipped = replace(before, skipped=True, plot_payload=None)
    assert (
        render_assessment_comparison({"Skipped": skipped}, tmp_path / "skipped")
        == {}
    )
    assert not (tmp_path / "skipped").exists()
    with pytest.raises(ValueError, match="consistent"):
        render_assessment_comparison(
            {
                "Before": before,
                "After": replace(after, correlation_method="Different"),
            },
            tmp_path / "invalid",
        )
    plt.close("all")


def test_native_report_and_saved_qa_share_compositor(tmp_path, monkeypatch):
    """
    Require reports and independent comparisons to use one drawing entry point.
    """
    from pimqc.plotting.assessment import comparison
    from pimqc.reporting import utils

    assert (
        utils.render_assessment_comparison
        is comparison.render_assessment_comparison
    )
    from pimqc.plotting import assembly

    assert not hasattr(assembly, "stitch_svg_grids")
    reporter = utils.VisualAssetReporter(tmp_path)
    audit = QualityAssessor(_dataset()).run_assessment().audit
    audits = {"Before": audit, "After": audit}
    calls = []

    def compose(directories, output_dir, **kwargs):
        calls.append((directories, kwargs))
        return {
            "02_PCA_Scatter_Dashboard": output_dir
            / "02_PCA_Scatter_Dashboard.svg"
        }

    monkeypatch.setattr(utils, "render_assessment_comparison", compose)
    assets = reporter.compile_assessor_report(audits, is_multi_batch=False)
    assert len(calls) == 1
    assert len(calls[0][0]) == 2
    assert "02_PCA_Scatter_Dashboard" in assets
