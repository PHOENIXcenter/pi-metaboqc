"""The opt-in mask sweep audits selection without changing imputation."""

from importlib import import_module

import numpy as np
import pandas as pd
import pytest

from pimqc import MissingValueImputer
from pimqc.config import validate_pipeline_params
from pimqc.core import MetaboDataset
from pimqc.pipeline import PipelineResult
from pimqc.plotting.imputation.mask_sensitivity import (
    plot_mask_sensitivity,
    save_mask_sensitivity,
)
from pimqc.processing.imputation.sensitivity import (
    export_mask_sensitivity,
    summarize_mask_recovery,
    summarize_mask_scenarios,
)
from scipy.stats import binomtest, t


ALL_DESIGNS = {
    "mask_sensitivity_scopes": ["all_observed", "reconstruction_rows"],
    "mask_sensitivity_strategies": [
        "random",
        "support_aware_random",
        "gmm_low_abundance",
    ],
}


@pytest.mark.parametrize("include_candidates", [False, True])
def test_mask_figure_uses_paired_frequencies_and_preserves_solo_seeds(
    include_candidates,
):
    """Use paired frequencies and retain seeds with only one scored
    candidate.
    """
    import matplotlib.pyplot as plt

    common = dict(
        scope="all_observed",
        strategy="random",
        input_missing_fraction=0.1,
        masked_input_missing_fraction=0.2,
    )
    scenarios = pd.DataFrame(
        [
            dict(
                common,
                requested_fraction=0.1,
                status="scored",
                selected_method="KNN",
                runner_up="BPCA",
                score_margin=0.02,
            ),
            dict(
                common,
                requested_fraction=0.1,
                status="scored",
                selected_method="BPCA",
                runner_up="KNN",
                score_margin=0.04,
            ),
            dict(
                common,
                requested_fraction=0.1,
                status="scored",
                selected_method="LLS",
            ),
            dict(common, requested_fraction=0.1, status="no_holdout"),
            dict(
                common,
                requested_fraction=0.2,
                status="scored",
                selected_method="KNN",
                runner_up="BPCA",
                score_margin=0.03,
            ),
            dict(
                common,
                requested_fraction=0.3,
                status="scored",
                selected_method="KNN",
            ),
        ]
    )
    summary = summarize_mask_scenarios(scenarios)
    payload = {"summary": summary, "scenarios": scenarios}
    if include_candidates:
        payload["candidates"] = pd.DataFrame(
            [
                dict(
                    common,
                    requested_fraction=0.1,
                    method=method,
                    benchmark_role=role,
                )
                for method, role in [
                    ("BPCA", "production"),
                    ("KNN", "production"),
                    ("LLS", "production"),
                    ("QRILC", "control"),
                ]
            ]
        )
    figure = plot_mask_sensitivity(payload)
    try:
        metadata, wins, runners, leads = figure.axes
        methods = ["BPCA", "KNN"]
        expected_wins = ["1/2", "1/2", "0/1", "1/1", "—", "—"]
        expected_runners = ["1/2", "1/2", "1/1", "0/1", "—", "—"]
        if include_candidates:
            methods.append("LLS")
            expected_wins = [
                "1/2",
                "1/2",
                "0/2",
                "0/1",
                "1/1",
                "0/1",
                "—",
                "—",
                "—",
            ]
            expected_runners = [
                "1/2",
                "1/2",
                "0/2",
                "1/1",
                "0/1",
                "0/1",
                "—",
                "—",
                "—",
            ]
        assert [label.get_text() for label in wins.get_xticklabels()] == methods
        assert [label.get_text() for label in wins.texts] == expected_wins
        assert [label.get_text() for label in runners.texts] == expected_runners
        assert [label.get_text() for label in metadata.texts[5:10]] == [
            "10%",
            "20.0%",
            "2",
            "1",
            "1",
        ]
        assert leads.containers[0].has_xerr
        assert not leads.containers[1].has_xerr
        assert [label.get_text() for label in leads.texts] == ["—"]
        assert all(
            axis.get_ylim() == metadata.get_ylim()
            for axis in (wins, runners, leads)
        )
    finally:
        plt.close(figure)


def _dataset(with_gaps=True):
    rng = np.random.default_rng(4)
    meta = pd.DataFrame(
        {
            "Sample Type": ["QC"] * 4 + ["Sample"] * 12 + ["Blank"],
            "Bio Group": ["QC"] * 4 + ["A"] * 6 + ["B"] * 6 + ["Blank"],
            "Batch": "B1",
            "Inject Order": range(1, 18),
        },
        index=[f"sample-{i}" for i in range(17)],
    )
    frame = pd.DataFrame(rng.lognormal(size=(10, 17)), columns=meta.index)
    if with_gaps:
        frame.iloc[0, 5] = np.nan
        frame.iloc[1, 4] = np.nan
        frame.iloc[2, 0] = np.nan
    return MetaboDataset.from_tables(frame, meta)


def test_optional_mask_sweep_uses_production_input_once(tmp_path, monkeypatch):
    """Reuse the production input across the optional masking sweep."""
    from pimqc.plotting.base import BasePlotter

    previews = []
    monkeypatch.setattr(
        BasePlotter, "preview_saved_dashboard", staticmethod(previews.append)
    )
    import pimqc.processing.imputation.sensitivity as sensitivity

    # Standalone stage calls receive the tutorial's unmodified base config.
    imputer = MissingValueImputer(
        _dataset(),
        pipeline_params={
            "WeightSensitivity": {"enabled": True},
            "MissingValueImputer": {
                "auto_methods": ["KNN", "Median"],
                "mask_sensitivity": True,
                "mask_sensitivity_ratios": [0.2],
                "mask_sensitivity_seeds": [17],
            },
        },
    )
    result = imputer.run_imputation()
    assert result.mask_sensitivity is None
    assert result.weight_sensitivity is None
    matrix = result.data.intensity.copy()
    ranking = result.audit.metrics["selection"]["scorecard"]
    actual_sweep = sensitivity.run_mask_sensitivity
    calls = []

    def count_sweeps(processor, fitted):
        calls.append(processor)
        return actual_sweep(processor, fitted)

    monkeypatch.setattr(sensitivity, "run_mask_sensitivity", count_sweeps)
    sweep = imputer.run_mask_sensitivity(result)
    assert sweep["scenarios"].input_missing.tolist() == [3]
    assert set(sweep["candidates"].method) == {"KNN", "Median"}
    assert result.audit.metrics["selection"]["scorecard"] == ranking
    pd.testing.assert_frame_equal(result.data.intensity, matrix)
    assert imputer.run_mask_sensitivity(result, tmp_path) is sweep
    assert (
        tmp_path / "Mask_Sensitivity" / "Imputation_Mask_Sensitivity.svg"
    ).is_file()
    assert (
        imputer.run_mask_sensitivity(result, tmp_path)
        is result.mask_sensitivity
        is sweep
    )
    assert calls == [imputer]
    assert previews == [sweep["artifacts"]["dashboard_svg"]] * 2
    with pytest.raises(ValueError, match="latest imputation result"):
        MissingValueImputer(_dataset()).run_mask_sensitivity(result)


def test_final_matrix_rmse_pools_shared_holdouts_and_scores_full_fallback():
    """Pool common targets and include fallback predictions in final RMSE."""
    import matplotlib.pyplot as plt

    key = dict(
        scope="all_observed",
        strategy="random",
        requested_fraction=0.7,
        unresolved_count=0,
    )
    candidates = pd.DataFrame(
        [
            dict(
                key,
                method="KNN",
                benchmark_role="production",
                native_count=2,
                fallback_count=0,
                held_out=2,
                predicted=2,
                log2p1_rmse=1.0,
            ),
            dict(
                key,
                method="KNN",
                benchmark_role="production",
                native_count=1,
                fallback_count=1,
                held_out=2,
                predicted=2,
                log2p1_rmse=2.0,
            ),
            dict(
                key,
                method="MinProb",
                benchmark_role="control",
                native_count=0,
                fallback_count=2,
                held_out=2,
                predicted=2,
                log2p1_rmse=0.9,
            ),
        ]
    )
    recovery = summarize_mask_recovery(candidates).set_index("method")
    assert recovery.loc["KNN", "delivered_log2p1_rmse"] == pytest.approx(
        np.sqrt(2.5)
    )
    assert recovery.loc["MinProb", "delivered_log2p1_rmse"] == pytest.approx(
        0.9
    )
    assert recovery.loc["MinProb", "fallback_fraction"] == 1
    assert recovery.loc["KNN", "native_coverage"] == 0.75
    scenarios = pd.DataFrame(
        [
            dict(
                key,
                status="scored",
                selected_method="KNN",
                score_margin=np.nan,
                input_missing_fraction=0.02,
                masked_input_missing_fraction=0.706,
            )
        ]
    )
    figure = plot_mask_sensitivity(
        dict(
            candidates=candidates,
            scenarios=scenarios,
            summary=summarize_mask_scenarios(scenarios),
        )
    )
    try:
        (error,) = figure.axes
        assert [label.get_text() for label in error.get_yticklabels()] == [
            "KNN",
            "MinProb (control)",
        ]
        # This legacy table did not store per-seed NRMSE or truth ranges.
        assert [label.get_text() for label in error.texts] == ["—", "—"]
    finally:
        plt.close(figure)


def test_partial_delivery_or_absent_seed_cannot_improve_final_rmse():
    """Prevent incomplete predictions or missing seeds from improving RMSE."""
    import matplotlib.pyplot as plt

    key = dict(
        scope="all_observed",
        strategy="random",
        requested_fraction=0.2,
        model_seed=8,
    )
    scenarios = pd.DataFrame(
        [
            dict(
                key,
                mask_seed=seed,
                held_out=n,
                status="scored",
                selected_method="Median",
                score_margin=np.nan,
                input_missing_fraction=0.01,
                masked_input_missing_fraction=0.21,
            )
            for seed, n in [(1, 2), (2, 6)]
        ]
    )
    candidates = pd.DataFrame(
        [
            dict(
                key,
                method=method,
                mask_seed=seed,
                held_out=n,
                predicted=p,
                native_count=p,
                fallback_count=0,
                unresolved_count=n - p,
                benchmark_role="production",
                log2p1_rmse=rmse,
                nrmse=rmse / seed,
            )
            for method, seed, n, p, rmse in [
                ("Median", 1, 2, 2, 1.0),
                ("Median", 2, 6, 6, 2.0),
                ("KNN", 1, 2, 2, 0.3),
                ("KNN", 2, 6, 5, 0.05),
                ("LLS", 1, 2, 2, 0.01),
            ]
        ]
    )
    recovery = summarize_mask_recovery(candidates, scenarios).set_index(
        "method"
    )
    assert recovery.loc["Median", "delivered_log2p1_rmse"] == pytest.approx(
        np.sqrt(26 / 8)
    )
    assert recovery.loc["KNN", "delivered_coverage"] == 7 / 8
    assert recovery.loc["LLS", "delivered_coverage"] == 2 / 8
    assert recovery.loc[["KNN", "LLS"], "delivered_log2p1_rmse"].isna().all()
    figure = plot_mask_sensitivity(
        dict(
            candidates=candidates,
            scenarios=scenarios,
            summary=summarize_mask_scenarios(scenarios),
        )
    )
    try:
        error, gain, coverage = figure.axes
        assert [label.get_text() for label in error.texts] == [
            "1.0000",
            "—",
            "—",
        ]
        assert [label.get_text() for label in gain.texts] == ["0.0%", "—", "—"]
        assert [label.get_text() for label in coverage.texts] == [
            "100%",
            "87.5%",
            "25%",
        ]
    finally:
        plt.close(figure)


def test_paired_median_gains_and_raw_feature_diagnostics():
    """Compare paired gains over Median and retain feature-level diagnostics."""
    from pimqc.processing.imputation.holdout_diagnostics import (
        final_holdout_diagnostics,
    )

    key = dict(
        scope="all_observed",
        strategy="random",
        requested_fraction=0.2,
        model_seed=8,
        native_count=2,
        fallback_count=0,
        unresolved_count=0,
        held_out=2,
        predicted=2,
        log2p1_rmse=1.0,
        benchmark_role="production",
    )
    candidates = pd.DataFrame(
        [
            dict(key, mask_seed=s, method=m, nrmse=v)
            for s, m, v in [
                (0, "Median", 0.1),
                (1, "Median", 0.3),
                (0, "KNN", 0.08),
                (1, "KNN", 0.12),
            ]
        ]
    )
    pooled = summarize_mask_recovery(candidates).set_index("method")
    assert pooled.loc["KNN", "mean_seed_nrmse"] == pytest.approx(0.1)
    assert pooled.loc["KNN", "mean_paired_gain_vs_median_pct"] == pytest.approx(
        40.0
    )
    candidates.loc[0, "nrmse"] = 0.0
    assert (
        summarize_mask_recovery(candidates)
        .mean_paired_gain_vs_median_pct.isna()
        .all()
    )

    truth = np.array([2.0, 4.0, 1000.0])
    cache = {
        "KNN": ({}, truth, np.array([3.0, 3.0, 1300.0])),
        "Median": ({}, truth, np.array([6.0, 4.0, 1000.5])),
    }
    diagnostics = final_holdout_diagnostics(
        cache, ["A", "A", "B"], ["I", "II", "III"]
    )
    assert diagnostics["KNN"]["features_better_than_median"] == 1
    assert diagnostics["KNN"]["features_compared_with_median"] == 2
    assert diagnostics["KNN"]["worst_fold_error"] == 2.0**300
    assert diagnostics["KNN"]["worst_direction"] == "over"
    assert (
        diagnostics["KNN"]["worst_feature"],
        diagnostics["KNN"]["worst_sample"],
    ) == ("B", "III")
    del cache["Median"]
    assert (
        "features_better_than_median"
        not in final_holdout_diagnostics(
            cache, ["A", "A", "B"], ["I", "II", "III"]
        )["KNN"]
    )


DEMO_METHODS = ["KNN", "Median", "LLS", "BPCA", "MinProb", "QRILC"]


def test_mask_sensitivity_reuses_production_scorer_and_preserves_output(
    tmp_path,
):
    """Reuse the production scoring rule and preserve the delivered matrix."""
    baseline = MissingValueImputer(
        _dataset(), auto_methods=DEMO_METHODS
    ).run_imputation()
    result = MissingValueImputer(
        _dataset(), auto_methods=DEMO_METHODS
    ).run_imputation(
        mask_sensitivity=True,
        mask_sensitivity_ratios=[0.05, 0.70],
        # Include the production seed as one replicate so that the exact
        # production mask/scoring contract remains covered.  The remaining
        # seeds exercise the replicate-only branch of the sensitivity audit.
        mask_sensitivity_seeds=[0, 37, 123, 211, 307],
        **ALL_DESIGNS,
    )
    pd.testing.assert_frame_equal(
        result.data.intensity, baseline.data.intensity
    )
    pd.testing.assert_frame_equal(
        result.audit.mask_entries, baseline.audit.mask_entries
    )
    assert result.audit.selected_method == baseline.audit.selected_method
    baseline_fits = baseline.audit.metrics["selection"]["lls_fits"]
    assert {row["role"] for row in baseline_fits} == {"QC", "Subject"}
    assert result.audit.metrics["selection"]["lls_fits"] == baseline_fits
    assert baseline.mask_sensitivity is None
    tables = result.mask_sensitivity
    scenarios = tables["scenarios"]
    candidates = tables["candidates"]
    summary = tables["summary"]
    assert {
        "mask_seeds",
        "scored_seeds",
        "modal_method",
        "winner_count",
        "win_fraction",
        "win_ci_low",
        "win_ci_high",
        "paired_seeds",
        "mean_margin",
        "margin_ci_half_width",
        "input_missing_fraction",
        "mean_masked_input_missing_fraction",
    }.issubset(summary.columns)
    assert len(summary) == 2 * 3 * 2
    assert len(scenarios) == 60
    assert set(scenarios.input_total) == {160}
    assert set(scenarios.input_missing) == {3}
    np.testing.assert_allclose(
        scenarios.masked_input_missing_fraction,
        (scenarios.input_missing + scenarios.held_out) / scenarios.input_total,
    )
    baseline_seed = int(baseline.audit.metrics["evaluation_mask"]["seed"])
    baseline_point = scenarios.loc[
        scenarios.scope.eq("all_observed")
        & scenarios.strategy.eq("random")
        & scenarios.requested_fraction.eq(0.05)
        & scenarios.mask_seed.eq(baseline_seed)
    ].iloc[0]
    assert baseline_point.selected_method == baseline.audit.selected_method
    baseline_scored = candidates.loc[
        candidates.scope.eq("all_observed")
        & candidates.strategy.eq("random")
        & candidates.requested_fraction.eq(0.05)
        & candidates.mask_seed.eq(baseline_seed)
    ]
    for row in baseline_scored.itertuples():
        # The production seed is an exact replay.  This assertion catches
        # accidental drift between the normal AUTO scorer and sensitivity.
        reference = baseline.audit.candidate_results[row.method][0]
        assert row.status == reference.get("status", "ok")
        _, truth, predictions = baseline.audit.candidate_results[row.method]
        if row.predicted == row.held_out:
            np.testing.assert_allclose(
                row.log2p1_rmse, np.sqrt(np.mean((truth - predictions) ** 2))
            )
        else:
            assert pd.isna(row.log2p1_rmse)
        if row.status == "ok":
            assert np.isfinite(row.auto_score)
            np.testing.assert_allclose(
                row.auto_score,
                reference.get("Auto_Score"),
                rtol=1e-10,
                atol=1e-12,
            )
        else:
            assert pd.isna(row.auto_score)

    # Replicate seeds are allowed to differ in support and therefore in
    # per-method status.  Keep the status check explicit for those rows.
    replicate_scored = candidates.loc[
        candidates.scope.eq("all_observed")
        & candidates.strategy.eq("random")
        & candidates.requested_fraction.eq(0.05)
        & candidates.mask_seed.ne(baseline_seed)
    ]
    assert set(replicate_scored.status).issubset(
        {"ok", "unsupported_holdout", "failed", "not_assessed"}
    )
    support = tables["lls_support"]
    support = support[support.scope.eq("reconstruction_rows")]
    assert (
        support.lls_complete_references_after
        == support.lls_complete_references_before
    ).all()

    export_mask_sensitivity(tables, tmp_path)
    save_mask_sensitivity(tables, tmp_path)
    artifacts = {
        path.suffix for path in (tmp_path / "Mask_Sensitivity").iterdir()
    }
    assert artifacts == {".csv", ".pdf", ".svg"}
    note = tmp_path / "Mask_Sensitivity" / "research-notes.txt"
    note.write_text("keep", encoding="utf-8")
    export_mask_sensitivity(None, tmp_path)
    assert list(note.parent.iterdir()) == [note]
    assert len(tables["artifacts"]) == 8
    pipeline = PipelineResult(
        stage_tables={},
        stage_results={"missing_value_imputation": result},
        assessments={},
        pipeline_metrics={},
        qa_metrics={},
        report_input=None,
    )
    assert pipeline.mask_sensitivity is tables


def test_complete_inputs_can_check_observed_cells_without_creating_targets():
    """Mask observed cells without introducing real gaps into a complete
    input.
    """
    result = MissingValueImputer(
        _dataset(with_gaps=False), auto_methods=DEMO_METHODS
    ).run_imputation(
        mask_sensitivity=True,
        mask_sensitivity_ratios=[0.70],
        **ALL_DESIGNS,
    )
    assert result.audit.skipped
    scenarios = result.mask_sensitivity["scenarios"]
    observed = scenarios[scenarios.scope.eq("all_observed")]
    targeted = scenarios[scenarios.scope.eq("reconstruction_rows")]
    ordinary = observed[observed.strategy.ne("support_aware_random")]
    assert ordinary.status.eq("scored").any()
    assert set(ordinary.status) <= {"scored", "no_full_holdout_candidate"}
    for scenario in ordinary[
        ordinary.status.eq("no_full_holdout_candidate")
    ].itertuples():
        records = result.mask_sensitivity["candidates"]
        arms = records.loc[
            records.scope.eq(scenario.scope)
            & records.strategy.eq(scenario.strategy)
            & records.mask_seed.eq(scenario.mask_seed)
        ]
        assert set(arms.method) == {
            "KNN",
            "Median",
            "LLS",
            "BPCA",
            "MinProb",
            "QRILC",
        }
        assert (arms.predicted < arms.held_out).all()
        assert (arms.excluded_features + arms.excluded_samples > 0).all()
    assert (
        observed[observed.strategy.eq("support_aware_random")]
        .status.eq("no_holdout")
        .all()
    )
    assert targeted.status.eq("no_holdout").all()


def test_joint_tests_route_does_not_hide_artificial_validation_targets():
    """Keep artificial validation targets visible under the joint test
    policy.
    """
    result = MissingValueImputer(
        _dataset(with_gaps=False),
        imputation_policy="joint_tests",
        auto_methods=DEMO_METHODS,
    ).run_imputation(
        mask_sensitivity=True,
        mask_sensitivity_ratios=[0.05],
        mask_sensitivity_scopes=["all_observed"],
        mask_sensitivity_strategies=["random"],
    )

    assert result.audit.skipped
    scenario = result.mask_sensitivity["scenarios"].iloc[0]
    assert scenario.status == "scored"
    candidates = result.mask_sensitivity["candidates"]
    assert set(candidates.method) == {
        "KNN",
        "Median",
        "LLS",
        "BPCA",
        "MinProb",
        "QRILC",
    }
    assert candidates.eligible_for_auto.all()
    assert candidates.status.eq("ok").all()
    assert candidates.predicted.eq(candidates.held_out).all()
    assert (
        (candidates.native_count + candidates.fallback_count)
        .eq(candidates.predicted)
        .all()
    )


def test_opt_in_default_scans_configured_strategy_on_linear_grid():
    """Scan a linear grid with the selected masking strategy."""
    from loguru import logger

    config = validate_pipeline_params({})["MissingValueImputer"]
    assert config["mask_sensitivity"] is False
    assert config["mask_sensitivity_ratios"] == [
        0.05,
        0.10,
        0.20,
        0.30,
        0.40,
        0.50,
        0.60,
        0.70,
    ]
    messages = []
    sink = logger.add(
        lambda m: messages.append(m.record["message"]), level="INFO"
    )
    try:
        result = MissingValueImputer(
            _dataset(),
            auto_methods=DEMO_METHODS,
            mask_strategy="support_aware_random",
        ).run_imputation(
            mask_sensitivity=True,
            mask_sensitivity_ratios=[0.05],
            mask_sensitivity_seeds=[2, 7],
        )
    finally:
        logger.remove(sink)
    assert sum(m.startswith("Mask 5% |") for m in messages) == 1
    assert sum(m.startswith('Simulating "KNN"') for m in messages) == 1
    rows = result.mask_sensitivity["scenarios"]
    assert list(rows.mask_seed) == [2, 7]
    assert set(rows.scope) == {"all_observed"}
    assert set(rows.strategy) == {"support_aware_random"}


def test_mask_sensitivity_summary_reports_wilson_and_margin_ci():
    """Aggregate winners use Wilson intervals and paired margin t intervals."""
    scenarios = pd.DataFrame(
        [
            {
                "scope": "all_observed",
                "strategy": "random",
                "requested_fraction": 0.2,
                "mask_seed": seed,
                "status": "scored",
                "selected_method": method,
                "score_margin": margin,
                "input_missing_fraction": 0.1,
                "masked_input_missing_fraction": 0.1 + seed / 1000,
            }
            for seed, method, margin in [
                (1, "KNN", 0.10),
                (2, "KNN", 0.20),
                (3, "KNN", 0.15),
                (4, "LLS", np.nan),
                (5, "LLS", 0.05),
            ]
        ]
    )
    summary = summarize_mask_scenarios(scenarios)
    row = summary.iloc[0]
    assert row.mask_seeds == 5
    assert row.scored_seeds == 5
    assert row.modal_method == "KNN"
    assert row.winner_count == 3
    assert row.win_fraction == pytest.approx(3 / 5)
    interval = binomtest(3, 5).proportion_ci(method="wilson")
    assert row.win_ci_low == pytest.approx(interval.low)
    assert row.win_ci_high == pytest.approx(interval.high)
    margins = np.array([0.10, 0.20, 0.15, 0.05])
    assert row.paired_seeds == 4
    assert row.mean_margin == pytest.approx(margins.mean())
    expected_half_width = t.ppf(0.975, 3) * margins.std(ddof=1) / np.sqrt(4)
    assert row.margin_ci_half_width == pytest.approx(expected_half_width)
    assert row.input_missing_fraction == pytest.approx(0.1)
    assert row.mean_masked_input_missing_fraction == pytest.approx(
        np.mean([0.101, 0.102, 0.103, 0.104, 0.105])
    )


def test_mask_sensitivity_summary_missing_ci_for_single_observation():
    """Leave the confidence interval undefined for a single observation."""
    scenarios = pd.DataFrame(
        [
            {
                "scope": "all_observed",
                "strategy": "random",
                "requested_fraction": 0.2,
                "mask_seed": 1,
                "status": "scored",
                "selected_method": "KNN",
                "score_margin": np.nan,
                "input_missing_fraction": 0.0,
                "masked_input_missing_fraction": 0.2,
            }
        ]
    )
    row = summarize_mask_scenarios(scenarios).iloc[0]
    assert row.win_fraction == 1.0
    assert row.win_ci_low == pytest.approx(
        binomtest(1, 1).proportion_ci(method="wilson").low
    )
    assert row.paired_seeds == 0
    assert pd.isna(row.margin_ci_half_width)


@pytest.mark.parametrize(
    "settings",
    [
        {"mask_sensitivity": "true"},
        {"mask_sensitivity_ratios": []},
        {"mask_sensitivity_ratios": [0.05, 0.05]},
        {"mask_sensitivity_ratios": [1.0]},
        {"mask_sensitivity_seeds": [-1]},
        {"mask_sensitivity_scopes": []},
        {"mask_sensitivity_strategies": ["random", "random"]},
    ],
)
def test_mask_sensitivity_config_checks_settings(settings):
    """Reject invalid mask sweep parameters before running any fits."""
    with pytest.raises(ValueError, match="Invalid pipeline configuration"):
        validate_pipeline_params({"MissingValueImputer": settings})


def test_pipeline_mask_override_preserves_configured_ratios_and_seeds(
    monkeypatch,
):
    """Retain configured ratios and seeds when toggling the sweep."""
    module = import_module("pimqc.pipeline")
    settings = {
        "mask_sensitivity": False,
        "mask_sensitivity_ratios": [0.2, 0.7],
        "mask_sensitivity_seeds": [11, 37],
    }

    class ReachedBuilder(Exception):
        pass

    def capture_builder(*, pipeline_params, **_):
        resolved = pipeline_params["MissingValueImputer"]
        assert all(
            resolved[key] == value
            for key, value in {
                **settings,
                "mask_sensitivity": True,
            }.items()
        )
        raise ReachedBuilder

    monkeypatch.setattr(module, "MetaboDatasetBuilder", capture_builder)
    with pytest.raises(ReachedBuilder):
        module.run_pipeline(
            pd.DataFrame(),
            pd.DataFrame(),
            {"MissingValueImputer": settings},
            mask_sensitivity=True,
        )
    assert settings["mask_sensitivity"] is False
