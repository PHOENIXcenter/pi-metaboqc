"""Operational routes drive processing while historical data stay readable."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from pimqc.config.resolution import resolve_stage_config
from pimqc.config.schema import MissingValueImputerConfig, PipelineConfig
from pimqc.core.routes import (
    R_ROUTE,
    S_ROUTE,
    normalize_route,
    routes_from_metadata,
)
from pimqc.processing.filtering import (
    FeatureMissingValueFilter,
    FeatureQualityFilter,
)
from pimqc.processing.imputation import MissingValueImputer
from pimqc.serialization import (
    read_audit_payload,
    read_metabo_dataset,
    write_audit_payload,
    write_metabo_dataset,
)
from tests.datasets import regression_dataset
from tests.filtering_fixtures import _quality_dataset


@pytest.mark.parametrize(
    "value, expected",
    [
        ("MAR", R_ROUTE),
        (" mar ", R_ROUTE),
        ("r-route", R_ROUTE),
        ("MNAR", S_ROUTE),
        (" s-route ", S_ROUTE),
        ("MNAR (Group & QC)", S_ROUTE),
        ("S-route (QC)", S_ROUTE),
    ],
)
def test_route_aliases(value, expected):
    """Normalize route aliases to the canonical stored method names."""
    assert normalize_route(value) == expected


def test_unroutable_values_and_conflicting_columns_are_rejected():
    """Reject invalid route labels and conflicting alias columns."""
    for value in (None, pd.NA, "MCAR", "typo"):
        with pytest.raises(ValueError, match="imputation_route"):
            normalize_route(value)
    metadata = pd.DataFrame(
        {
            "imputation_route": [R_ROUTE],
            "missingness_type": ["MNAR"],
        },
        index=["feature"],
    )
    with pytest.raises(ValueError, match="Conflicting"):
        routes_from_metadata(metadata)
    assert normalize_route("INVALID", strict=False) == "INVALID"


def test_config_aliases_preserve_serialized_names_and_priority():
    """Preserve legacy serialized keys while resolving route aliases."""
    params = {
        "MissingValueImputer": {
            "r_route_method": "median",
            "s_route_method": "global",
        }
    }
    settings = PipelineConfig.model_validate(params).model_dump()
    assert settings["MissingValueImputer"]["mar_method"] == "Median"
    assert settings["MissingValueImputer"]["mnar_method"] == "Global"
    assert "r_route_method" not in settings["MissingValueImputer"]
    engine = MissingValueImputer(
        regression_dataset(),
        pipeline_params=params,
        r_route_method="KNN",
    )
    assert engine.config["mar_method"] == "KNN"
    engine.run_imputation(r_route_method="Median", s_route_method="Row-wise")
    assert engine.config["mar_method"] == "Median"
    assert engine.config["mnar_method"] == "Row-wise"
    settings = resolve_stage_config(
        params,
        "MissingValueImputer",
        {"mar_method": "Auto"},
        {"r_route_method": "KNN"},
    )
    assert settings["mar_method"] == "KNN"


def test_conflicting_method_aliases_fail_before_execution(tmp_path):
    """Fail before processing when canonical and alias methods disagree."""
    with pytest.raises(ValueError, match="Conflicting"):
        MissingValueImputerConfig(r_route_method="Median", mar_method="KNN")
    with pytest.raises(ValueError, match="Conflicting"):
        MissingValueImputer(
            regression_dataset(), r_route_method="Median", mar_method="KNN"
        )
    engine = MissingValueImputer(regression_dataset())
    destination = tmp_path / "must-not-exist"
    with pytest.raises(ValueError, match="Conflicting"):
        engine.run_imputation(
            destination,
            r_route_method="Median",
            mar_method="KNN",
        )
    assert not destination.exists()


@pytest.mark.parametrize("strategy", ["random", "gmm_low_abundance"])
def test_reconstruction_mask_respects_roles_missing_cells_and_training_support(
    strategy,
):
    """Hold out observed cells while retaining training support within batch and
    role.
    """
    from pimqc.processing.imputation.masking import plan_reconstruction_mask

    frame = pd.DataFrame(np.arange(60.0, dtype=float).reshape(5, 12))
    frame.iloc[0, :2] = np.nan
    frame.iloc[1, 1] = np.nan
    roles = np.tile(["QC", "QC", "Subject", "Subject", "Blank", "Blank"], 2)
    batches = np.repeat(["B1", "B2"], 6)
    mask, summary = plan_reconstruction_mask(
        frame, batches, roles, 0.75, 123, strategy
    )
    repeated, _ = plan_reconstruction_mask(
        frame, batches, roles, 0.75, 123, strategy
    )
    pd.testing.assert_frame_equal(mask, repeated)
    assert not (mask & frame.isna()).to_numpy().any()
    assert not mask.loc[:, roles == "Blank"].to_numpy().any()
    for batch in np.unique(batches):
        for role in ["QC", "Subject"]:
            cols = (batches == batch) & (roles == role)
            originally_available = frame.loc[:, cols].notna().sum(axis=1) > 0
            remaining = frame.mask(mask).loc[:, cols].notna().sum(axis=1)
            assert (remaining[originally_available] >= 1).all()
    for stratum in summary["strata"]:
        assert (
            stratum["observed_low"] + stratum["observed_high"]
            == stratum["observed"]
        )
        assert (
            stratum["masked_low"] + stratum["masked_high"] == stratum["masked"]
        )
        assert stratum["masked_low_fraction"] == pytest.approx(
            stratum["masked_low"] / stratum["observed_low"]
        )
        assert stratum["masked_high_fraction"] == pytest.approx(
            stratum["masked_high"] / stratum["observed_high"]
        )
    assert sum(row["masked"] for row in summary["strata"]) == int(
        mask.to_numpy().sum()
    )
    assert summary["masked"] < sum(
        row["requested"] for row in summary["strata"]
    )


def test_stage_records_actual_mask_coordinates_and_separate_seeds():
    """Verify exported cell coordinates, role counts, and distinct mask and fit
    seeds.
    """
    data = regression_dataset(missing=True)

    def run(model_seed):
        return MissingValueImputer(
            data,
            mar_method="Median",
            mask_seed=92,
            global_seed=model_seed,
            sim_mask_ratio=0.15,
        ).transform_imputation()

    first, second = run(100), run(101)
    pd.testing.assert_frame_equal(
        first.audit.mask_entries, second.audit.mask_entries
    )
    info = first.audit.metrics["evaluation_mask"]
    assert info["strategy"] == "random" and info["seed"] == 92
    assert info["model_seed"] == 100
    assert second.audit.metrics["evaluation_mask"]["model_seed"] == 101
    cells = first.audit.mask_entries
    assert cells.status.eq("held_out").sum() == info["masked"]
    assert set(cells.loc[cells.status.eq("input_missing"), "sample"]) == {"S0"}
    candidate = first.audit.metrics["selection"]["candidate_results"][0]
    assert (
        candidate["masked_qc_count"] + candidate["masked_subject_count"]
        == info["masked"]
    )


def test_auto_and_reference_fit_share_one_mask(monkeypatch):
    """Use identical evaluation cells for the reference fit and every AUTO
    candidate.
    """
    engine = MissingValueImputer(
        regression_dataset(missing=True), sim_mask_ratio=0.15
    )
    seen = {}
    original = engine._evaluate_imputation_candidate

    def capture(*args, **kwargs):
        seen[kwargs["method"]] = engine._evaluation_mask.copy()
        return original(*args, **kwargs)

    monkeypatch.setattr(engine, "_evaluate_imputation_candidate", capture)
    result = engine.transform_imputation()
    assert result.audit.is_auto
    assessed = {
        method
        for method, (metrics, _, _) in result.audit.candidate_results.items()
        if metrics.get("status") != "not_assessed"
    }
    assert set(seen) == {"HalfGlobalMinReference", *assessed}
    reference = seen["HalfGlobalMinReference"]
    for candidate_mask in seen.values():
        pd.testing.assert_frame_equal(candidate_mask, reference)


def _mixed_routes(canonical):
    data = regression_dataset(missing=True)
    intensity = data.intensity.copy()
    intensity.loc["F1", "S1"] = np.nan
    metadata = data.feature_metadata.copy()
    metadata.loc["F0", "missingness_type"] = "MNAR"
    if canonical:
        metadata["imputation_route"] = metadata.pop("missingness_type").map(
            {"MAR": R_ROUTE, "MNAR": S_ROUTE}
        )
    return replace(data, intensity=intensity, feature_metadata=metadata)


def test_canonical_routes_equal_legacy_outputs_and_drive_real_routing(tmp_path):
    """Verify canonical route names produce the same processing decisions."""
    historical = MissingValueImputer(
        _mixed_routes(False),
        imputation_policy="legacy_routes",
        mar_method="Median",
        mnar_method="Global",
    ).transform_imputation()
    current = MissingValueImputer(
        _mixed_routes(True),
        imputation_policy="legacy_routes",
        r_route_method="Median",
        s_route_method="Global",
    ).transform_imputation()
    pd.testing.assert_frame_equal(
        historical.data.intensity, current.data.intensity
    )
    assert current.audit.metrics["feature_distribution"]["s_route_count"] == 1
    assert current.audit.metrics["selection"]["route"] == R_ROUTE
    assert (
        current.audit.r_route_feature_count
        == historical.audit.mar_feature_count
    )
    all_reconstruction = _mixed_routes(True)
    all_reconstruction.feature_metadata["imputation_route"] = R_ROUTE
    changed = MissingValueImputer(
        all_reconstruction,
        imputation_policy="legacy_routes",
        r_route_method="Median",
        s_route_method="Global",
    ).transform_imputation()
    assert (
        current.data.intensity.loc["F0", "S0"]
        != changed.data.intensity.loc["F0", "S0"]
    )
    for name, dataset in (
        ("legacy", _mixed_routes(False)),
        ("current", current.data),
    ):
        restored = read_metabo_dataset(
            write_metabo_dataset(dataset, tmp_path / name)
        )
        pd.testing.assert_frame_equal(
            restored.feature_metadata, dataset.feature_metadata
        )
        assert (
            routes_from_metadata(restored.feature_metadata).loc["F0"] == S_ROUTE
        )
    restored_audit = read_audit_payload(
        write_audit_payload(current.audit, tmp_path / "audit")
    )
    assert (
        restored_audit.r_route_feature_count
        == current.audit.r_route_feature_count
    )


def test_feature_filter_outputs_canonical_and_legacy_route_columns():
    """Export both canonical and compatibility route metadata columns."""
    result = FeatureMissingValueFilter(
        regression_dataset(missing=True)
    ).filter_features_by_missingness()
    metadata = result.data.feature_metadata
    assert "imputation_route" in metadata
    pd.testing.assert_series_equal(
        routes_from_metadata(metadata),
        metadata["imputation_route"],
    )
    assert (
        result.audit.feature_tracking["Stage1_Status"]
        .isin(
            [
                R_ROUTE,
                "S-route (Group)",
                "S-route (QC)",
                "S-route (Group & QC)",
                "INVALID",
            ]
        )
        .all()
    )
    assert result.audit.tables["idx_r_route"].equals(
        result.audit.tables["idx_mar"]
    )


@pytest.mark.parametrize("canonical", [False, True])
def test_quality_filter_uses_route_metadata_for_unchanged_exemption(canonical):
    """Use route metadata when preserving unchanged feature observations."""
    data = _quality_dataset()
    column = "imputation_route" if canonical else "missingness_type"
    labels = (
        [R_ROUTE, S_ROUTE, R_ROUTE] if canonical else ["MAR", "MNAR", "MAR"]
    )
    metadata = pd.DataFrame({column: labels}, index=data.feature_ids)
    result = FeatureQualityFilter(
        replace(data, feature_metadata=metadata),
        qc_rsd_tol=0.3,
    ).filter_features_by_quality()
    assert "f_unstable" in result.data.feature_ids
    assert (
        result.audit.feature_tracking.loc["f_unstable", "RSD_Check"]
        == "Exempted (S-route)"
    )


def test_fixed_method_evaluation_failure_does_not_discard_final_fit(
    monkeypatch,
):
    """Retain the fixed-method fit when its reconstruction evaluation fails."""
    engine = MissingValueImputer(
        regression_dataset(missing=True), mar_method="Median"
    )

    def fail(*args, **kwargs):
        raise FloatingPointError("diagnostic mask could not be evaluated")

    monkeypatch.setattr(engine, "_evaluate_imputation_candidate", fail)
    result = engine.run_imputation()
    assert np.isfinite(result.data.intensity.to_numpy()).all()
    candidates = engine.config["candidate_results"]
    record = next(iter(candidates.values()))
    assert record["status"] == "evaluation_failed"
    assert np.isnan(record["auto_score"])


@pytest.mark.parametrize("label", ["mar", "MNAR"])
def test_imputation_labels_and_metrics_reflect_execution(label):
    """Case-normalize labels and distinguish MNAR-only from MAR selection."""
    engine = MissingValueImputer(
        regression_dataset(missing=True, mechanism=label),
        mar_method="Median",
        imputation_policy="legacy_routes",
    )
    _ = engine.imputation_metrics
    result = engine.run_imputation()
    assert result.audit.metrics["imputation_status"] == "Completed"
    assert not result.data.intensity.isna().any().any()
    if label == "MNAR":
        assert result.audit.selected_method == "Not required"
        assert not result.audit.is_auto
        assert result.audit.candidate_results == {}


def test_unknown_missingness_fails_before_silent_incomplete_output():
    """Unknown mechanism labels cannot be silently ignored."""
    with pytest.raises(ValueError, match="missingness_type"):
        MissingValueImputer(regression_dataset(True, "typo")).run_imputation()


def test_skip_does_not_erase_imputation_request_parameters():
    """Skipped runs retain valid MNAR settings for the processor instance."""
    engine = MissingValueImputer(regression_dataset(), mnar_method="Row-wise")
    for _ in range(2):
        assert engine.run_imputation().audit.skipped
        assert engine.config["mnar_method"] == "Row-wise"
        assert engine.config["mnar_fraction"] == 0.5
