"""Exercise complete delivery through the public imputation entry point."""

import numpy as np
import pandas as pd
import pytest

from pimqc import MissingValueImputer
from pimqc.core import MetaboDataset
from pimqc.pipeline import normalization_skip_reason
from pimqc.processing.imputation.masking import plan_reconstruction_mask


def _dataset():
    samples = [
        "s1",
        "s2",
        "s3",
        "s4",
        "s5",
        "s6",
        "empty",
        "q1",
        "q2",
        "q3",
        "blank",
    ]
    meta = pd.DataFrame(
        {
            "Sample Type": ["Sample"] * 7 + ["QC"] * 3 + ["Blank"],
            "Bio Group": ["A"] * 3 + ["B"] * 4 + ["QC"] * 3 + ["Blank"],
            "Batch": "B1",
            "Inject Order": range(1, len(samples) + 1),
            "QC Pool": [None] * 7 + ["standard"] * 2 + ["different", None],
        },
        index=samples,
    )
    raw = pd.DataFrame(
        [
            [10, 11, 12, 20, 21, 22, np.nan, 8, 9, 10, 0],
            [10, np.nan, np.nan, 25, 100, 1000, np.nan, 3, 4, 5, np.nan],
            [10, 11, 12, np.nan, np.nan, np.nan, np.nan, 3, 4, 5, 0],
            [10, 11, 12, 13, 14, 15, np.nan, np.nan, 30, 100, np.nan],
        ],
        columns=samples,
        index=["reference", "gap", "absent_group", "different_pool"],
    )
    return MetaboDataset.from_tables(raw, meta)


def test_complete_delivery_with_partial_primary_and_original_median(
    monkeypatch, tmp_path
):
    """Complete partial predictions using medians from the original
    observations.
    """
    data = _dataset()
    engine = MissingValueImputer(data, completion_qc_pool_column="QC Pool")
    cache = {
        "BPCA": ({"Auto_Score": 0.9}, np.array([]), np.array([])),
        "KNN": ({"Auto_Score": 0.8}, np.array([]), np.array([])),
    }

    def rank(*args, **kwargs):
        engine._ranked_imputation_methods = ["BPCA", "KNN"]
        return "BPCA", cache

    def fit(frame, method, seed):
        predicted = frame.copy()
        samples = frame.columns.get_level_values("Sample Name")
        if method == "BPCA":
            predicted.loc["gap", samples == "s2"] = np.log2(1.01)
        return predicted

    monkeypatch.setattr(engine, "_select_best_imputation_method", rank)
    monkeypatch.setattr(engine, "_run_mar_method", fit)
    result = engine.run_imputation(output_dir=tmp_path)
    analytical = result.data.intensity.drop(columns="blank")
    assert np.isfinite(analytical.to_numpy()).all()
    assert result.data.intensity.at["gap", "s2"] == pytest.approx(0.01)
    row = data.intensity.loc["gap", ["s1", "s4", "s5", "s6"]]
    assert result.data.intensity.at["gap", "s3"] == row.median()
    assert set(result.data.feature_ids) == {"reference", "gap"}
    assert "empty" not in result.data.sample_metadata.index
    assert pd.isna(result.data.intensity.at["gap", "blank"])
    assert result.data.intensity.at["reference", "blank"] == 0
    entries = result.audit.route_entries.set_index(["feature", "sample"])
    assert entries.at[("gap", "s3"), "fallback_donor_count"] == 4
    assert entries.at[("gap", "s3"), "delivery_method"] == "Observed median"
    assert entries.at[("different_pool", "q1"), "fallback_donor_count"] == 1
    assert (
        entries.at[("absent_group", "s4"), "delivery_action"]
        == "excluded_feature"
    )
    assert (
        entries.at[("reference", "empty"), "delivery_action"]
        == "excluded_sample"
    )
    assert (
        result.audit.metrics["missingness_routing"]["retained_target_na_count"]
        == 0
    )
    assert normalization_skip_reason(result) is None
    assert (tmp_path / "Imputation_Excluded_Features.csv").is_file()
    assert (tmp_path / "Imputation_Excluded_Samples.csv").is_file()
    reference = data.intensity.loc[
        result.data.feature_ids, result.data.intensity.columns
    ]
    pd.testing.assert_frame_equal(
        result.data.intensity.where(reference.notna()),
        reference,
        check_dtype=False,
    )


def test_documented_upper_bound_can_resolve_absent_group():
    """Allow documented censoring bounds to resolve a group without
    observations.
    """
    body = _dataset()
    result = MissingValueImputer(
        body,
        r_route_method="KNN",
        censoring_evidence=[
            {
                "feature": "absent_group",
                "role": "Subject",
                "batch": "B1",
                "source": "independent calibration",
                "upper_bound": 0.5,
            }
        ],
    ).run_imputation()
    assert (
        result.data.intensity.loc["absent_group", ["s4", "s5", "s6"]]
        .eq(0.25)
        .all()
    )
    entries = result.audit.route_entries
    selected = entries["feature"].eq("absent_group") & entries["sample"].eq(
        "s4"
    )
    assert (
        entries.loc[selected, "delivery_reason"].item()
        == "independent_censoring_upper_bound"
    )


@pytest.mark.parametrize(
    ("pool", "expected"),
    [("QC Pool", 30.0), (None, np.sqrt(31.0 * 101.0) - 1.0)],
)
def test_primary_median_delivers_one_or_two_qc_donors_without_fallback(
    pool, expected
):
    """Use available QC donors directly when Median is the primary method."""
    data = _dataset()
    result = MissingValueImputer(
        data,
        r_route_method="Median",
        completion_qc_pool_column=pool,
        completion_min_observed=5,
    ).run_imputation()
    assert result.data.intensity.at["different_pool", "q1"] == pytest.approx(
        expected
    )
    entry = result.audit.route_entries.set_index(["feature", "sample"])
    assert entry.at[("different_pool", "q1"), "delivery_action"] == "primary"


def test_support_aware_mask_preserves_references_and_sparse_groups():
    """Keep necessary reference observations in the training portion of a
    mask.
    """
    rng = np.random.default_rng(12)
    frame = pd.DataFrame(rng.uniform(size=(8, 12)))
    frame.iloc[5, 2:6] = np.nan
    frame.iloc[6, 6:12] = np.nan
    frame.iloc[7, 0] = np.nan
    groups = np.repeat(["A", "B"], 6)
    mask, audit = plan_reconstruction_mask(
        frame,
        np.repeat("B1", 12),
        np.repeat("Subject", 12),
        0.75,
        20,
        "support_aware_random",
        subject_groups=groups,
        min_train_observed=3,
        min_complete_references=3,
    )
    training = frame.mask(mask)
    assert training.notna().all(axis=1).sum() >= 3
    assert not mask.loc[5, :5].any()
    assert not (mask & frame.isna()).any().any()
    assert (
        training.iloc[:, :6].count(axis=1)
        >= frame.iloc[:, :6].count(axis=1).clip(upper=3)
    ).all()
    assert (
        training.iloc[:, 6:].count(axis=1)
        >= frame.iloc[:, 6:].count(axis=1).clip(upper=3)
    ).all()
    assert audit["realized_fraction"] < audit["requested_fraction"]
    assert audit["strata"][0]["protected_complete_references"] == 3


def test_lls_missing_holdout_is_scored_after_training_only_backup(monkeypatch):
    """Evaluate unresolved LLS predictions after a training-only replacement."""
    engine = MissingValueImputer(_dataset())
    frame = engine.frame.loc[
        :, engine.frame.columns.get_level_values("Sample Type") == "Sample"
    ]
    train = np.log2(frame + 1)
    mask = pd.DataFrame(False, index=train.index, columns=train.columns)
    mask.loc[
        "reference",
        train.columns.get_level_values("Sample Name").isin(["s1", "s2"]),
    ] = True
    engine._evaluation_mask = mask
    monkeypatch.setattr(
        engine, "_run_mar_method", lambda data, method, seed: data.copy()
    )
    captured = {}
    from pimqc.statistics import sample_structure

    original = sample_structure.calc_sample_structure_diagnostics

    def capture_diagnostics(*args, **kwargs):
        captured.update(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(
        sample_structure,
        "calc_sample_structure_diagnostics",
        capture_diagnostics,
    )
    metrics, truth, pred = engine._evaluate_imputation_candidate(
        train, train.index, train.columns, "LLS"
    )
    saved = metrics["holdout_sample_structure"]
    expected_structure = sample_structure.calc_sample_structure_preservation(
        **captured
    )
    assert saved["metrics"] == expected_structure
    assert metrics["Sample_Structure_Score"] == pytest.approx(
        expected_structure["sample_structure_composite_preservation"]
    )
    assert (
        saved["samples"].shape[0] == 6
    )  # The wholly empty Sample has no geometry.
    # The s1/s2 observations were withheld. The four remaining raw donors are
    # 12, 20, 21, 22.
    expected = np.log2(20.5 + 1)
    np.testing.assert_allclose(pred, [expected, expected])
    assert metrics["NRMSE_Total"] == pytest.approx(
        np.mean((pred - truth) ** 2) ** 0.5 / np.ptp(truth)
    )
    assert metrics["numerical_domain"]["fallback_count"] == 2
    assert metrics["numerical_domain"]["native_count"] == 0
    assert list(metrics["prediction_source"]) == ["fallback", "fallback"]


def test_failed_auto_evaluation_clears_transient_delivery_plan(monkeypatch):
    """Clear candidate delivery state before reusing an imputer instance."""
    data = _dataset()
    engine = MissingValueImputer(data, mar_method="Auto", sim_mask_ratio=0.05)
    original_run = engine._run_mar_method

    def fail_auto_evaluation(training, method, seed):
        raise ValueError("synthetic candidate contract failure")

    monkeypatch.setattr(engine, "_run_mar_method", fail_auto_evaluation)
    with pytest.raises(
        ValueError, match="synthetic candidate contract failure"
    ):
        engine.transform_imputation()
    assert engine._masked_delivery_plan is None
    assert engine._evaluation_mask is None

    monkeypatch.setattr(engine, "_run_mar_method", original_run)
    engine.config["mar_method"] = "Median"
    engine.config["sim_mask_ratio"] = 0.60
    reused = engine.transform_imputation()

    fresh = MissingValueImputer(data, mar_method="Median", sim_mask_ratio=0.60)
    fresh_result = fresh.transform_imputation()
    reused_domain = reused.audit.candidate_results["Median"][0][
        "numerical_domain"
    ]
    fresh_domain = fresh_result.audit.candidate_results["Median"][0][
        "numerical_domain"
    ]
    assert reused_domain == fresh_domain


def test_original_gap_can_remove_a_valid_prediction_from_evaluation(
    monkeypatch,
):
    """Exclude held-out predictions that would be removed at final delivery."""
    data = _dataset()
    engine = MissingValueImputer(data, completion_qc_pool_column="QC Pool")
    frame = engine.frame.drop(columns=engine.blank_data.columns)
    logged = np.log2(frame + 1)
    sample = frame.columns.get_level_values("Sample Name")
    held = pd.DataFrame(False, index=frame.index, columns=frame.columns)
    held.loc["reference", sample.isin(["s1", "s2"])] = True
    held.loc["different_pool", sample == "q3"] = True
    engine._evaluation_mask = held

    def failed_fit(training, method, seed):
        assert training.where(held).isna().all().all()
        raise FloatingPointError("singular fit")

    monkeypatch.setattr(engine, "_run_mar_method", failed_fit)
    metrics, truth, predicted = engine._evaluate_imputation_candidate(
        logged, logged.index, logged.columns, "LLS"
    )
    assert metrics["status"] == "unsupported_holdout"
    assert list(metrics["prediction_source"]) == [
        "fallback",
        "fallback",
        "unresolved",
    ]
    assert metrics["numerical_domain"]["excluded_samples"] == 1
    assert metrics["numerical_domain"]["excluded_features"] >= 1
    assert np.isnan(metrics["NRMSE_Total"]) and np.isnan(predicted[-1])
    assert np.isfinite(truth).all() and np.isfinite(predicted[:2]).all()
    assert np.isnan(metrics["Retained_NRMSE"])
