"""Shared imputation assertions for independently runnable providers."""

import numpy as np
import pandas as pd
import pytest

from pimqc import MissingValueImputer
from tests.datasets import imputation_dataset as _dataset
from tests.datasets import regression_dataset


def check_degenerate_tail(bound, provider):
    """Check QRILC delivery with and without a documented upper bound."""
    original = _dataset(False)
    raw = original.intensity.apply(lambda row: row.fillna(row.mean()), axis=1)
    qc = ["S0", "S1", "S2", "S3"]
    raw.loc[:, qc] = 7.0  # Precisely log2(1 + 7) == 3, a degenerate tail.
    raw.at["F0", "S0"] = np.nan
    data = original.with_intensity(raw)
    evidence = {
        "feature": "F0",
        "role": "QC",
        "batch": "B1",
        "source": "spiked dilution series",
    }
    if bound is not None:
        evidence["upper_bound"] = bound
    result = MissingValueImputer(
        data,
        r_route_method="BPCA",
        s_route_method="QRILC",
        implementation=provider,
        censoring_evidence=[evidence],
        global_seed=123,
    ).run_imputation()
    entries = result.audit.route_entries.set_index(["feature", "sample"])
    if bound is None:
        assert entries.at[("F0", "S0"), "delivery_action"] == "excluded_feature"
        assert "F0" not in result.data.intensity.index
    else:
        assert (
            entries.at[("F0", "S0"), "delivery_method"]
            == "Half documented upper bound"
        )
        assert result.data.intensity.at["F0", "S0"] == bound / 2
    assert any(
        record.get("method") == "QRILC"
        and record.get("target_count") == 1
        and record.get("predicted_count") == 0
        for record in result.audit.metrics["numerical_domain"]
    )


def check_empty_sample(provider):
    """Exclude unobserved sample columns from the BPCA fit."""
    data = _dataset(False)
    engine = MissingValueImputer(
        data, implementation=provider, r_route_method="BPCA"
    )
    frame = np.log2(1.0 + engine.frame)
    frame.iloc[:, 0] = np.nan
    frame.iloc[0, 1] = np.nan
    engine._implementation_provenance = []
    engine._imputation_phase = "final_mar"
    engine._block_fit_failures = []
    fitted = engine._run_mar_method(frame, "BPCA", 123)
    trimmed = engine._run_mar_method(frame.iloc[:, 1:], "BPCA", 123)
    assert fitted.iloc[:, 0].isna().all()
    assert np.isfinite(fitted.iat[0, 1])
    pd.testing.assert_frame_equal(fitted.iloc[:, 1:], trimmed)


def check_qrilc_routing(implementation, monkeypatch, patch_kernel):
    """Both providers get full observations and preserve MAR routing."""
    data = regression_dataset(missing=True)
    intensity = data.intensity.copy()
    intensity.loc["F0", "S1"] = np.nan
    intensity.loc["F1", "S2"] = np.nan
    features = data.feature_metadata.copy()
    features.loc["F0", "missingness_type"] = "MNAR"
    features["correction_missing_samples"] = [()] * len(features)
    features.at["F0", "correction_missing_samples"] = ("S1",)
    data = data.with_intensity(intensity, feature_metadata=features)
    engine = MissingValueImputer(
        data,
        mar_method="BPCA",
        implementation=implementation,
        imputation_policy="legacy_routes",
    )
    _skip_evaluation(engine, monkeypatch)
    expected = np.log1p(engine.frame) / np.log(2)
    calls = []

    def qrilc(frame, **kwargs):
        pd.testing.assert_frame_equal(frame, expected)
        calls.append(frame.copy())
        # Propose fills for every gap: only true MNAR gaps may commit.
        return frame.fillna(1.0)

    patch_kernel(engine, qrilc)

    def reconstruct(frame, method, seed):
        pd.testing.assert_frame_equal(frame, expected.loc[frame.index])
        return frame.fillna(2.0)

    monkeypatch.setattr(engine, "_run_mar_method", reconstruct)
    result = engine.transform_imputation()
    assert len(calls) == 1
    assert result.data.intensity.loc["F0", "S0"] == pytest.approx(1.0)
    assert result.data.intensity.loc["F0", "S1"] == pytest.approx(3.0)
    assert result.data.intensity.loc["F1", "S2"] == pytest.approx(3.0)
    observed = intensity.notna().to_numpy()
    np.testing.assert_array_equal(
        result.data.intensity.to_numpy()[observed],
        intensity.to_numpy()[observed],
    )


def _skip_evaluation(engine, monkeypatch):
    """Bypass candidate scoring to isolate the imputation route."""
    monkeypatch.setattr(
        engine,
        "_evaluate_imputation_candidate",
        lambda *args, **kwargs: ({}, np.array([]), np.array([])),
    )
