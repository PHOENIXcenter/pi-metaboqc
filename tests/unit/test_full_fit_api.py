"""Explicit Full fitting shares kernels without hidden validation work."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pimqc import (
    DataNormalizer,
    MissingValueImputer,
    SignalCorrector,
)
from tests.correction_fixtures import full_fit_data as data


def test_full_correction_does_not_score_or_refit(monkeypatch):
    """Compare a single Full correction fit with the regular stage output."""
    dataset = data()
    engine = SignalCorrector(dataset, base_est="QC-RLSC", n_jobs=1, cv_folds=3)

    def forbidden(*a, **kw):
        raise AssertionError("Quality evaluation must not run")

    monkeypatch.setattr(engine, "calculate_median_qc_rsd", forbidden)
    result = engine.fit_full()
    native = result.audit["native_diagnostics"]["execution"]
    assert native["folds"] == []
    assert result.seconds > 0
    assert result.frame.shape == dataset.intensity.shape
    regular = SignalCorrector(
        dataset.copy(), base_est="QC-RLSC", n_jobs=1, cv_folds=3
    ).run_signal_correction()
    expected = list(regular.data.values())[-1].annotated_frame()
    np.testing.assert_allclose(result.frame, expected, equal_nan=True)


def test_final_imputation_omits_mask_and_preserves_observations(monkeypatch):
    """Preserve observed intensities and omit masking during final
    imputation.
    """
    dataset = data()
    dataset.intensity.iloc[0, 2] = np.nan
    engine = MissingValueImputer(
        dataset,
        r_route_method="RF",
        rf_n_estimators=5,
        rf_max_iter=2,
        rf_n_jobs=2,
    )

    def forbidden(*a, **kw):
        raise AssertionError("Mask/quality evaluation must not run")

    monkeypatch.setattr(engine, "_evaluate_imputation_candidate", forbidden)
    monkeypatch.setattr(engine, "calc_imp_quality_metrics", forbidden)
    result = engine.fit_full()
    original = dataset.annotated_frame()
    keep = original.notna()
    np.testing.assert_array_equal(
        result.frame.to_numpy()[keep], original.to_numpy()[keep]
    )
    assert np.isfinite(result.frame.to_numpy()).all()
    assert result.audit["stage_audit"].mask_entries.empty
    assert result.audit["effective_config"]["rf_n_jobs"] == 2
    assert all(x["n_jobs"] == 2 for x in result.audit["rf_fits"])
    assert all(x["phase"] == "final_mar" for x in result.audit["rf_fits"])


def test_full_normalization_matches_transform():
    """Match the fixed normalization transform through the Full entry point."""
    dataset = data(n_features=50)
    result = DataNormalizer(dataset, norm_method="VSN").fit_full()
    expected = DataNormalizer(
        dataset.copy(), norm_method="VSN"
    ).apply_normalization()
    np.testing.assert_array_equal(result.frame, expected)
    assert result.seconds > 0


@pytest.mark.parametrize(
    "cls", [SignalCorrector, MissingValueImputer, DataNormalizer]
)
def test_full_rejects_auto(cls):
    """Reject automatic selection when a single method must be fitted."""
    kwargs = {
        SignalCorrector: {"base_est": "AUTO"},
        MissingValueImputer: {"r_route_method": "AUTO"},
        DataNormalizer: {"norm_method": "AUTO"},
    }[cls]
    with pytest.raises(ValueError, match="explicit"):
        cls(data(), **kwargs).fit_full()


@pytest.mark.parametrize(
    "method",
    [
        "QC-RLSC",
        "QC-SVR",
        "MetaNorm-rLOESS",
        "QC-RFSC",
        "RUV-III",
        "WaveICA 2.0",
        "SERRF",
    ],
)
def test_python_full_methods_have_no_oof(method):
    """Check that native Full fits omit held-out evaluation."""
    dataset = data()
    engine = SignalCorrector(
        dataset,
        base_est=method,
        n_jobs=1,
        rf_n_tree=5,
        serrf_n_tree=5,
        serrf_corr_features=2,
        ruv_k=1,
        ruv_control_features=["f0", "f1", "f2"]
        if method == "RUV-III"
        else None,
        waveica_components=2,
        waveica_max_iter=50,
    )
    result = engine.fit_full()
    assert result.frame.shape == dataset.intensity.shape
    assert result.seconds > 0
    assert result.implementation == "python"
    assert result.audit["timing_scope"].endswith("no OOF/scoring")


@pytest.mark.parametrize(
    "eligible,values,no_forest,status,applied,coverage",
    [
        (False, [2.0, 3.0, 4.0], False, "unavailable", 0, None),
        (True, [np.nan, np.nan, np.nan], False, "failed", 0, 0.0),
        (True, [2.0, np.nan, 4.0], False, "partial", 2, 2 / 3),
        (True, [2.0, 3.0, 4.0], False, "ok", 3, 1.0),
        (True, [2.0, 3.0, 4.0], True, "failed", 0, 0.0),
    ],
)
def test_full_delivery_classifies_supported_observations(
    eligible,
    values,
    no_forest,
    status,
    applied,
    coverage,
):
    """Measure delivery while excluding unsupported and unfitted blocks."""
    from pimqc.processing.correction.full_blocks import summarize_full_blocks

    raw = pd.DataFrame(
        [[2.0, 3.0, 4.0, 10.0]], index=["f"], columns=list("abcd")
    )
    corrected = pd.DataFrame(
        [[*values, np.nan]], index=raw.index, columns=raw.columns
    )
    diagnostics = (
        {"full_no_forest_blocks": [{"feature": "f", "batch": "B"}]}
        if no_forest
        else {}
    )
    result = summarize_full_blocks(
        raw,
        corrected,
        np.array(["B"] * 4),
        np.array([False] * 3 + [True]),
        pd.DataFrame({"B": [eligible]}, index=raw.index),
        method="RUV-III",
        implementation="python",
        diagnostics=diagnostics,
        fit_scope="joint",
    )
    assert result["status"] == status
    assert result["applied_observed_cells"] == applied
    assert result["observed_coverage"] == coverage
    assert result["eligible_observed_cells"] == (3 if eligible else 0)
    assert result["by_batch"][0]["no_model_blocks"] == int(no_forest)
    assert result["by_batch"][0]["partial_output_blocks"] == int(
        status == "partial"
    )


@pytest.mark.parametrize("partial", [False, True])
def test_full_api_exposes_lost_delivery(monkeypatch, partial):
    """Raise for zero delivery and preserve partial delivery diagnostics."""
    dataset = data(n_features=2)
    engine = SignalCorrector(dataset, base_est="QC-RLSC", n_jobs=1)

    def damaged_fit(self, *args, **kwargs):
        output = self.frame.copy()
        output.iloc[:, :] = np.nan
        if partial:
            output.iloc[0, 0] = self.frame.iloc[0, 0]
        return {"QC-RLSC": (output, None)}, SimpleNamespace(diagnostics={}), 0.0

    monkeypatch.setattr(
        SignalCorrector, "_fit_correction_candidate", damaged_fit
    )
    if not partial:
        with pytest.raises(
            ValueError, match="delivered no supported observations"
        ):
            engine.fit_full()
        return
    result = engine.fit_full()
    assert result.audit["full_blocks"]["status"] == "partial"
    assert result.audit["full_blocks"]["applied_observed_cells"] == 1
    execution = result.audit["native_diagnostics"]["execution"]
    assert execution["full_status"] == "partial"
    assert execution["full_observed_coverage"] == pytest.approx(
        1 / dataset.intensity.size
    )
