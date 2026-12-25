"""Keep explicit correction R routing and provenance independent of R installs.

The original numerical calls are separately tested in the optional reference
suite. These checks ensure normal configuration, typed stages, and reports do
not silently substitute native algorithms or expose ineffective parameters.
"""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from pimqc.constants import DEFAULT_RANDOM_SEED
from pimqc.processing.correction import SignalCorrector
from tests.correction_fixtures import full_fit_data as data
from tests.correction_fixtures import mixed_qc_dataset as _mixed_qc_dataset
from tests.datasets import correction_dataset as _supported_dataset
from tests.datasets import regression_dataset as _dataset
from tests.reference.contracts.auto_providers import _auto_providers


@pytest.mark.parametrize(
    "method,engine_name,options,stage",
    [
        ("WaveICA 2.0", "WaveICARCorrector", {}, "WaveICA corrected"),
        (
            "RUV-III",
            "RUVIIIRCorrector",
            {"ruv_control_features": ["F0", "F1"], "ruv_k": 1},
            "RUV corrected",
        ),
        (
            "RUV-III",
            "RUVIIIRCorrector",
            {"ruv_k": 1},
            "RUV corrected",
        ),
        (
            "SERRF",
            "SERRFRCorrector",
            {
                "serrf_r_source": "author.R",
                "serrf_n_tree": 200,
                "serrf_corr_features": 4,
                "serrf_source_mode": "original",
                "n_jobs": 2,
            },
            "SERRF corrected",
        ),
        ("QC-RSC", "QCRSCCorrector", {}, "QC-RSC corrected"),
    ],
)
def test_r_routing_uses_effective_provider_only(
    monkeypatch, method, engine_name, options, stage
):
    """R routing records actual parameters and never invokes native kernels."""
    from pimqc.processing.correction import analysis

    calls = {}

    class Provider:
        """Stand in for the verified original-R numerical boundary."""

        def __init__(self, **kwargs):
            calls["constructor"] = kwargs
            self.provenance = {
                "implementation": "r",
                "method": method,
                "parameters": {"actual_R_option": 7},
            }

        def fit_transform(self, frame, *args, **kwargs):
            """Return an unchanged complete matrix without OOF predictions."""
            if frame is None:
                frame = kwargs["intensity_df"]
            calls["fit"] = kwargs
            return {stage: (frame.copy(), None)}

    def native_failure(*args, **kwargs):
        """Fail immediately if a native candidate is constructed."""
        raise AssertionError("R request used a Python kernel")

    monkeypatch.setattr(analysis, engine_name, Provider)
    for native in ("WaveICA2Corrector", "RUVCorrector", "SERRFCorrector"):
        monkeypatch.setattr(analysis, native, native_failure)
    result = SignalCorrector(
        _supported_dataset(qc_count=5) if method == "QC-RSC" else _dataset(),
        base_est=method,
        implementation="r",
        **options,
    ).run_signal_correction()
    metrics = result.audit.metrics
    selection = metrics["selection"]
    assert selection["implementation"] == "r"
    assert selection["requested_method"] == method
    assert not selection["is_auto"]
    assert selection["selected_score"] is None
    assert selection["validation"]["status"] == "unavailable"
    # The shared fold request is recorded for every adapter, even when the
    # provider returns no OOF matrix.  OOF availability is reported separately
    # by ``status``/``evaluation_basis``.
    assert selection["validation"]["requested_folds"] == 5
    if method == "SERRF":
        assert calls["constructor"]["cv_folds"] == 5
        assert calls["constructor"]["n_estimators"] == 200
        assert calls["constructor"]["n_correlated_features"] == 4
        assert calls["constructor"]["source_mode"] == "original"
        assert calls["constructor"]["n_jobs"] == 2
        assert not selection["validation"]["eligible_for_auto"]
        assert selection["validation"]["evaluation_basis"] == "unavailable"
    assert metrics["overall_performance"]["median_qc_rsd_current_oof"] is None
    assert metrics["stages_executed"][0]["parameters"] == {"actual_R_option": 7}
    assert stage in result.data
    if method == "QC-RSC":
        assert "random_state" not in calls["constructor"]
    else:
        assert calls["constructor"]["random_state"] == DEFAULT_RANDOM_SEED


@pytest.mark.parametrize("method", ["SERRF", "RUV-III", "WaveICA 2.0"])
@pytest.mark.parametrize("flag", ["is_logged", "is_scaled"])
def test_r_correction_rejects_transformed_context(method, flag, monkeypatch):
    """R routes reject already transformed datasets before loading R."""
    data = _dataset()
    data = replace(data, context=replace(data.context, **{flag: True}))

    def no_r():
        """Reject scale errors before initializing the optional R runtime."""
        raise AssertionError("Transformed input must not initialize R")

    monkeypatch.setattr("pimqc.processing.r_backend._load_r", no_r)
    with pytest.raises(ValueError, match="unlogged, unscaled"):
        SignalCorrector(
            data, base_est=method, implementation="r"
        ).run_signal_correction()


@pytest.mark.parametrize(
    "method,options,message",
    [
        ("SERRF", {}, "serrf_r_source"),
        (
            "WaveICA 2.0",
            {"waveica_levels": 2},
            "Native Python options do not tune R",
        ),
    ],
)
def test_r_correction_rejects_missing_or_ineffective_options(
    method, options, message
):
    """Do not hide missing scientific choices or ignored native settings."""
    with pytest.raises(ValueError, match=message):
        SignalCorrector(
            _dataset(), base_est=method, implementation="r", **options
        ).run_signal_correction()


def test_r_options_follow_config_constructor_runtime_precedence(monkeypatch):
    """All added fields honor runtime > constructor > configuration."""
    from pimqc.processing.correction import analysis

    seen = {}

    class Provider:
        """Capture effective configuration without an R dependency."""

        def __init__(self, **kwargs):
            seen.update(kwargs)
            self.provenance = {"parameters": kwargs}

        def fit_transform(self, frame, order, blank_mask):
            """Return a full-fit stage for dispatcher-only checks."""
            return {"WaveICA corrected": (frame.copy(), None)}

    monkeypatch.setattr(analysis, "WaveICARCorrector", Provider)
    processor = SignalCorrector(
        _dataset(),
        pipeline_params={
            "SignalCorrector": {
                "base_est": "WaveICA 2.0",
                "implementation": "r",
                "waveica_alpha": 0.1,
            },
        },
        waveica_alpha=0.2,
    )
    processor.run_signal_correction(waveica_alpha=0.3)
    assert seen["alpha"] == 0.3


def test_r_auto_resolves_each_backend_and_preserves_repeat_intent(
    monkeypatch,
    tmp_path,
):
    """R replaces supported candidates, not the existing AUTO portfolio."""
    from pimqc.serialization import read_audit_payload, write_audit_payload

    calls = _auto_providers(monkeypatch)
    engine = SignalCorrector(
        _supported_dataset(),
        implementation="r",
        base_est="Auto",
        cv_folds=3,
        serrf_r_source="author.R",
        ruv_control_features=["F0", "F1"],
        ruv_k=2,
    )
    expected = {
        "SERRF": "r",
        "RUV-III": "r",
        "WaveICA 2.0": "r",
        # AUTO uses qcrlscR for ordinary QC-RLSC, the separate MetaNorm/
        # rLOESS reference route for MetaNorm-rLOESS, and the masscleaner
        # complete-subset adapter for QC-SVR.
        "QC-RLSC": "r",
        "QC-SVR": "r",
        "QC-RFSC": "r",
        "MetaNorm-tGAM": "r",
        "MetaNorm-rGAM": "r",
        "TIGER": "r",
        "Cubic spline correction": "r",
    }
    for _ in range(2):
        result = engine.run_signal_correction()
        selection = result.audit.metrics["selection"]
        assert selection["requested_implementation"] == "r"
        assert selection["implementation"] == "r"
        assert selection["candidate_implementations"] == expected
        assert not selection["failed_candidates"]
        assert {row["method"] for row in selection["skipped_candidates"]} == {
            "MetaNorm-rLOESS",
            "QC-RSC",
        }
        candidates = {
            row["method"]: row for row in selection["candidate_results"]
        }
        assert set(candidates) == set(expected)
        for method, backend in expected.items():
            assert candidates[method]["implementation"] == backend
            assert np.isfinite(candidates[method]["auto_score"])
            provenance = candidates[method]["implementation_provenance"]
            assert provenance
            if backend == "r":
                assert provenance[0]["implementation"] == "r"
            else:
                assert (
                    method == "QC-RUV" and "replicate_design" in provenance[0]
                )
        # Four QCs support Full fits but cannot retain four training QCs
        # after a holdout, so all
        # candidates share the unified Full-model fallback.  OOF is not a
        # primary evaluation basis.
        assert (
            candidates["SERRF"]["validation"]["evaluation_basis"]
            == "full_model"
        )
        assert candidates["SERRF"]["validation"][
            "effective_folds_by_batch"
        ] == [0]
        assert (
            candidates["RUV-III"]["validation"]["evaluation_basis"]
            == "full_model"
        )
        assert engine.config["implementation"] == "r"
        assert engine.config["base_est"].upper() == "AUTO"
    assert len(calls) == 2 * sum(
        backend == "r" for backend in expected.values()
    )
    assert calls[0][1]["cv_folds"] == 3
    restored = read_audit_payload(
        write_audit_payload(result.audit, tmp_path / "mixed-audit")
    )
    # Compare stable audit fields; unavailable OOF metrics remain NaN.
    restored_selection = restored.metrics["selection"]
    assert restored_selection["selected_method"] == selection["selected_method"]
    assert restored_selection["selection_mode"] == selection["selection_mode"]
    assert (
        restored_selection["candidate_implementations"]
        == selection["candidate_implementations"]
    )


def test_r_auto_uses_configured_candidate_pool(monkeypatch):
    """Evaluate only the correction methods selected in stage configuration."""
    _auto_providers(monkeypatch)
    engine = SignalCorrector(
        _supported_dataset(),
        pipeline_params={
            "SignalCorrector": {
                "implementation": "r",
                "base_est": "Auto",
                "auto_methods": ["QC-RLSC"],
            }
        },
        cv_folds=3,
    )

    selection = engine.run_signal_correction().audit.metrics["selection"]

    assert selection["candidate_implementations"] == {"QC-RLSC": "r"}
    assert [row["method"] for row in selection["candidate_results"]] == [
        "QC-RLSC"
    ]


def test_r_qcrsc_is_available_as_an_auto_candidate(monkeypatch):
    """Use the pmp R provider with eight QCs in the batch."""
    _auto_providers(monkeypatch)
    engine = SignalCorrector(
        _supported_dataset(qc_count=8),
        implementation="r",
        base_est="Auto",
        auto_methods=["QC-RSC"],
        cv_folds=3,
    )

    selection = engine.run_signal_correction().audit.metrics["selection"]

    assert selection["candidate_implementations"] == {"QC-RSC": "r"}
    assert selection["candidate_results"][0]["method"] == "QC-RSC"


def test_auto_skips_candidates_using_minimum_batch_qc_count(monkeypatch):
    """Skip only methods whose adapter minimum exceeds the least QC-rich
    Batch.
    """
    calls = _auto_providers(monkeypatch)
    first = _supported_dataset(qc_count=5)
    second = _supported_dataset(qc_count=3)
    second_values = second.intensity.copy()
    second_values.columns = [f"B2_{sample}" for sample in second_values.columns]
    second_metadata = second.sample_metadata.copy()
    second_metadata.index = second_values.columns
    second_metadata["Batch"] = "B2"
    combined = type(first).from_tables(
        pd.concat([first.intensity, second_values], axis=1),
        pd.concat([first.sample_metadata, second_metadata]),
        first.feature_metadata,
        schema=first.schema,
        context=first.context,
    )
    engine = SignalCorrector(
        combined,
        implementation="r",
        base_est="Auto",
        auto_methods=["QC-RLSC", "QC-RSC", "MetaNorm-rLOESS", "RUV-III"],
        serrf_r_source="author.R",
        ruv_control_features=["F0", "F1"],
        min_qc_for_correction=3,
        min_qc_for_oof=4,
        min_distinct_orders=3,
        cv_folds=3,
    )

    with pytest.warns(UserWarning, match="MetaNorm-rLOESS requires at least 6"):
        result = engine.run_signal_correction()

    selection = result.audit.metrics["selection"]
    assert selection["qc_counts_by_batch"] == [5, 3]
    assert selection["candidate_implementations"] == {"RUV-III": "r"}
    assert [row["method"] for row in selection["candidate_results"]] == [
        "RUV-III",
    ]
    assert [row["method"] for row in selection["skipped_candidates"]] == [
        "QC-RLSC",
        "QC-RSC",
        "MetaNorm-rLOESS",
    ]
    assert selection["skipped_candidates"] == [
        {
            "method": "QC-RLSC",
            "status": "skipped",
            "minimum_qc_required": 4,
            "minimum_batch_qc_count": 3,
            "qc_counts_by_batch": {"B1": 5, "B2": 3},
            "reason": (
                "requires at least 4 QC samples in every Batch, "
                "the least-supported Batch has 3"
            ),
        },
        {
            "method": "QC-RSC",
            "status": "skipped",
            "minimum_qc_required": 5,
            "minimum_batch_qc_count": 3,
            "qc_counts_by_batch": {"B1": 5, "B2": 3},
            "reason": (
                "requires at least 5 QC samples in every Batch, "
                "the least-supported Batch has 3"
            ),
        },
        {
            "method": "MetaNorm-rLOESS",
            "status": "skipped",
            "minimum_qc_required": 6,
            "minimum_batch_qc_count": 3,
            "qc_counts_by_batch": {"B1": 5, "B2": 3},
            "reason": (
                "requires at least 6 QC samples in every Batch, "
                "the least-supported Batch has 3"
            ),
        },
    ]
    assert {name for name, _ in calls} == {"RUV-III"}


def test_r_auto_isolates_missing_options_and_dependency_failures(monkeypatch):
    """Failure never replaces an R algorithm with its native namesake."""
    from pimqc.processing.correction import analysis

    calls = _auto_providers(monkeypatch)

    def unavailable(**kwargs):
        raise ImportError("WaveICA package is unavailable")

    monkeypatch.setattr(analysis, "WaveICARCorrector", unavailable)
    monkeypatch.setattr(analysis, "CubicSplineCorrector", unavailable)
    original_regressor = analysis.RegressionCorrector

    def regression(method, **kwargs):
        if method == "QC-RFSC":
            raise ImportError("statTarget is unavailable")
        return original_regressor(method, **kwargs)

    monkeypatch.setattr(analysis, "RegressionCorrector", regression)
    engine = SignalCorrector(
        _supported_dataset(), implementation="r", base_est="Auto", ruv_k=1
    )
    selection = engine.run_signal_correction().audit.metrics["selection"]
    assert selection["requested_implementation"] == "r"
    assert selection["implementation"] == "r"
    assert selection["implementation_provenance"]
    assert {row["method"] for row in selection["failed_candidates"]} == {
        "SERRF",
        "WaveICA 2.0",
        "QC-RFSC",
        "Cubic spline correction",
    }
    assert all(
        row["implementation"] == "r" for row in selection["failed_candidates"]
    )
    assert {name for name, _ in calls} == {
        "QC-RLSC",
        "QC-SVR",
        "MetaNorm-tGAM",
        "MetaNorm-rGAM",
        "TIGER",
        "RUV-III",
    }
    assert {row["method"] for row in selection["skipped_candidates"]} == {
        "MetaNorm-rLOESS",
        "QC-RSC",
    }
    assert engine.config["implementation"] == "r"


@pytest.mark.parametrize("serrf_oof", [False, "invalid"])
def test_r_serrf_cannot_replace_missing_oof_with_full_fit(
    monkeypatch,
    serrf_oof,
):
    """An excellent training fit is ineligible without held-out evidence."""
    _auto_providers(monkeypatch, serrf_oof=serrf_oof)
    result = SignalCorrector(
        _supported_dataset(8),
        implementation="r",
        base_est="Auto",
        cv_folds=3,
        serrf_r_source="author.R",
        ruv_control_features=["F0", "F1"],
    ).run_signal_correction()
    selection = result.audit.metrics["selection"]
    candidate = next(
        row
        for row in selection["candidate_results"]
        if row["method"] == "SERRF"
    )
    # Full success is retained, but unsupported OOF cannot enter OOF ranking.
    assert candidate["status"] == "ineligible"
    assert candidate["auto_score"] is None
    assert np.isfinite(candidate["final_rsd_full"])
    assert candidate["validation"]["evaluation_basis"] == "unavailable"
    assert not candidate["validation"]["eligible_for_auto"]
    assert candidate["selection_mode"] == "full_descriptive"
    assert selection["selected_method"]


def _serrf_candidate(monkeypatch, prediction):
    """Change only the simulated held-out SERRF predictions."""
    _auto_providers(monkeypatch, serrf_oof=prediction)
    result = SignalCorrector(
        _supported_dataset(8),
        implementation="r",
        base_est="Auto",
        cv_folds=3,
        serrf_r_source="author.R",
        ruv_control_features=["F0", "F1"],
    ).run_signal_correction()
    candidates = {
        row["method"]: row
        for row in result.audit.metrics["selection"]["candidate_results"]
    }
    return candidates["SERRF"]


def test_r_serrf_auto_reports_full_rsd_and_scores_heldout_qcs(monkeypatch):
    """Report Full RSD alongside the held-out gain and consistency scores."""
    serrf = _serrf_candidate(monkeypatch, "unchanged")
    assert serrf["final_rsd_full"] == pytest.approx(0)
    assert serrf["final_rsd_oof"] > 0
    gain = serrf["heldout_qc_gain"]
    assert gain["status"] == "available"
    assert gain["expected_unit_count"] == gain["scored_unit_count"] > 0
    assert gain["prediction_coverage"] == pytest.approx(1)
    assert gain["score"] == pytest.approx(0)
    assert serrf["heldout_qc_gain_score"] == pytest.approx(0)
    component = serrf["score_components"]["heldout_qc_gain"]
    assert component["contribution"] == pytest.approx(0)
    assert serrf["validation"]["eligible_for_auto"]
    assert np.isfinite(serrf["final_rsd_full"])
    assert serrf["eval_rsd"] == pytest.approx(serrf["final_rsd_full"])
    assert serrf["validation"]["evaluation_basis"] == "full_model"
    assert serrf["selection_mode"] == "oof_scored"
    assert serrf["oof_constraint"]["status"] == "available"
    assert np.isfinite(serrf["heldout_qc_gain_score"])
    assert set(serrf["score_weights"]) == {
        "qc_performance",
        "heldout_qc_gain",
        "oof_consistency",
        "sample_structure",
    }
    assert np.isfinite(serrf["auto_score"])


def test_serrf_score_delta_matches_weighted_holdout_gain(monkeypatch):
    """Isolate the benefit of improved predictions on the same held-out QCs."""
    baseline = _serrf_candidate(monkeypatch, "unchanged")
    improved = _serrf_candidate(monkeypatch, "improved")
    key = "heldout_qc_gain"
    gain = improved[key]
    assert gain["status"] == "available"
    assert gain["expected_unit_count"] == baseline[key]["expected_unit_count"]
    assert gain["scored_unit_count"] == gain["expected_unit_count"] > 0
    assert gain["prediction_coverage"] == pytest.approx(1)
    assert (
        improved["selection_mode"] == baseline["selection_mode"] == "oof_scored"
    )
    assert improved["final_rsd_full"] == pytest.approx(
        baseline["final_rsd_full"]
    )
    assert improved["score_weights"] == baseline["score_weights"]
    weight = improved["score_weights"][key]
    assert weight > 0
    for name in set(improved["score_weights"]) - {key}:
        before = baseline["score_components"][name]["contribution"]
        after = improved["score_components"][name]["contribution"]
        assert after == pytest.approx(before)
    delta = (
        improved["heldout_qc_gain_score"] - baseline["heldout_qc_gain_score"]
    )
    assert delta > 0
    assert improved["auto_score"] - baseline["auto_score"] == pytest.approx(
        weight * delta
    )


@pytest.mark.parametrize("method", ["QC-RUV", "Auto"])
def test_r_preference_uses_python_qc_ruv(method):
    """Dispatch QC-RUV to Python even when the requested backend is R."""

    controls = {"ruv_control_features": ["f0", "f1", "f2"], "ruv_k": 2}
    options = {"auto_methods": ["QC-RUV"]} if method == "Auto" else {}
    result = SignalCorrector(
        data(), base_est=method, implementation="r", **options, **controls
    ).run_signal_correction()
    selection = result.audit.metrics["selection"]
    assert selection["requested_implementation"] == "r"
    assert selection["candidate_implementations"] == {"QC-RUV": "python"}
    assert selection["implementation"] == "python"
    if method == "Auto":
        assert selection["candidate_results"][0]["rank"] == 1
    else:
        fit = SignalCorrector(
            data(), base_est=method, implementation="r", **controls
        ).fit_full()
        native = SignalCorrector(
            data(), base_est=method, implementation="python", **controls
        ).fit_full()
        assert (
            fit.implementation
            == fit.audit["effective_config"]["implementation"]
            == "python"
        )
        assert fit.audit["requested_implementation"] == "r"
        np.testing.assert_allclose(fit.frame, native.frame)


def test_three_qc_r_auto_preserves_reference_limits():
    """Reject a three-QC input for R candidates that require four QCs."""

    engine = SignalCorrector(
        _mixed_qc_dataset(),
        implementation="r",
        auto_methods=["QC-SVR", "SERRF"],
    )
    with pytest.warns(UserWarning, match="requires at least 4"):
        with pytest.raises(ValueError, match="No correction AUTO candidates"):
            engine.run_signal_correction()


def test_r_svr_rejects_sparse_native_override():
    """Reject a QC-SVR minimum below the R provider's training requirement."""
    from pimqc.config import validate_pipeline_params

    with pytest.raises(ValueError):
        validate_pipeline_params(
            {"SignalCorrector": {"implementation": "r", "svr_min_qc": 3}}
        )


def test_cubic_spline_routes_explicit_r_request():
    """Honor an explicit request for the notame spline adapter."""
    processor = SignalCorrector(
        _supported_dataset(8),
        base_est="Cubic spline correction",
        implementation="r",
    )
    assert processor._candidate_implementation("Cubic spline correction") == "r"


def test_ruv_replicate_column_must_exist():
    """Both implementations validate the same technical-repeat metadata."""
    with pytest.raises(
        ValueError, match="replicate column 'Repeat' is missing"
    ):
        SignalCorrector(
            _dataset(),
            base_est="RUV-III",
            ruv_replicate_column="Repeat",
            implementation="r",
        ).run_signal_correction()


def test_well_supported_auto_uses_reference_defaults():
    """Apply standard AUTO limits when a batch has sufficient QC support."""
    engine = SignalCorrector(_supported_dataset(6), implementation="r")
    assert engine.support_policy.min_qc_for_correction == 4
    assert engine._qc_fit_options["svr_min_qc"] == 4
    assert engine._qc_fit_options["rf_min_samples_split"] == 6
    assert engine._qc_fit_options["serrf_min_samples_split"] == 5
