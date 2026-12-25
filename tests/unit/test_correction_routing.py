"""Check native correction routing and the public method registry."""

import numpy as np
import pytest

from pimqc.processing.correction import SignalCorrector
from tests.correction_checks import (
    check_metanorm_route as _check_metanorm_route,
)
from tests.datasets import correction_dataset as _supported_dataset
from tests.datasets import regression_dataset as _dataset


def test_explicit_ruv_controls_reject_unrelated_native_method():
    """Reject RUV-specific controls for unrelated native correction methods."""
    with pytest.raises(ValueError, match="require method='RUV-III'"):
        SignalCorrector(
            _dataset(), base_est="WaveICA 2.0", ruv_control_features=["F0"]
        ).run_signal_correction()


def test_native_serrf_records_real_fold_and_fallback_diagnostics(tmp_path):
    """Small-QC degradation remains explicit in the serialized stage audit."""
    from pimqc.serialization import read_audit_payload, write_audit_payload

    result = SignalCorrector(
        _dataset(),
        base_est="SERRF",
        serrf_n_tree=10,
        serrf_corr_features=2,
        cv_folds=3,
        n_jobs=1,
    ).run_signal_correction()
    selection = result.audit.metrics["selection"]
    diagnostics = selection["native_diagnostics"]
    assert diagnostics["effective_folds_by_batch"] == {"B1": 0}
    assert selection["validation"]["effective_folds_by_batch"] == [0]
    assert "transductive" in selection["validation"]["scope"]
    # Full lacks four original QCs; OOF is disabled by the common fallback.
    assert (
        diagnostics["fit_counts"]["full"]["unsupported_feature_batch_fits"] > 0
    )
    path = write_audit_payload(result.audit, tmp_path / "serrf-audit")
    restored = read_audit_payload(path)
    assert restored.metrics["selection"]["native_diagnostics"] == diagnostics


@pytest.mark.parametrize("mode", ["batch", "statTarget-global"])
def test_python_auto_competes_with_batch_rfsc_only(mode):
    """Keep the global RFSC variant out of the default native AUTO pool."""
    from pimqc.statistics import reweight_scorecard

    result = SignalCorrector(
        _supported_dataset(qc_count=8),
        base_est="Auto",
        rfsc_mode=mode,
        rf_n_tree=12,
        serrf_n_tree=12,
        cv_folds=3,
        n_jobs=1,
    ).run_signal_correction()
    selection = result.audit.metrics["selection"]
    assert ("QC-RFSC" in selection["candidate_implementations"]) == (
        mode == "batch"
    )
    if mode == "batch":
        evaluated = list(selection["candidate_implementations"])
        start = evaluated.index("MetaNorm-rLOESS")
        assert evaluated[start : start + 3] == [
            "MetaNorm-rLOESS",
            "MetaNorm-rGAM",
            "MetaNorm-tGAM",
        ]
        ranked = reweight_scorecard(selection["scorecard"])
        for method in (
            "MetaNorm-rGAM",
            "MetaNorm-tGAM",
            "TIGER",
            "Cubic spline correction",
        ):
            candidate = result.audit.candidate_results[method]
            assert candidate["implementation"] == "python"
            assert candidate["selection_mode"] == "oof_scored"
            assert candidate["oof_constraint"]["status"] == "available"
            assert candidate["validation"]["eligible_for_auto"]
            assert method in ranked["ranking"]
            score = next(
                row["score"]
                for row in ranked["candidates"]
                if row["method"] == method
            )
            assert score == pytest.approx(candidate["auto_score"])
        candidate = next(
            row
            for row in selection["candidate_results"]
            if row["method"] == "QC-RFSC"
        )
        assert candidate["implementation"] == "python"
        assert candidate["validation"]["eligible_for_auto"]
        # Three requested folds cannot each hold out three of the eight QCs.
        assert candidate["validation"]["effective_folds_by_batch"] == [2]
        assert np.isfinite(candidate["auto_score"])


def test_global_rfsc_only_competes_in_full_fallback():
    """Allow a Full-only provider when the input cannot support shared OOF."""
    result = SignalCorrector(
        _supported_dataset(qc_count=5),
        base_est="Auto",
        auto_methods=["QC-RFSC"],
        rfsc_mode="statTarget-global",
        rf_n_tree=12,
        cv_folds=3,
        n_jobs=1,
    ).run_signal_correction()

    selection = result.audit.metrics["selection"]
    assert selection["selection_mode"] == "full_fallback"
    assert selection["candidate_implementations"] == {"QC-RFSC": "python"}
    assert [row["method"] for row in selection["candidate_results"]] == [
        "QC-RFSC"
    ]


def test_global_rfsc_cannot_replace_heldout_evidence_with_full():
    """Reject the Full-only candidate when the input supports OOF scoring."""
    engine = SignalCorrector(
        _supported_dataset(8),
        base_est="Auto",
        auto_methods=["QC-RFSC"],
        rfsc_mode="statTarget-global",
        rf_n_tree=12,
        cv_folds=3,
        n_jobs=1,
    )
    with pytest.raises(ValueError, match="QC-RFSC has no usable held-out QC"):
        engine.run_signal_correction()


def test_registry_has_distinct_metanorm_and_qc_rlsc_methods():
    """Retired robust labels cannot resolve to either current method."""
    from pimqc.processing.correction.methods import CORRECTION_METHODS

    metanorm = CORRECTION_METHODS.resolve("MetaNorm-rLOESS")
    rlsc = CORRECTION_METHODS.resolve("QC-RLSC")
    assert metanorm.key == "MetaNorm-rLOESS"
    assert rlsc.key == "QC-RLSC"
    assert metanorm.handler_name != rlsc.handler_name
    for retired in (
        "robust QC-RLSC",
        "QC-RLSC (robust)",
        "RobustRLSCCorrector",
    ):
        with pytest.raises(ValueError, match="Unsupported processing method"):
            CORRECTION_METHODS.resolve(retired)


def test_retired_robust_configuration_is_not_a_public_parameter():
    """Callers must select the actual method instead of a compatibility flag."""
    import inspect

    from pimqc.processing.correction import rloess

    assert "rlsc_robust" not in inspect.signature(SignalCorrector).parameters
    assert not hasattr(rloess, "RobustRLSCCorrector")


def test_ruv_replicate_column_must_exist():
    """Both implementations validate the same technical-repeat metadata."""
    with pytest.raises(
        ValueError, match="replicate column 'Repeat' is missing"
    ):
        SignalCorrector(
            _dataset(),
            base_est="RUV-III",
            ruv_replicate_column="Repeat",
            implementation="python",
        ).run_signal_correction()


def test_metanorm_uses_distinct_provider_instead_of_qc_rlsc(monkeypatch):
    """Return the native MetaNorm provider's held-out output."""
    _check_metanorm_route(
        monkeypatch,
        "python",
        "NativeMetaNormRLOESSCorrector",
        with_oof=True,
    )


def test_auto_correction_retains_failures_and_auto_request(monkeypatch):
    """An inapplicable AUTO candidate cannot abort other viable candidates."""

    pool = ["QC-SVR", "QC-RLSC", "QC-RSC", "SERRF"]
    engine = SignalCorrector(
        _supported_dataset(8), base_est="Auto", auto_methods=pool, n_jobs=1
    )
    original = engine._evaluate_correction_candidates

    def evaluate(methods_to_run, **kwargs):
        candidate = methods_to_run[0]
        if candidate == "QC-SVR":
            return original(methods_to_run, **kwargs)
        raise ValueError("Unavailable test candidate")

    monkeypatch.setattr(engine, "_evaluate_correction_candidates", evaluate)
    for _ in range(2):
        result = engine.run_signal_correction()
        selection = result.audit.metrics["selection"]
        assert selection["is_auto"]
        assert selection["selected_method"] == "QC-SVR"
        failures = {"QC-RLSC", "SERRF"}
        skipped = {"QC-RSC"}
        assert {
            row["method"] for row in selection["failed_candidates"]
        } == failures
        assert {
            row["method"] for row in selection["skipped_candidates"]
        } == skipped
        from pimqc.statistics import analyze_weight_sensitivity

        scan = analyze_weight_sensitivity(selection["scorecard"], step=0.5)
        excluded = [
            row for row in scan["candidate_summary"] if not row["eligible"]
        ]
        assert {row["method"] for row in excluded} == failures
        assert all(row["configured_rank"] is None for row in excluded)
        assert all(
            "Unavailable test candidate" in row["ineligibility_reason"]
            for row in excluded
            if row["method"] in failures
        )
        assert engine.config["base_est"].upper() == "AUTO"
