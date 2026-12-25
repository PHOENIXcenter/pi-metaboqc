"""Check explicit MetaNorm-rLOESS routing and provenance."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from pimqc.processing.correction import SignalCorrector
from pimqc.processing.correction.metanorm import MetanormRLOESSCorrector
from tests.correction_checks import (
    check_metanorm_route as _check_metanorm_route,
)
from tests.correction_fixtures import metanorm_rloess_input as _fixture


def _frame() -> pd.DataFrame:
    """Return an indexed, strictly positive feature-by-sample matrix."""
    return pd.DataFrame(
        [np.linspace(10.0, 20.0, 8), np.linspace(20.0, 10.0, 8)],
        index=["F1", "F2"],
        columns=[f"S{i}" for i in range(8)],
    )


def test_metanorm_rejects_nonpositive_values_before_r(monkeypatch) -> None:
    """The adapter must not invent a pseudocount or silently transform data."""
    called = False

    def fail(*args, **kwargs):
        """Reject any unexpected runtime call."""
        nonlocal called
        called = True
        raise AssertionError("R should not be initialized")

    monkeypatch.setattr(
        "pimqc.processing.correction.metanorm.run_r_function", fail
    )
    frame = _frame()
    frame.iloc[0, 0] = 0.0
    with pytest.raises(ValueError, match="positive raw intensities"):
        MetanormRLOESSCorrector(random_state=1).fit_transform(
            frame,
            np.array(["B1"] * 8),
            np.array([True] * 4 + [False] * 4),
            np.arange(8, dtype=float),
        )
    assert not called


def test_metanorm_records_full_fit_and_no_oof(monkeypatch) -> None:
    """R worker output is carried as a full-fit stage with no fake OOF data."""
    seen = {}

    def fake(data, **kwargs):
        """Return unchanged log intensities and record the call contract."""
        seen.update(kwargs)
        return data, {
            "implementation": "r",
            "package": "metanorm",
            "package_version": "0.10.2",
            "function": "metanorm::metanormWorker",
            "parameters": kwargs["parameters"],
            "warnings": [],
        }

    monkeypatch.setattr(
        "pimqc.processing.correction.metanorm.run_r_function", fake
    )
    engine = MetanormRLOESSCorrector(random_state=1)
    result = engine.fit_transform(
        _frame(),
        np.array(["B1"] * 8),
        np.array([True, False, True, False, False, True, False, True]),
        np.arange(8, dtype=float),
    )
    stage, oof = result["MetaNorm-rLOESS corrected"]
    assert stage.shape == (2, 8)
    assert oof is None
    assert seen["function"] == "metanorm::metanormWorker"
    assert seen["parameters"]["QConly"] is True
    assert seen["parameters"]["cv"] == "GCV"
    execution = engine.diagnostics["execution"]
    assert execution["full_status"] == "ok"
    assert execution["full_seconds"] >= 0
    assert execution["oof_status"] == "unavailable"
    assert execution["oof_seconds"] == 0.0


def test_metanorm_r_adapter_uses_explicit_shared_folds(monkeypatch) -> None:
    """OOF is enabled only by an explicit fold vector, never by inference."""
    calls = []

    def fake(data, **kwargs):
        calls.append(kwargs["parameters"])
        return data.copy(), {"implementation": "r", "warnings": []}

    monkeypatch.setattr(
        "pimqc.processing.correction.metanorm.run_r_function", fake
    )
    frame = pd.DataFrame(
        [np.linspace(10.0, 20.0, 8)],
        index=["F1"],
        columns=[f"S{i}" for i in range(8)],
    )
    qc = np.array([True] * 6 + [False] * 2)
    folds = np.array([0, 1, 2, 0, 1, 2, -1, -1])
    result = MetanormRLOESSCorrector(random_state=1).fit_transform(
        frame,
        np.repeat("B1", 8),
        qc,
        np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 2.5, 3.5]),
        fold_ids=folds,
    )["MetaNorm-rLOESS corrected"]
    full, oof = result
    assert oof is not None
    assert len(calls) >= 2  # Full plus at least one explicit fold
    np.testing.assert_allclose(full, frame)
    assert oof.iloc[0, 6:].notna().all()  # non-QC observations are retained
    assert (
        oof.iloc[0, :6].notna().any()
    )  # successful held-out folds are committed


@pytest.mark.parametrize("method", ["QC-RLSC", "QC-RFSC"])
def test_r_correction_accepts_reference_regression_methods(method) -> None:
    """R requests resolve to the declared reference regression route."""
    from tests.datasets import regression_dataset as _dataset

    processor = SignalCorrector(_dataset(), base_est=method, implementation="r")
    processor._validate_r_options(method, "r")
    assert processor._candidate_implementation(method, {"robust": False}) == "r"


def test_metanorm_uses_distinct_provider_instead_of_qc_rlsc(monkeypatch):
    """Avoid a native refit if the R provider returns no held-out matrix."""
    from pimqc.processing.correction import analysis

    def unexpected_native(*args, **kwargs):
        pytest.fail("R dispatch unexpectedly called native MetaNorm")

    monkeypatch.setattr(
        analysis, "NativeMetaNormRLOESSCorrector", unexpected_native
    )
    _check_metanorm_route(
        monkeypatch,
        "r",
        "MetanormRLOESSCorrector",
        with_oof=False,
    )


@pytest.mark.parametrize(
    "option,value",
    [
        ("rloess_span_selection", "fixed"),
        ("rloess_span", 0.5),
        ("rloess_iterations", 3),
    ],
)
def test_original_r_metanorm_rejects_ineffective_native_controls(
    option, value, monkeypatch
):
    """Do not claim native controls can tune the original high-level worker."""
    from tests.datasets import regression_dataset as _dataset

    def forbidden(*args, **kwargs):
        raise AssertionError("Invalid native options must fail before R starts")

    monkeypatch.setattr(
        "pimqc.processing.correction.analysis.MetanormRLOESSCorrector",
        forbidden,
    )
    with pytest.raises(ValueError, match="Native Python options do not tune R"):
        SignalCorrector(
            _dataset(),
            base_est="MetaNorm-rLOESS",
            implementation="r",
            **{option: value},
        ).run_signal_correction()


def test_metanorm_rejects_scaled_input() -> None:
    """Reject transformed input before initializing the original R fit."""
    from tests.datasets import regression_dataset as _dataset

    data = _dataset()
    scaled = replace(data, context=replace(data.context, is_scaled=True))
    processor = SignalCorrector(
        scaled, base_est="MetaNorm-rLOESS", implementation="r"
    )
    with pytest.raises(ValueError, match="raw_positive"):
        processor.run_signal_correction()


def test_metanorm_failed_inverse_is_missing_not_raw_passthrough(monkeypatch):
    """Eligible failures stay missing; only unsupported cells/Blanks pass
    through.
    """
    frame = _frame() / 30
    frame.iloc[0, 6] = np.nan
    frame.iloc[:, 3] = 0.0  # Blank is output-only, even at zero raw intensity.
    types = np.array(
        ["QC", "Sample", "QC", "Blank", "Sample", "QC", "Sample", "QC"]
    )

    def fake(data, **kwargs):
        assert (data.to_numpy()[np.isfinite(data)] < 0).all()
        result = data.copy()
        result.iloc[0, [1, 2, 3]] = [np.inf, -2000.0, np.nan]
        return result, {
            "implementation": "r",
            "warnings": [],
            "diagnostics": {},
        }

    monkeypatch.setattr(
        "pimqc.processing.correction.metanorm.run_r_function", fake
    )
    support = {
        "full_eligible": pd.DataFrame({"B1": [True, False]}, index=frame.index)
    }
    engine = MetanormRLOESSCorrector(random_state=1)
    full, _ = engine.fit_transform(
        frame,
        np.repeat("B1", 8),
        types == "QC",
        np.arange(8.0),
        sample_type_array=types,
        support_manifest=support,
    )["MetaNorm-rLOESS corrected"]
    assert full.loc["F1", ["S1", "S2", "S4", "S6"]].isna().all()
    pd.testing.assert_series_equal(full.loc["F2"], frame.loc["F2"])
    pd.testing.assert_series_equal(full["S3"], frame["S3"])
    assert (
        engine.diagnostics["feature_batch_fits"][0]["invalid_raw_output_count"]
        == 3
    )


@pytest.mark.parametrize("use_support", [False, True])
def test_metanorm_outside_target_does_not_discard_in_range_targets(
    monkeypatch, use_support
):
    """Retain original orders/training values and the untrimmed restoring
    mean.
    """
    orders = np.array([0.0, 2.0, 5.0, 9.0, 14.0, 20.0, 27.0, 35.0])
    frame = pd.DataFrame(
        [np.exp2(1 + orders / 100)],
        index=["F"],
        columns=[f"S{i}" for i in range(8)],
    )
    qc = np.array([False, True, True, True, True, True, True, False])
    seen = []

    def original_worker(data, **kwargs):
        seen.append((data.copy(), kwargs))
        np.testing.assert_array_equal(kwargs["parameters"]["order"], orders)
        np.testing.assert_allclose(
            data.loc["F", qc], np.log2(frame.loc["F", qc])
        )
        assert data.iloc[0, [0, 7]].isna().all()
        # Stand in for raw - fitted trend + mean(worker raw).
        fitted = (
            data - (1 + orders / 100) + data.mean(axis=1).to_numpy()[:, None]
        )
        return fitted, {
            "implementation": "r",
            "diagnostics": {
                "features": [
                    {"feature_position": 0, "status": "ok", "error": None}
                ]
            },
        }

    monkeypatch.setattr(
        "pimqc.processing.correction.metanorm.run_r_function", original_worker
    )
    support = (
        {"full_eligible": pd.DataFrame({"B": [True]}, index=frame.index)}
        if use_support
        else None
    )
    engine = MetanormRLOESSCorrector(random_state=123)
    corrected, _ = engine.fit_transform(
        frame, np.repeat("B", 8), qc, orders, support_manifest=support
    )["MetaNorm-rLOESS corrected"]
    assert len(seen) == 1
    assert corrected.iloc[0, [0, 7]].isna().all()
    np.testing.assert_allclose(
        corrected.loc["F", qc], np.exp2(np.log2(frame).mean(axis=1)).iloc[0]
    )
    if use_support:
        assert (
            engine.diagnostics["feature_batch_fits"][0][
                "outside_training_envelope_count"
            ]
            == 2
        )


def test_metanorm_oof_center_excludes_heldout_and_records_worker_error(
    monkeypatch,
):
    """A held-out target affects its residual, not the fitted trend or
    center.
    """
    orders = np.arange(10.0)
    frame = pd.DataFrame(
        [np.exp2(1 + orders / 100)],
        index=["F"],
        columns=[f"S{i}" for i in range(10)],
    )
    qc = np.array(
        [True, True, True, True, True, True, True, True, False, False]
    )
    heldout = np.array(
        [True, False, False, False, True, False, False, True, False, False]
    )
    support = {"full_eligible": pd.DataFrame({"B": [True]}, index=frame.index)}

    def worker(data, **kwargs):
        # These correspond exactly to original QC indices excluding holdouts.
        types = np.array(kwargs["parameters"]["type"])
        np.testing.assert_array_equal(types == "QC", qc & ~heldout)
        return data - (1 + orders / 100) + data.mean(axis=1).to_numpy()[
            :, None
        ], {
            "implementation": "r",
            "diagnostics": {
                "features": [
                    {
                        "feature_position": 0,
                        "status": "partial",
                        "error": "diagnostic retained",
                    }
                ]
            },
        }

    monkeypatch.setattr(
        "pimqc.processing.correction.metanorm.run_r_function", worker
    )
    first = MetanormRLOESSCorrector(random_state=123)
    changed = frame.copy()
    changed.loc[:, heldout] *= 1000
    outputs = []
    for data in (frame, changed):
        outputs.append(
            first._fit_predict(
                data,
                np.repeat("B", 10),
                qc & ~heldout,
                orders,
                np.where(qc, "QC", "Sample"),
                support,
                heldout_mask=heldout,
            )["MetaNorm-rLOESS corrected"][0]
        )
    # Non-held-out predictions are independent of withheld observed intensities.
    np.testing.assert_allclose(
        outputs[0].loc[:, ~heldout], outputs[1].loc[:, ~heldout], equal_nan=True
    )
    assert (
        first.diagnostics["feature_batch_fits"][0]["worker_error"]
        == "diagnostic retained"
    )


def test_robust_oof_setup_failure_preserves_full(monkeypatch):
    """OOF initialization cannot invalidate the independent Full model."""
    from pimqc.processing.correction.rloess import NativeMetaNormRLOESSCorrector

    engine = NativeMetaNormRLOESSCorrector(implementation="r")
    monkeypatch.setattr(
        engine, "_predict", lambda frame, *args: frame.to_numpy()
    )

    frame, batch, qc, order = _fixture()
    bad_folds = np.zeros(len(order) - 1, dtype=int)
    full, oof = next(
        iter(
            engine.fit_transform(
                frame, batch, qc, order, fold_ids=bad_folds
            ).values()
        )
    )
    assert np.isfinite(full.to_numpy()).all()
    assert oof is None
    execution = engine.diagnostics["execution"]
    assert execution["full_status"] == "ok"
    assert execution["oof_status"] == "failed"
    assert "aligned integers" in execution["oof_error"]
