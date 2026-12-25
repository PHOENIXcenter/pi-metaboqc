"""Check fitted state and diagnostics for the native RUV implementations."""

import copy
import hashlib
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from loguru import logger

from pimqc import SignalCorrector
from pimqc.processing.correction.ruv import QCRUVCorrector
from pimqc.processing.correction.ruv_original import OriginalRUVIIICorrector
from tests.correction_fixtures import full_fit_data as data


def _data():
    rng = np.random.default_rng(923)
    raw = pd.DataFrame(
        rng.lognormal(5, 0.2, (12, 16)),
        index=[f"f{i}" for i in range(12)],
        columns=[f"s{i}" for i in range(16)],
    )
    raw.iloc[1, 2] = np.nan
    qc = np.arange(16) < 9
    blank = np.arange(16) == 15
    return raw, qc, blank, raw.index[:4]


def test_frozen_state_reconstructs_transform_and_ignores_heldout_fit_values():
    """Rebuild native RUV predictions from a state fitted without held-out
    data.
    """
    raw, qc, blank, controls = _data()
    held = np.isin(np.arange(16), [0, 3, 6])
    training = ~blank & ~held
    model = OriginalRUVIIICorrector(k=1).fit(
        raw, qc, controls, blank, fit_mask=training
    )
    state = copy.deepcopy(model.fitted_state_)
    payload = dict(state)
    checksum = payload.pop("state_sha256")
    assert (
        checksum
        == hashlib.sha256(
            json.dumps(payload, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
    )
    altered = raw.copy()
    altered.loc[:, held] *= 100
    other = OriginalRUVIIICorrector(k=1).fit(
        altered, qc, controls, blank, fit_mask=training
    )
    assert other.fitted_state_ == state
    result = model.transform(raw, blank, diagnostic_mask=held)
    assert model.fitted_state_ == state
    y = np.log1p(raw.loc[:, ~blank].to_numpy()) / np.log(2)
    y = np.where(
        np.isnan(y), np.asarray(state["training_medians"])[:, None], y
    ).T
    z = y - y[:, state["control_mask"]] @ np.asarray(state["projection"])
    z += np.asarray(state["center"])
    expected = np.expm1(z.T * np.log(2))
    expected[np.isnan(raw.loc[:, ~blank].to_numpy())] = np.nan
    np.testing.assert_allclose(result.loc[:, ~blank], expected, equal_nan=True)
    pd.testing.assert_frame_equal(result.loc[:, blank], raw.loc[:, blank])
    diagnostic = model.diagnostics["transform"]
    assert (
        diagnostic["observed_prediction_cells"]
        == raw.loc[:, held].notna().sum().sum()
    )
    json.dumps(model.diagnostics, allow_nan=False)


def test_cross_fit_records_distinct_training_state_and_query_ranges():
    """Check separate training identities and query diagnostics for each
    fold.
    """
    raw, qc, blank, controls = _data()
    folds = np.full(16, -1, dtype=int)
    folds[qc] = np.arange(qc.sum()) % 3
    model = OriginalRUVIIICorrector(k=1)
    full, oof = model.fit_transform(raw, qc, controls, blank, fold_ids=folds)[
        "RUV-III"
    ]
    assert (
        model.diagnostics["execution"]["validation_kind"]
        == "cross_fitted_frozen_projection"
    )
    assert (
        model.provenance["validation"]["validation_kind"]
        == "cross_fitted_frozen_projection"
    )
    for fold, record in model.diagnostics["fold_fit_records"].items():
        held = folds == int(fold)
        assert set(record["fit_sample_ids"]).isdisjoint(raw.columns[held])
        assert (
            record["fitted_state"]["fit_sample_ids"] == record["fit_sample_ids"]
        )
        assert (
            record["held_out_transform"]["observed_prediction_cells"]
            == raw.loc[:, held].notna().sum().sum()
        )
        assert record["projection_stability"]["projection_operator_norm"] > 0
        assert (
            len(
                record["projection_stability"][
                    "control_loading_singular_values"
                ]
            )
            == 1
        )
    np.testing.assert_allclose(
        oof.loc[:, ~qc], full.loc[:, ~qc], equal_nan=True
    )
    json.dumps(model.diagnostics, allow_nan=False)


@pytest.mark.parametrize("engine", [OriginalRUVIIICorrector, QCRUVCorrector])
@pytest.mark.parametrize("control_count", [0, 1, 2])
def test_declared_controls_fall_back_when_count_does_not_exceed_k(
    engine, control_count
):
    """Expand the control set when too few declared controls support the
    rank.
    """
    raw, qc, blank, _ = _data()
    model = engine(k=2).fit(
        raw, qc, raw.index[:control_count], blank, control_source="declared"
    )
    assert model.control_mask_.sum() > model.k
    assert (
        model.diagnostics["control_feature_ids"]
        == raw.index[model.control_mask_].tolist()
    )
    result = model.transform(raw, blank)
    pd.testing.assert_frame_equal(result.loc[:, blank], raw.loc[:, blank])
    np.testing.assert_array_equal(result.isna(), raw.isna())
    json.dumps(model.diagnostics, allow_nan=False)


@pytest.mark.parametrize("engine", [OriginalRUVIIICorrector, QCRUVCorrector])
def test_explicit_controls_remain_strict_and_saturation_is_recorded(engine):
    """Enforce explicit controls and report saturation in the fitted model."""
    raw, qc, blank, _ = _data()
    with pytest.raises(ValueError, match="control|support|rank"):
        engine(k=2).fit(raw, qc, raw.index[:1], blank)
    model = engine(k=2).fit(raw, qc, raw.index[:2], blank)
    assert model.control_mask_.sum() == 2
    assert model.degenerate_projection_["feature_ids"] == raw.index[:2].tolist()


@pytest.mark.parametrize("engine", [OriginalRUVIIICorrector, QCRUVCorrector])
def test_declared_control_rank_failure_uses_all_feature_fallback(engine):
    """Retry with all features after a rank failure in the declared controls."""
    raw, qc, blank, _ = _data()
    raw.iloc[1] = raw.iloc[0]
    raw.iloc[2] = raw.iloc[0]
    model = engine(k=2).fit(
        raw, qc, raw.index[:3], blank, control_source="declared"
    )
    assert model.control_mask_.sum() > 3
    with pytest.raises(ValueError, match="rank"):
        engine(k=2).fit(raw, qc, raw.index[:3], blank)


@pytest.mark.parametrize("engine", [OriginalRUVIIICorrector, QCRUVCorrector])
def test_declared_control_selection_is_repeated_with_training_only_values(
    engine,
):
    """Resolve controls again using the observations available in each fold."""
    raw, qc, blank, _ = _data()
    folds = np.full(raw.shape[1], -1, dtype=int)
    folds[qc] = np.arange(qc.sum()) % 3
    held = folds == 0
    controls = raw.index[:2]
    raw.loc[controls, raw.columns[qc]] = 100.0
    raw.loc[controls, raw.columns[held]] = [[90, 110, 120], [80, 120, 95]]
    model = engine(k=1)
    model.fit_transform(
        raw, qc, controls, blank, fold_ids=folds, control_source="declared"
    )
    assert model.control_mask_.sum() == len(controls)
    state = model.diagnostics["fold_fit_records"]["0"]["fitted_state"]
    assert sum(state["control_mask"]) > len(controls)
    altered = raw.copy()
    altered.loc[:, held] *= 100
    fitted = engine(k=1).fit(
        altered,
        qc,
        controls,
        blank,
        fit_mask=~blank & ~held,
        control_source="declared",
    )
    assert fitted.fitted_state_ == state


@pytest.mark.parametrize(
    ("method", "full_only"),
    [
        ("AUTO", False),
        ("RUV-III", False),
        ("QC-RUV", False),
        ("RUV-III", True),
        ("QC-RUV", True),
    ],
)
def test_ruv_resolves_controls_once_per_run(method, full_only):
    """Resolve the native RUV control specification once per stage execution."""
    dataset = data()
    controls = ["f0", "f1", "f2", "f3", "f4"]
    dataset = replace(
        dataset,
        context=replace(
            dataset.context,
            internal_standards=tuple(controls[:3]),
            outlier_reference_features=tuple(controls[2:]),
        ),
    )
    methods = ["RUV-III", "QC-RUV"] if method == "AUTO" else [method]
    proc = SignalCorrector(
        dataset,
        base_est=method,
        ruv_k=1,
        n_jobs=1,
        auto_methods=methods if method == "AUTO" else None,
    )
    messages = []
    sink = logger.add(
        lambda message: messages.append(message.record["message"]),
        filter=lambda record: (
            record["function"] == "_prepare_ruv_control_features"
        ),
    )
    try:
        for configured, expected, source in [
            (None, controls, "declared"),
            (["f5", "f6"], ["f5", "f6"], "explicit"),
        ]:
            proc.config["ruv_control_features"] = configured
            messages.clear()
            if full_only:
                diagnostics = [proc.fit_full().audit["native_diagnostics"]]
            else:
                result = proc.run_signal_correction()
                candidates = result.audit.plot_payload.candidate_results
                diagnostics = [
                    candidates[name]["native_diagnostics"] for name in methods
                ]
            assert len(messages) == 1 and str(len(expected)) in messages[0]
            assert proc.config["ruv_control_features"] == configured
            for diagnostic in diagnostics:
                assert diagnostic["control_feature_ids"] == expected
                selection = diagnostic["control_selection"]
                assert selection["requested_source"] == source
                assert selection["fallback"] is False
    finally:
        logger.remove(sink)
