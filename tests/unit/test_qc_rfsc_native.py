"""QC-RFSC parameter and provenance contracts."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor

from pimqc.config.schema import SignalCorrectorConfig
from pimqc.processing.correction.regression import RegressionCorrector
from tests.correction_checks import (
    check_rfsc_boundary_blanks as _check_rfsc_boundary_blanks,
)
from tests.correction_fixtures import global_rfsc_frame as _global_rfsc_frame


def test_qc_rfsc_native_forest_inherits_schema_defaults():
    """Check schema defaults and resolved parameters on the scikit-learn
    forest.
    """
    config = SignalCorrectorConfig()
    assert config.rf_n_tree == 500
    assert (
        config.rf_min_samples_split is None
    )  # Resolved from the acquisition at execution time.
    assert config.rf_min_samples_leaf == 1
    assert config.rf_max_features == 1.0
    assert config.rf_bootstrap is True

    engine = RegressionCorrector("QC-RFSC")
    model = engine._build_correction_pipeline()
    assert isinstance(model, RandomForestRegressor)
    assert model.n_estimators == 500
    assert model.min_samples_split == 6
    assert model.min_samples_leaf == 1
    assert model.max_features == 1.0
    assert model.bootstrap is True


def test_qc_rfsc_parameters_are_explicitly_overridable():
    """Allow explicit RFSC parameters without changing the reference
    contract.
    """
    engine = RegressionCorrector(
        "QC-RFSC",
        rf_n_tree=17,
        rf_min_samples_leaf=3,
        rf_max_features=0.5,
        rf_bootstrap=False,
        global_seed=9,
    )
    model = engine._build_correction_pipeline()
    assert model.n_estimators == 17
    assert model.min_samples_leaf == 3
    assert model.max_features == 0.5
    assert model.bootstrap is False
    assert model.random_state == 9


def test_stat_target_global_mode_enforces_endpoints_and_is_full_only():
    """Check endpoint support and Full-only provenance for statTarget global
    RFSC.
    """
    frame, batches, qc, order, blank = _global_rfsc_frame()
    engine = RegressionCorrector(
        "QC-RFSC",
        rfsc_mode="statTarget-global",
        rf_n_tree=20,
        global_seed=7,
    )
    stages = engine.fit_transform(frame, batches, qc, order, blank_mask=blank)
    assert list(stages) == ["Global corrected"]
    full, oof = stages["Global corrected"]
    assert oof is None
    np.testing.assert_allclose(full.iloc[:, 2], frame.iloc[:, 2])
    assert engine.diagnostics["oof_available"] is False
    assert engine.provenance["rfsc_reference"]["identity"] == (
        "QC-RFSC (statTarget-global)"
    )


def test_stat_target_global_mode_rejects_non_qc_sequence_endpoint():
    """Require a QC at each endpoint of the sequence passed to statTarget."""
    frame, batches, qc, order, blank = _global_rfsc_frame()
    qc[0] = False
    with pytest.raises(ValueError, match="bracketed by QC"):
        RegressionCorrector(
            "QC-RFSC",
            rfsc_mode="statTarget-global",
            rf_n_tree=10,
        ).fit_transform(frame, batches, qc, order, blank_mask=blank)


def _record_forest_rng(monkeypatch):
    """Observe seed consumption without depending on tree-library numerics."""
    from pimqc.processing.correction import regression

    calls = []

    class Forest:
        def __init__(self, **kwargs):
            self.rng = kwargs["random_state"]
            self.n_jobs = kwargs["n_jobs"]
            self.n_estimators = kwargs["n_estimators"]

        def fit(self, x, y):
            assert isinstance(self.rng, np.random.RandomState)
            calls.append(
                {
                    "rng": self.rng,
                    "draw": self.rng.randint(
                        0, 2**31 - 1, size=self.n_estimators
                    ).tolist(),
                    "n_jobs": self.n_jobs,
                    "target": y.copy(),
                }
            )
            self.center = float(np.mean(y))
            return self

        def predict(self, x):
            return np.full(len(x), self.center)

    monkeypatch.setattr(regression, "RandomForestRegressor", Forest)
    return calls


def test_global_rfsc_consumes_one_stream_across_features_and_resets_per_fit(
    monkeypatch,
):
    """Reproduce per-tree draws in feature order across repeated global RFSC
    fits.
    """
    calls = _record_forest_rng(monkeypatch)
    frame, batches, qc, order, blank = _global_rfsc_frame()
    engine = RegressionCorrector(
        "QC-RFSC",
        rfsc_mode="statTarget-global",
        model_seed=31,
        global_seed=999,
        n_jobs=1,
        rf_n_tree=3,
    )
    for _ in range(2):
        engine.fit_transform(frame, batches, qc, order, blank_mask=blank)
    expected = (
        np.random.RandomState(31).randint(0, 2**31 - 1, size=(2, 3)).tolist()
    )
    assert [call["draw"] for call in calls] == expected * 2
    assert len({id(call["rng"]) for call in calls}) == 4
    assert all(call["n_jobs"] == 1 for call in calls)
    contract = engine.provenance["rfsc_reference"]["rng_contract"]
    assert contract["reset_scope"] == "global Full fit"
    assert contract["feature_seed_reset"] is False
    assert contract["cross_library_random_draws_identical"] is False


def test_batch_rfsc_rng_resets_for_each_full_fold_batch_but_not_feature(
    monkeypatch,
):
    """Restart the forest stream once per batch in the Full fit and in each
    fold.
    """
    calls = _record_forest_rng(monkeypatch)
    frame = pd.DataFrame(
        [
            np.linspace(10.0, 20.0, 16),
            np.full(16, np.nan),  # Unsupported rows do not consume RNG.
            np.linspace(20.0, 30.0, 16),
        ],
        index=["F1", "Unsupported", "F2"],
    )
    batches = np.repeat(["B1", "B2"], 8)
    qc = np.ones(16, dtype=bool)
    orders = np.tile(np.arange(8.0), 2)
    folds = np.tile([0, 1], 8)
    engine = RegressionCorrector(
        "QC-RFSC", model_seed=31, n_jobs=1, rf_n_tree=3, cv_folds=2
    )
    engine.fit_transform(frame, batches, qc, orders, fold_ids=folds)
    # Full + two folds, each containing two independently seeded Batch fits.
    expected = (
        np.random.RandomState(31).randint(0, 2**31 - 1, size=(2, 3)).tolist()
    )
    assert len(calls) == 12
    assert [call["draw"] for call in calls] == expected * 6
    assert len({id(call["rng"]) for call in calls}) == 12
    assert all(call["n_jobs"] == 1 for call in calls)
    assert engine.provenance["rfsc_reference"]["rng_contract"][
        "reset_scope"
    ] == ("each Full/fold Batch fit")


@pytest.mark.parametrize("backend", ["loky", "threading"])
def test_rfsc_feature_parallelism_preserves_original_serial_forest_stream(
    backend,
):
    """The scheduled forests match the original shared-RNG serial loop."""
    order = np.arange(12.0, dtype=float)
    frame = pd.DataFrame(
        [
            100.0 + order + 10 * np.sin(order),
            80.0 + 2 * order + 5 * np.cos(order),
        ]
    )
    qc = np.ones(12, dtype=bool)
    blank = np.zeros(12, dtype=bool)
    outputs = []
    for n_jobs in (1, 2):
        engine = RegressionCorrector(
            "QC-RFSC",
            rf_n_tree=11,
            model_seed=31,
            n_jobs=n_jobs,
            regression_backend=backend,
            regression_batch_size=1,
        )
        outputs.append(
            engine._fit_batch_baseline(frame, qc, order, blank, "python")[0]
        )
    stream = np.random.RandomState(31)
    serial = np.asarray(
        [
            engine._fit_feature_baseline(
                row, qc, order, rf_random_state=stream, rf_n_jobs=1
            )
            for row in frame.to_numpy()
        ]
    )
    np.testing.assert_allclose(outputs[0], outputs[1], rtol=1e-14, atol=1e-14)
    np.testing.assert_array_equal(outputs[1], serial)


def test_global_rfsc_trims_only_boundary_blanks_and_restores_values(
    monkeypatch,
):
    """Restore boundary Blank values after native RFSC correction."""
    from pimqc.processing.correction import regression

    class Forest:
        def __init__(self, **kwargs):
            pass

        def fit(self, x, y):
            self.center = np.mean(y)
            return self

        def predict(self, x):
            return np.full(len(x), self.center)

    monkeypatch.setattr(regression, "RandomForestRegressor", Forest)
    _check_rfsc_boundary_blanks("python")
