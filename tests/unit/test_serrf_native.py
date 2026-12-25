"""Regression guards for native SERRF's batch and validation boundaries."""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold

from pimqc.processing.correction.qc_validation import assign_qc_folds
from pimqc.processing.correction.serrf import SERRFCorrector
from tests.correction_fixtures import serrf_data as _data


def _engine(**kwargs):
    return SERRFCorrector(
        n_estimators=25,
        n_corr_features=3,
        cv_folds=3,
        random_state=7,
        n_jobs=1,
        **kwargs,
    )


def _run(engine, data, batches, qc, orders):
    folds = assign_qc_folds(batches, qc, 3, 7, order_array=orders)
    return engine.fit_transform(data, batches, qc, orders, fold_ids=folds)


def test_held_out_response_does_not_change_its_correction_factor():
    """Selection and all scales must be fitted without held-out response y."""
    data, batches, qc, orders = _data()
    held_out = []
    for batch in np.unique(batches):
        indices = np.flatnonzero(qc & (batches == batch))
        splitter = KFold(n_splits=3, shuffle=True, random_state=7)
        _, test = next(splitter.split(indices))
        held_out.extend(indices[test])
    changed = data.copy()
    changed.iloc[0, held_out] *= np.linspace(0.01, 100, len(held_out))
    before = _run(_engine(), data, batches, qc, orders)["SERRF"]
    after = _run(_engine(), changed, batches, qc, orders)["SERRF"]
    np.testing.assert_allclose(
        before[1].iloc[0, held_out] / data.iloc[0, held_out],
        after[1].iloc[0, held_out] / changed.iloc[0, held_out],
        rtol=1e-12,
    )
    assert not np.allclose(
        before[0].iloc[0, held_out] / data.iloc[0, held_out],
        after[0].iloc[0, held_out] / changed.iloc[0, held_out],
    )


def test_batch_role_medians_align_and_input_is_not_mutated():
    """Align batch medians within sample roles without changing the input
    matrix.
    """
    data, batches, qc, orders = _data()
    original = data.copy(deep=True)
    engine = _engine()
    full, oof = _run(engine, data, batches, qc, orders)["SERRF"]
    pd.testing.assert_frame_equal(data, original)
    for role in [qc, ~qc]:
        np.testing.assert_allclose(
            full.loc[:, role & (batches == "B1")].median(axis=1),
            full.loc[:, role & (batches == "B2")].median(axis=1),
        )
    assert np.isfinite(oof.to_numpy()).all()
    assert engine.diagnostics["effective_folds_by_batch"] == {
        "B1": 3,
        "B2": 3,
    }
    assert "transductive" in engine.diagnostics["validation"]
    assert engine.diagnostics["fit_counts"]["full"] == {
        "forest_feature_batch_fits": 16,
        "location_only_feature_batch_fits": 0,
        "unsupported_feature_batch_fits": 0,
        "invalid_baseline_predictions": 0,
        "invalid_qc_baseline_predictions": 0,
        "invalid_sample_baseline_predictions": 0,
    }
    full_rsd = full.loc[:, qc].std(axis=1) / full.loc[:, qc].mean(axis=1)
    oof_rsd = oof.loc[:, qc].std(axis=1) / oof.loc[:, qc].mean(axis=1)
    assert oof_rsd.median() > full_rsd.median()


def test_missing_responses_and_unsupported_batches_have_no_invented_oof():
    """Leave unsupported responses missing in held-out QC output."""
    data, batches, qc, orders = _data()
    first_qc = np.flatnonzero(qc)[0]
    data.iloc[0, first_qc] = np.nan
    data.iloc[1, first_qc] = 0
    data.iloc[2, first_qc] = -1
    data.iloc[3, qc & (batches == "B1")] = np.nan
    full, oof = _run(_engine(), data, batches, qc, orders)["SERRF"]
    assert np.isnan(full.iloc[0, first_qc])
    assert np.isfinite(
        full.iloc[1, first_qc]
    )  # source zero repair restored only for NA
    assert np.isnan(full.iloc[2, first_qc])
    assert oof.iloc[:3, first_qc].isna().all()
    assert oof.loc[3, qc & (batches == "B1")].isna().all()
    assert np.isfinite(oof.loc[3, qc & (batches == "B2")]).all()


def test_full_forest_fit_counts_separate_no_predictor_blocks():
    """Count fitted forests separately from blocks without valid predictors."""
    data, batches, qc, orders = _data()
    engine = _engine()
    _run(engine, data, batches, qc, orders)
    assert engine.diagnostics["full_forest_fit_counts_by_batch"] == {
        "B1": 8,
        "B2": 8,
    }
    assert engine.diagnostics["full_no_forest_blocks"] == []
    _run(engine, data.iloc[:1], batches, qc, orders)
    assert engine.diagnostics["full_forest_fit_counts_by_batch"] == {
        "B1": 0,
        "B2": 0,
    }
    assert engine.diagnostics["full_no_forest_blocks"] == [
        {"feature": "0", "batch": batch} for batch in ("B1", "B2")
    ]


def test_predictor_selection_excludes_self_even_for_oversized_request():
    """Exclude the response feature when requesting more predictors than
    exist.
    """
    engine = SERRFCorrector(n_corr_features=100, n_jobs=1)
    corr = np.array([[1, 0.9, 0.4], [0.9, 1, -0.7], [0.4, -0.7, 1]])
    selected = engine._select_predictors(0, corr, corr)
    np.testing.assert_array_equal(selected, [1, 2])


def test_invalid_baselines_become_missing_and_are_reported(monkeypatch):
    """Invalid corrections cannot masquerade as unchanged observations."""
    from pimqc.processing.correction import serrf

    class BadForest:
        def __init__(self, **kwargs):
            pass

        def fit(self, x, y):
            return self

        def predict(self, x):
            return np.repeat(-1e9, len(x))

    monkeypatch.setattr(serrf, "RandomForestRegressor", BadForest)
    data, batches, qc, orders = _data()
    engine = _engine()
    full, oof = _run(engine, data, batches, qc, orders)["SERRF"]
    # Full keeps source-style repairs; held-out predictions cannot be repaired.
    assert np.isfinite(full.loc[:, qc]).any().any()
    assert oof.loc[:, qc].isna().all().all()
    assert engine.diagnostics["qc_oof_value_coverage"] == 0
    assert engine.diagnostics["status"] == "degraded"
    assert (
        engine.diagnostics["fit_counts"]["full"]["invalid_baseline_predictions"]
        == data.loc[:, qc].size
    )


def test_source_final_repair_fills_training_qc_but_not_held_out_qc(monkeypatch):
    """Mirror serrfR train repair while keeping OOF targets un fabricated."""
    from pimqc.processing.correction import serrf

    class InvalidForest:
        def __init__(self, **kwargs):
            pass

        def fit(self, x, y):
            return self

        def predict(self, x):
            return np.full(len(x), -1e9)

    monkeypatch.setattr(serrf, "RandomForestRegressor", InvalidForest)
    data, batches, qc, orders = _data()
    engine = _engine()
    full, oof = _run(engine, data, batches, qc, orders)["SERRF"]
    # Full's observed training QC cells follow the source normed_train repair.
    assert np.isfinite(full.loc[:, qc].to_numpy()).all()
    # Held-out QC cells remain unavailable rather than receiving a repair.
    assert oof.loc[:, qc].isna().all().all()


def test_failed_sample_baselines_are_visible_and_precede_qc_mapping(
    monkeypatch,
):
    """Expose invalid study-sample baselines before QC reference mapping."""
    from pimqc.processing.correction import serrf

    class BadSampleForest:
        def __init__(self, **kwargs):
            pass

        def fit(self, x, y):
            return self

        def predict(self, x):
            if len(x) == 20:
                return np.tile([-1e9, 1e9], 10)
            return np.zeros(len(x))

    monkeypatch.setattr(serrf, "RandomForestRegressor", BadSampleForest)
    data, batches, qc, orders = _data()
    engine = _engine()
    full, _ = _run(engine, data, batches, qc, orders)["SERRF"]
    assert engine.diagnostics["status"] == "degraded"
    cells = engine.diagnostics["invalid_sample_baseline_cells"]
    assert len(cells) == 160
    for cell in cells:
        row, col = int(cell["feature"]), int(cell["sample"])
        # Source repairs negative Sample baselines, while retaining diagnostics.
        assert np.isfinite(full.loc[row, col])
    assert (full.loc[:, ~qc].to_numpy() >= 0).all()


@pytest.mark.parametrize("mask", [[1] * 60, [True] * 59])
def test_invalid_qc_masks_fail_before_fitting(mask):
    """Reject nonboolean or misaligned QC masks before model fitting."""
    data, batches, _, orders = _data()
    with pytest.raises(ValueError, match="boolean|sample count"):
        _engine().fit_transform(data, batches, np.asarray(mask), orders)


def test_full_is_identical_when_only_fold_assignment_changes():
    """Reassign held-out QCs and compare the unchanged Full SERRF fit."""
    data, batches, qc, orders = _data()
    data.iloc[1, 3] = np.nan
    data.iloc[2, 4] = 0
    first = _run(_engine(fold_seed=11), data, batches, qc, orders)["SERRF"][0]
    second = _run(_engine(fold_seed=23), data, batches, qc, orders)["SERRF"][0]
    pd.testing.assert_frame_equal(first, second)


def test_oof_failure_keeps_full_and_other_folds(monkeypatch):
    """Retain Full and successful held-out predictions after one fold fails."""
    data, batches, qc, orders = _data()
    engine = _engine()
    original = engine._fit_feature_pass

    def fail_one(*args, **kwargs):
        # Full feature phase precedes OOF. Fail only one fold of feature 0.
        feature, training = args[0], args[5]
        if feature == 0 and not np.array_equal(training, qc):
            if not getattr(fail_one, "failed", False):
                fail_one.failed = True
                raise ValueError("one validation fold failed")
        return original(*args, **kwargs)

    monkeypatch.setattr(engine, "_fit_feature_pass", fail_one)
    full, oof = _run(engine, data, batches, qc, orders)["SERRF"]
    assert np.isfinite(full.to_numpy()).all()
    assert oof.iloc[0, qc].isna().any()
    assert oof.iloc[0, qc].notna().any()


def test_repairs_do_not_read_held_out_qc_values():
    """Change held-out QC values and check that training repairs are
    invariant.
    """
    data, batches, qc, orders = _data()
    values = data.T.to_numpy(copy=True)
    assert values.flags.writeable
    training = qc.copy()
    training[np.flatnonzero(qc)[0]] = False
    fit = training | ~qc
    values[4, 0] = np.nan
    changed = values.copy()
    changed[qc & ~training, :] = 1e-9
    masks = [batches == b for b in np.unique(batches)]
    engine = _engine()
    np.testing.assert_array_equal(
        engine._repair_inputs(values, masks, fit)[fit],
        engine._repair_inputs(changed, masks, fit)[fit],
    )


def test_repairs_follow_source_qc_then_sample_column_order(monkeypatch):
    """Temporary repair draws follow serrfR's cbind(train, target) order."""
    from pimqc.processing.correction import serrf

    class FixedRng:
        def normal(self, loc, scale, size):
            return np.arange(100.0, 100.0 + int(size))

    monkeypatch.setattr(serrf.np.random, "default_rng", lambda seed: FixedRng())
    engine = SERRFCorrector(random_state=7, n_corr_features=0, cv_folds=0)
    # Original acquisition order is QC0, Sample1, QC2, Sample3.  Both
    # missing values are repaired in the source's QC-first order: QC2 gets
    # the first draw and Sample1 gets the second.
    values = np.array([[5.0], [np.nan], [np.nan], [7.0]])
    batches = np.array(["B1"] * 4)
    repaired = engine._repair_inputs(
        values,
        [batches == "B1"],
        np.ones(4, dtype=bool),
        training_qc=np.array([True, False, True, False]),
    )
    np.testing.assert_allclose(repaired[[2, 1], 0], [100.0, 101.0])


def test_oof_input_preparation_failure_preserves_full(monkeypatch):
    """Keep Full when validation-only matrix preparation cannot complete."""
    data, batches, qc, orders = _data()
    engine = _engine()
    original = engine._repair_inputs

    def fail_validation(values, batch_masks, fit_mask):
        if not fit_mask.all():
            raise ValueError("validation repair failure")
        return original(values, batch_masks, fit_mask)

    monkeypatch.setattr(engine, "_repair_inputs", fail_validation)
    full, oof = _run(engine, data, batches, qc, orders)["SERRF"]
    assert np.isfinite(full.to_numpy()).all()
    assert oof.loc[:, qc].isna().all().all()
    execution = engine.diagnostics["execution"]
    assert execution["full_status"] == "ok"
    assert execution["oof_status"] == "failed"
    assert execution["failed_feature_folds"]
    assert execution["full_seconds"] > 0
    assert execution["oof_seconds"] > 0


@pytest.mark.parametrize("backend", ["loky", "threading"])
def test_feature_parallelism_preserves_full_oof_repairs_and_diagnostics(
    backend,
):
    """Compare fits, repairs, and diagnostic evidence across worker counts."""
    data, batches, qc, orders = _data()
    data.iloc[0, 4] = np.nan
    data.iloc[1, 3] = 0
    outputs = []
    diagnostics = []
    for n_jobs in (1, 2):
        engine = SERRFCorrector(
            n_estimators=7,
            n_corr_features=3,
            cv_folds=3,
            random_state=7,
            n_jobs=n_jobs,
            joblib_backend=backend,
            joblib_batch_size=1,
        )
        outputs.append(_run(engine, data, batches, qc, orders)["SERRF"])
        diagnostics.append(engine.diagnostics)
    for serial, parallel in zip(*outputs):
        np.testing.assert_array_equal(serial.to_numpy(), parallel.to_numpy())
    assert diagnostics[0]["fit_counts"] == diagnostics[1]["fit_counts"]
    assert (
        diagnostics[0]["fold_assignments"] == diagnostics[1]["fold_assignments"]
    )
    assert diagnostics[1]["parallelism"]["forest_n_jobs"] == 1
    assert diagnostics[1]["parallelism"]["effective_workers"] == 2
    assert "wall time" in diagnostics[1]["execution"]["scope"]


def test_parallel_forests_are_single_threaded_and_prepare_once(monkeypatch):
    """Keep each forest single-threaded and share predictor preparation
    per fit.
    """
    from pimqc.processing.correction import serrf

    tree_jobs = []
    forest_type = serrf.RandomForestRegressor

    def forest(**kwargs):
        tree_jobs.append(kwargs["n_jobs"])
        return forest_type(**kwargs)

    monkeypatch.setattr(serrf, "RandomForestRegressor", forest)
    data, batches, qc, orders = _data()
    engine = SERRFCorrector(
        n_estimators=3, cv_folds=3, n_jobs=2, joblib_backend="threading"
    )
    repair = engine._repair_inputs
    prepared = []

    def record_repair(*args):
        prepared.append(args[2].copy())
        return repair(*args)

    monkeypatch.setattr(engine, "_repair_inputs", record_repair)
    _run(engine, data, batches, qc, orders)
    assert len(prepared) == 4  # one Full and three shared fold contexts
    assert tree_jobs and set(tree_jobs) == {1}


def test_globally_unsupported_feature_does_not_enter_predictor_pool():
    """Exclude unsupported features from all native SERRF predictor sets."""
    data, batches, qc, orders = _data()
    data.loc[0, batches == "B1"] = np.nan
    before = data.copy(deep=True)
    engine = SERRFCorrector(
        n_estimators=5, n_corr_features=3, cv_folds=0, n_jobs=1
    )
    full, _ = engine.fit_transform(data, batches, qc, orders)["SERRF"]
    reduced = SERRFCorrector(
        n_estimators=5, n_corr_features=3, cv_folds=0, n_jobs=1
    )
    expected, _ = reduced.fit_transform(data.iloc[1:], batches, qc, orders)[
        "SERRF"
    ]
    assert full.loc[0].isna().all()
    np.testing.assert_array_equal(full.iloc[1:].to_numpy(), expected.to_numpy())
    assert engine.diagnostics["input_support_by_pass"]["-1"][
        "unsupported_feature_ids"
    ] == ["0"]
    pd.testing.assert_frame_equal(data, before)


def test_partial_response_anchors_use_only_eligible_batches():
    """Calculate the response anchor from batches that support the feature."""
    data, batches, qc, orders = _data()
    first = (batches == "B1") & qc
    data.loc[0, first] = np.nan
    data.iloc[0, np.flatnonzero(first)[:3]] = 1e7
    data.loc[0, (batches == "B1") & ~qc] = 1e7
    # Repairs in the active batch must not consume draws for excluded batches.
    active_samples = np.flatnonzero((batches == "B2") & ~qc)
    data.iloc[0, active_samples[0]] = 0
    data.iloc[1, active_samples[1]] = np.nan
    opts = dict(n_estimators=5, n_corr_features=3, cv_folds=0, n_jobs=1)
    full, _ = SERRFCorrector(**opts).fit_transform(data, batches, qc, orders)[
        "SERRF"
    ]
    last = batches == "B2"
    expected, _ = SERRFCorrector(**opts).fit_transform(
        data.loc[:, last], batches[last], qc[last], orders[last]
    )["SERRF"]
    np.testing.assert_allclose(full.loc[0, last], expected.loc[0], rtol=1e-12)
    assert full.loc[0, ~last].isna().all()


def test_oof_queries_ignore_discarded_constant_predictors(monkeypatch):
    """Ignore discarded constant predictors during held-out prediction."""
    data, batches, qc, orders = _data()
    folds = assign_qc_folds(batches, qc, 3, 7, order_array=orders)
    data.loc[1] = 100.0
    query = np.flatnonzero(folds == 0)[0]
    data.iloc[1, query] = np.nan
    engine = SERRFCorrector(n_estimators=5, n_corr_features=3, n_jobs=1)
    original = engine._select_predictors
    monkeypatch.setattr(
        engine,
        "_select_predictors",
        lambda feature, a, b, supported=None: (
            np.array([1, 2])
            if feature == 0
            else original(feature, a, b, supported)
        ),
    )
    _, oof = engine.fit_transform(data, batches, qc, orders, fold_ids=folds)[
        "SERRF"
    ]
    assert np.isfinite(oof.iloc[0, query])


def test_negative_output_repair_draw_is_shared_within_role():
    """Reuse the negative-value repair draw within each sample role."""

    class FixedRng:
        calls = 0

        def random(self):
            self.calls += 1
            return 0.25

    rng = FixedRng()
    values = np.array([-3.0, -1.0, 8.0, 12.0])
    SERRFCorrector._final_role_repair(values, [np.ones(4, bool)], rng)
    np.testing.assert_array_equal(values, [2.0, 2.0, 8.0, 12.0])
    assert rng.calls == 1


def test_oof_alignment_factor_rejects_repaired_or_insufficient_ratios():
    """Require sufficient consistent ratios for held-out scale alignment."""
    ratio = np.array([1.0, 2.0, 3.0])
    baseline = np.ones(3)
    assert SERRFCorrector._alignment_factor(ratio, baseline, ratio * 5) == 5
    assert np.isnan(
        SERRFCorrector._alignment_factor(ratio, baseline, [5, 10, 16])
    )
    assert np.isnan(
        SERRFCorrector._alignment_factor(ratio, [-1, -1, 1], ratio * 5)
    )
