"""Check pi-metaboqc's shared version-gated forest against stock sklearn."""

import numpy as np
import pandas as pd
import pytest
import sklearn
from scipy.sparse import csr_matrix
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor

from pimqc.processing.forest import FastRandomForestRegressor
from tests.imputation_fixtures import rf_imputation_dataset as _dataset

native_version = pytest.mark.skipif(
    sklearn.__version__ != "1.8.0", reason="private kernel is pinned to 1.8.0"
)


@native_version
@pytest.mark.parametrize(
    "n,p,mtry,leaf,layout",
    [
        (4, 1, 1.0, 1, "C"),
        (18, 7, "sqrt", 1, "F"),
        (133, 164, 12, 5, "C"),
        (10, 4, 2, 1, "F"),
    ],
)
def test_tree_structure_rng_and_predictions(n, p, mtry, leaf, layout):
    """Compare tree splits, random state and predictions with scikit-learn."""
    rng = np.random.default_rng(19)
    X = np.array(rng.normal(size=(n, p)), order=layout)
    y = rng.normal(size=n)
    query = rng.normal(size=(31, p))
    opts = dict(
        n_estimators=13,
        n_jobs=1,
        min_samples_split=5,
        min_samples_leaf=leaf,
        max_features=mtry,
    )
    py_rng, ref_rng = np.random.RandomState(123), np.random.RandomState(123)
    stock = RandomForestRegressor(**opts, random_state=ref_rng).fit(X, y)
    fast = FastRandomForestRegressor(**opts, random_state=py_rng).fit(X, y)
    assert fast.fast_path_used_
    np.testing.assert_array_equal(
        py_rng.randint(2**31 - 1, size=25), ref_rng.randint(2**31 - 1, size=25)
    )
    assert [tree.random_state for tree in fast.estimators_] == [
        tree.random_state for tree in stock.estimators_
    ]
    for a, b in zip(fast.estimators_, stock.estimators_):
        for field in (
            "threshold",
            "value",
            "feature",
            "children_left",
            "children_right",
            "impurity",
            "weighted_n_node_samples",
            "n_node_samples",
            "missing_go_to_left",
        ):
            np.testing.assert_array_equal(
                getattr(a.tree_, field), getattr(b.tree_, field)
            )
    np.testing.assert_array_equal(
        fast.estimators_samples_, stock.estimators_samples_
    )
    np.testing.assert_array_equal(fast.apply(query), stock.apply(query))
    np.testing.assert_array_equal(fast.predict(query), stock.predict(query))
    np.testing.assert_array_equal(
        fast.feature_importances_, stock.feature_importances_
    )
    assert isinstance(clone(fast), FastRandomForestRegressor)


@pytest.mark.parametrize(
    "case",
    [
        "weights",
        "multiple_outputs",
        "sparse",
        "parallel",
        "pruned",
        "missing_training",
        "limited_depth",
        "other_version",
    ],
)
def test_unadmitted_fits_delegate_to_sklearn(case, monkeypatch):
    """Delegate unsupported training cases to the standard estimator."""
    rng = np.random.default_rng(11)
    X, y = rng.normal(size=(20, 5)), rng.normal(size=20)
    opts = dict(n_estimators=7, n_jobs=1, random_state=37)
    weight = None
    if case == "weights":
        weight = rng.uniform(0.1, 2, len(y))
    elif case == "multiple_outputs":
        y = np.column_stack((y, y**2))
    elif case == "sparse":
        X = csr_matrix(X)
    elif case == "parallel":
        opts["n_jobs"] = 2
    elif case == "pruned":
        opts["ccp_alpha"] = 0.1
    elif case == "limited_depth":
        opts["max_depth"] = 3
    elif case == "missing_training":
        X[0, 2] = np.nan
    else:
        monkeypatch.setattr(sklearn, "__version__", "unsupported-test-version")
    stock = RandomForestRegressor(**opts).fit(X, y, sample_weight=weight)
    fast = FastRandomForestRegressor(**opts).fit(X, y, sample_weight=weight)
    assert not fast.fast_path_used_
    np.testing.assert_allclose(
        fast.predict(X), stock.predict(X), rtol=1e-14, atol=1e-14
    )


@native_version
@pytest.mark.parametrize(
    "case", ["sparse", "list", "object_array", "missing_query"]
)
def test_unadmitted_query_uses_stock_predict(case, monkeypatch):
    """Use standard prediction for queries outside the optimized path."""
    rng = np.random.default_rng(13)
    X, y = rng.normal(size=(20, 4)), rng.normal(size=20)
    opts = dict(n_estimators=7, n_jobs=1, random_state=37)
    fast = FastRandomForestRegressor(**opts).fit(X, y)
    stock = RandomForestRegressor(**opts).fit(X, y)
    assert fast.fast_path_used_
    query = X.copy()
    if case == "sparse":
        query = csr_matrix(query)
    elif case == "list":
        query = query.tolist()
    elif case == "object_array":
        query = query.astype(object)
    else:
        query[0, 2] = np.nan
    expected = stock.predict(query)
    stock_predict = RandomForestRegressor.predict
    calls = []

    def trace(estimator, data):
        calls.append(estimator)
        return stock_predict(estimator, data)

    monkeypatch.setattr(RandomForestRegressor, "predict", trace)
    np.testing.assert_array_equal(fast.predict(query), expected)
    assert calls == [fast]


@native_version
@pytest.mark.parametrize("method", ["QC-RFSC", "SERRF"])
def test_correction_full_and_heldout_parity(method, monkeypatch):
    """Compare Full and held-out fits with the standard forest."""
    from pimqc.processing.correction import regression, serrf
    from pimqc.processing.correction.qc_validation import assign_qc_folds

    rng = np.random.default_rng(47)
    batches = np.repeat(["B1", "B2"], 30)
    order = np.tile(np.arange(30, dtype=float), 2)
    qc = np.tile((np.arange(30) % 3 == 0) | (np.arange(30) == 29), 2)
    frame = pd.DataFrame(rng.lognormal(5.0, 0.35, size=(6, 60)))
    frame.iloc[0, 9] = np.nan
    folds = assign_qc_folds(batches, qc, 3, 41, order_array=order)
    if method == "SERRF":
        module = serrf

        def engine():
            return serrf.SERRFCorrector(
                n_estimators=7,
                n_corr_features=3,
                cv_folds=3,
                random_state=41,
                n_jobs=1,
            )
    else:
        module = regression

        def engine():
            return regression.RegressionCorrector(
                method, rf_n_tree=7, global_seed=41, n_jobs=1
            )

    assert module.RandomForestRegressor is FastRandomForestRegressor
    with monkeypatch.context() as ref_patch:
        ref_patch.setattr(
            module, "RandomForestRegressor", RandomForestRegressor
        )
        reference = engine().fit_transform(
            frame, batches, qc, order, fold_ids=folds
        )
    markers = []
    original_fit = FastRandomForestRegressor.fit

    def observed_fit(self, X, y, sample_weight=None):
        fitted = original_fit(self, X, y, sample_weight)
        markers.append(fitted.fast_path_used_)
        return fitted

    monkeypatch.setattr(FastRandomForestRegressor, "fit", observed_fit)
    actual = engine().fit_transform(frame, batches, qc, order, fold_ids=folds)
    assert markers and all(markers)
    assert actual.keys() == reference.keys()
    heldout_results = 0
    for name in reference:
        full, oof = actual[name]
        ref_full, ref_oof = reference[name]
        pd.testing.assert_frame_equal(full, ref_full, check_exact=True)
        if ref_oof is None:
            assert oof is None
        else:
            heldout_results += 1
            assert np.isfinite(oof.to_numpy()[:, qc]).any()
            pd.testing.assert_frame_equal(oof, ref_oof, check_exact=True)
    assert heldout_results > 0


@native_version
def test_default_rf_imputation_stage_matches_sklearn(monkeypatch):
    """Compare the complete RF imputation stage with scikit-learn."""
    from pimqc import MissingValueImputer
    from pimqc.processing.imputation import rf

    assert rf.RandomForestRegressor is FastRandomForestRegressor
    kwargs = dict(
        r_route_method="RF", rf_n_estimators=7, rf_max_iter=3, global_seed=307
    )
    reference_data = _dataset()
    with monkeypatch.context() as ref_patch:
        ref_patch.setattr(rf, "RandomForestRegressor", RandomForestRegressor)
        stock = MissingValueImputer(reference_data.copy(), **kwargs).fit_full()
    fast = MissingValueImputer(reference_data.copy(), **kwargs).fit_full()
    pd.testing.assert_frame_equal(fast.frame, stock.frame, check_exact=True)
    assert (
        fast.audit["rf_fits"]
        and fast.audit["rf_fits"] == stock.audit["rf_fits"]
    )


def _fit_on_worker(seed):
    """Use the ordinary QC-RFSC model factory from a spawned joblib process."""
    from pimqc.processing.correction.regression import RegressionCorrector

    x = np.arange(18, dtype=float).reshape(-1, 1)
    y = np.sqrt(x.ravel())
    model = RegressionCorrector(
        "QC-RFSC", rf_n_tree=5, model_seed=seed
    )._build_correction_pipeline()
    model.fit(x, y)
    return model.predict(x), model.fast_path_used_


def test_spawned_feature_workers_keep_single_thread_forest():
    """Limit each forest to one thread inside feature workers."""
    from joblib import Parallel, delayed

    seeds = [37, 123]
    serial = [_fit_on_worker(seed) for seed in seeds]
    workers = Parallel(n_jobs=2, backend="loky")(
        delayed(_fit_on_worker)(seed) for seed in seeds
    )
    for (left, flag), (right, expected_flag) in zip(workers, serial):
        assert flag == expected_flag == (sklearn.__version__ == "1.8.0")
        np.testing.assert_array_equal(left, right)
