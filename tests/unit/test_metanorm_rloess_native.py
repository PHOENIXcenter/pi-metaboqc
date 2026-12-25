"""Verify source-defined rLOESS and leakage-free QC validation contracts."""

import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from pimqc.processing.correction import RegressionCorrector, SignalCorrector
from pimqc.processing.correction.rloess import (
    NativeMetaNormRLOESSCorrector,
    RLOESSModel,
)
from pimqc.processing.correction.rloess_kernel import fit_local, window
from tests.correction_fixtures import metanorm_rloess_input as _fixture
from tests.datasets import regression_dataset as _dataset


def test_native_metanorm_rloess_uses_source_contract_without_r(monkeypatch):
    """Apply the current rLOESS settings without initializing the R runtime."""

    def forbidden(*args, **kwargs):
        raise AssertionError("Native rLOESS must not initialize R")

    monkeypatch.setattr(
        "pimqc.processing.correction.rloess.run_r_function", forbidden
    )
    engine = NativeMetaNormRLOESSCorrector()
    frame, batch, qc, order = _fixture()
    folds = np.arange(len(order)) % 3
    full, oof = next(
        iter(
            engine.fit_transform(
                frame, batch, qc, order, fold_ids=folds
            ).values()
        )
    )
    assert np.isfinite(full).all().all()
    assert oof.iloc[:, [0, -1]].isna().all().all()
    assert np.isfinite(oof.iloc[:, 1:-1]).all().all()
    parameters = engine.diagnostics["parameters"]
    assert parameters["degree"] == 2
    assert parameters["family"] == "symmetric"
    assert parameters["span_selection"] == "gcv"
    assert parameters["iterations"] == 4
    assert engine.provenance["implementation"] == "python"


def test_oof_qc_does_not_enter_span_fit_or_center():
    """Exclude held-out responses from span selection, fitting, and
    centering.
    """
    frame, batch, qc, order = _fixture()
    folds = np.arange(len(order)) % 3
    first = NativeMetaNormRLOESSCorrector(random_state=123)
    _, before = next(
        iter(
            first.fit_transform(
                frame, batch, qc, order, fold_ids=folds
            ).values()
        )
    )
    target = 12
    fold = first.diagnostics["fold_assignments"][target]
    changed = frame.copy()
    changed.iloc[:, target] *= 16
    second = NativeMetaNormRLOESSCorrector(random_state=123)
    _, after = next(
        iter(
            second.fit_transform(
                changed, batch, qc, order, fold_ids=folds
            ).values()
        )
    )
    np.testing.assert_allclose(
        before.iloc[:, target] / frame.iloc[:, target],
        after.iloc[:, target] / changed.iloc[:, target],
        rtol=1e-12,
    )
    assert (
        first.diagnostics["selected_spans"][f"fold_{fold}"]
        == (second.diagnostics["selected_spans"][f"fold_{fold}"])
    )


def test_blank_values_do_not_change_nonblank_center_or_predictions():
    """Keep Blank values out of nonblank centering and fitted corrections."""
    frame, batch, qc, order = _fixture()
    qc[-1] = False
    blank = ~qc
    folds = np.where(qc, np.arange(len(order)) % 3, -1)
    first = NativeMetaNormRLOESSCorrector()
    full, oof = next(
        iter(
            first.fit_transform(
                frame, batch, qc, order, blank_mask=blank, fold_ids=folds
            ).values()
        )
    )
    changed = frame.copy()
    changed.iloc[:, -1] = -42.0
    second = NativeMetaNormRLOESSCorrector()
    changed_full, changed_oof = next(
        iter(
            second.fit_transform(
                changed, batch, qc, order, blank_mask=blank, fold_ids=folds
            ).values()
        )
    )
    np.testing.assert_allclose(full.iloc[:, :-1], changed_full.iloc[:, :-1])
    np.testing.assert_allclose(
        oof.iloc[:, :-1], changed_oof.iloc[:, :-1], equal_nan=True
    )
    assert (changed_full.iloc[:, -1] == -42).all()


def test_sparse_qc_is_unavailable_without_native_singular_call(monkeypatch):
    """Reject underdetermined QC designs before entering the native LOESS
    kernel.
    """

    def forbidden(*args, **kwargs):
        raise AssertionError("Underdetermined fit reached native LOESS")

    monkeypatch.setattr(
        "pimqc.processing.correction.rloess.fit_local", forbidden
    )
    with pytest.raises(ValueError, match="five QCs"):
        RLOESSModel().fit(np.arange(4.0), np.arange(4.0))
    model = RLOESSModel(span_selection="fixed", span=0.2)
    with pytest.raises(ValueError, match="five span neighbours"):
        model.fit(np.arange(8.0), np.arange(8.0))


def test_legacy_robust_method_name_is_explicitly_rejected():
    """The retired QC-RLSC robust label is not a public method anymore."""
    with pytest.raises(ValueError):
        SignalCorrector(
            _dataset(), base_est="robust QC-RLSC"
        ).run_signal_correction()


def test_rloess_integer_boundary_matches_reference_neighbour_count():
    """The R neighbourhood tolerance applies only to the neighbour count."""
    assert window(16, 0.4999999715359769) == (8, 1)
    assert window(16, 0.49999) == (7, 1)


@pytest.mark.parametrize(("n_qc", "seed"), [(6, 0), (7, 1), (8, 5)])
def test_rloess_sparse_gcv_returns_supported_training_fit(n_qc, seed):
    """Sparse QC fits stay supported regardless of optimizer search path."""
    x = np.arange(n_qc, dtype=float)
    y = np.random.default_rng(seed).normal(size=n_qc)
    model = RLOESSModel().fit(x, y)
    assert 5 <= model.neighbours_ <= n_qc
    assert model.model_.has_support and np.isfinite(model.gcv_)
    assert np.isfinite(model.predict(x)).all()
    assert np.isnan(model.predict(np.array([-1.0, float(n_qc)]))).all()


def test_rloess_gcv_retries_when_unrestricted_optimum_is_unsupported(
    monkeypatch,
):
    """Retry the supported span interval after an undersized trial window."""
    calls = []

    def select_span(objective, *, bounds, method, options):
        # The first optimum maps to two neighbours. The restricted search then
        # evaluates a six-neighbour fit with full support and residual df.
        span = 0.30 if not calls else 0.75
        value = objective(span)
        calls.append((bounds, span, value))
        return SimpleNamespace(success=True, x=span, fun=value)

    monkeypatch.setattr(
        "pimqc.processing.correction.rloess.minimize_scalar", select_span
    )
    x = np.arange(8, dtype=float)
    y = np.random.default_rng(5).normal(size=x.size)
    model = RLOESSModel().fit(x, y)

    assert len(calls) == 2
    assert calls[0][1] == 0.30 and calls[0][2] == np.finfo(float).max
    assert calls[1][0] == (0.625, 0.95)
    assert calls[1][1] == 0.75 and np.isfinite(calls[1][2])
    assert model.restricted_search_
    assert model.neighbours_ == 6
    assert model.model_.has_support and np.isfinite(model.gcv_)
    assert np.isfinite(model.predict(x)).all()


def test_rloess_supports_rank_deficient_metanorm_reference_window():
    """Reproduce the reference GCV minimum for tutorial Feat-285, batch 3."""
    x = np.array(
        [5, 12, 21, 32, 43, 50, 59, 67, 74, 84, 93, 100, 111, 125, 141, 157]
    )
    y = np.array(
        [
            11.068869784128305,
            11.2079463655936,
            4.198798041528975,
            11.108581939973684,
            10.998010537374872,
            11.083214083744686,
            11.256791185556912,
            11.136303934124106,
            11.070860083970729,
            11.092211941621947,
            11.137689898457964,
            11.178188186241401,
            10.936805518908287,
            6.5674018725085865,
            10.793738531828158,
            10.942123448999707,
        ]
    )
    model = RLOESSModel().fit(x, y)
    assert model.neighbours_ == 6
    assert model.model_.rank_deficient and model.model_.has_support
    assert model.gcv_ == pytest.approx(0.762942197195212, rel=1e-9)


def test_rloess_rejects_final_vertex_with_no_weighted_observations():
    """A finite global trace alone cannot establish local support."""
    x = np.arange(25.0)
    y = np.random.default_rng(0).normal(size=x.size)
    y[:6] *= 1e4
    trial = fit_local(x, y, *window(len(x), 0.2), iterations=4)
    assert trial.trace < len(x) - 1e-8
    assert not trial.has_support
    with pytest.raises(ValueError, match="final local support"):
        RLOESSModel(span_selection="fixed", span=0.2).fit(x, y)


def test_metanorm_unavailable_oof_never_scores_full_fit():
    """Keep full-model fits from replacing unavailable held-out QC evidence."""
    processor = SignalCorrector(_dataset(), base_est="MetaNorm-rLOESS")
    result = processor.run_signal_correction()
    selection = result.audit.metrics["selection"]
    assert selection["selected_label"] == "MetaNorm-rLOESS"
    assert selection["validation"]["evaluation_basis"] == "unavailable"
    assert not selection["validation"]["eligible_for_auto"]


def test_sparse_real_qc_regressions_survive_in_separate_process():
    """Both actual failure geometries previously corrupted the native heap."""
    code = """
import numpy as np
import pandas as pd
from pimqc.processing.correction.rloess import NativeMetaNormRLOESSCorrector
cases = [
    ([1, 7, 13, 19, 25],
     [14.9140966474, 15.1951918840, 15.0884844857,
      15.1207932530, 15.2031730265]),
    ([11, 46, 94, 106, 118, 169],
     [8.7531195664, 8.5337729501, 9.2262977471,
      9.5675112376, 9.5867415504, 8.5589307647]),
]
for x, y in cases:
    frame = pd.DataFrame([np.exp2(y)])
    engine = NativeMetaNormRLOESSCorrector(cv_folds=3)
    engine.fit_transform(frame, np.repeat("B", len(x)),
                         np.ones(len(x), bool), np.asarray(x, float))
print("SURVIVED")
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "SURVIVED" in result.stdout


def test_worker_failure_is_propagated_and_process_is_disposed(monkeypatch):
    """Propagate native worker failures and discard the failed process."""
    disposed = []

    class FailedWorker:
        def submit(self, *args, **kwargs):
            return self

        def result(self):
            raise RuntimeError("native worker exited unexpectedly")

        def shutdown(self, **kwargs):
            disposed.append(kwargs)

    monkeypatch.setattr(
        "pimqc.processing.correction.rloess.ProcessPoolExecutor",
        lambda **kwargs: FailedWorker(),
    )
    with pytest.raises(RuntimeError, match="native worker exited"):
        NativeMetaNormRLOESSCorrector().fit_transform(*_fixture())
    assert disposed == [{"wait": False, "kill_workers": True}]


def test_native_worker_does_not_replace_joblib_regression_pool():
    """AUTO runs native robust between other joblib-based candidates."""
    data = _fixture()
    params = {"n_jobs": 2, "cv_folds": 3, "regression_backend": "loky"}
    before = RegressionCorrector("QC-SVR", **params).fit_transform(*data)
    NativeMetaNormRLOESSCorrector(cv_folds=3).fit_transform(*data)
    after = RegressionCorrector("QC-SVR", **params).fit_transform(*data)
    for stage in before:
        for left, right in zip(before[stage], after[stage]):
            np.testing.assert_array_equal(left, right)
