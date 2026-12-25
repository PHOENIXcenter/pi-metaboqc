"""Production R regression adapters against their installed reference
packages.
"""

import numpy as np
import pandas as pd
import pytest
import rpy2.robjects as ro

from pimqc.processing.correction.regression_reference import (
    predict_r_regression,
)

from .helpers import require_r_package


def _source() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    n = 20
    order = np.arange(n, dtype=float)
    qc = np.zeros(n, dtype=bool)
    qc[::2] = True
    blank = np.zeros(n, dtype=bool)
    blank[1] = True
    values = np.vstack(
        [
            100.0 * np.exp(0.015 * order),
            80.0 * np.exp(-0.01 * order),
        ]
    )
    values[0, 5] = np.nan
    frame = pd.DataFrame(values, index=["F1", "F2"])
    return frame, order, qc, blank


def test_qc_rlsc_calls_qcrlscr_public_worker() -> None:
    """The ordinary R QC-RLSC route matches qcrlscR's divide worker."""
    require_r_package("qcrlscR")
    frame, order, qc, blank = _source()
    result, provenance = predict_r_regression(
        frame,
        np.zeros(frame.shape[1], dtype=int),
        order,
        qc,
        blank,
        "QC-RLSC",
        {"rlsc_span_selection": "fixed", "loess_span": 0.75},
    )
    target = np.arange(frame.shape[1])
    direct = ro.r(
        """
        function(values, cls) {
            z <- data.frame(value=as.numeric(values))
            as.numeric(qcrlscR::qc.rlsc(
                z, cls, method='divide', opti=FALSE,
                span=.75, degree=2)[, 1]
            )
        }
        """
    )(
        ro.FloatVector(frame.iloc[0].to_numpy()[target]),
        ro.StrVector(
            np.where(
                qc[target], "QC", np.where(blank[target], "Blank", "Sample")
            )
        ),
    )
    raw = frame.iloc[0].to_numpy(dtype=float)
    qc_mean = np.nanmean(raw[qc & ~blank])
    expected = np.full(raw.shape, np.nan)
    expected[~blank] = (
        raw[~blank] * qc_mean / np.asarray(direct, dtype=float)[~blank]
    )
    expected[blank] = np.nan
    np.testing.assert_allclose(
        result.iloc[0].to_numpy(dtype=float),
        expected,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    assert provenance["package"] == "qcrlscR"
    assert provenance["package_version"] == "0.1.3"
    assert provenance["function"] == "qcrlscR::qc.rlsc"


@pytest.mark.parametrize("n_qc", [4, 5])
def test_qcrlscr_degenerate_neighbourhood_is_missing_with_feature_diagnostics(
    n_qc,
):
    """Record per-feature fit failures when a LOESS neighbourhood is
    degenerate.
    """
    require_r_package("qcrlscR")
    order = np.arange(n_qc, dtype=float)
    frame = pd.DataFrame([100 + order + np.sin(order)], index=["F1"])
    result, provenance = predict_r_regression(
        frame,
        np.repeat("B", n_qc),
        order,
        np.ones(n_qc, bool),
        np.zeros(n_qc, bool),
        "QC-RLSC",
        {"rlsc_span_selection": "fixed", "loess_span": 0.05},
    )
    assert result.isna().all().all()
    record = provenance["diagnostics"]["features"][0]
    assert record["status"] == "fit_failed"
    assert record["training_qc_count"] == n_qc
    assert record["error"] or record.get("invalid_baseline_count") == n_qc
    assert record["error"] or provenance["warnings"]


def test_qc_rlsc_adapter_orders_detached_rows_by_injection_order() -> None:
    """The source adapter is invariant to the caller's column permutation."""
    require_r_package("qcrlscR")
    frame, order, qc, blank = _source()
    permutation = np.array(
        [7, 0, 19, 3, 12, 1, 18, 5, 10, 2, 17, 4, 14, 6, 16, 8, 15, 9, 13, 11]
    )
    shuffled = frame.iloc[:, permutation]
    shuffled_order = order[permutation]
    shuffled_qc = qc[permutation]
    shuffled_blank = blank[permutation]
    result, _ = predict_r_regression(
        shuffled,
        np.zeros(shuffled.shape[1], dtype=int),
        shuffled_order,
        shuffled_qc,
        shuffled_blank,
        "QC-RLSC",
        {"rlsc_span_selection": "fixed", "loess_span": 0.75},
    )

    sorted_pos = np.argsort(shuffled_order, kind="stable")
    target_sorted = sorted_pos
    direct = ro.r(
        """
        function(values, cls) {
            z <- data.frame(value=as.numeric(values))
            as.numeric(qcrlscR::qc.rlsc(
                z, cls, method='divide', opti=FALSE,
                span=.75, degree=2)[, 1]
            )
        }
        """
    )(
        ro.FloatVector(shuffled.iloc[0].to_numpy()[target_sorted]),
        ro.StrVector(
            np.where(
                shuffled_qc[target_sorted],
                "QC",
                np.where(shuffled_blank[target_sorted], "Blank", "Sample"),
            )
        ),
    )
    raw_sorted = shuffled.iloc[0].to_numpy(dtype=float)[target_sorted]
    qc_mean = np.nanmean(
        shuffled.iloc[0].to_numpy(dtype=float)[shuffled_qc & ~shuffled_blank]
    )
    expected_sorted = raw_sorted * qc_mean / np.asarray(direct, dtype=float)
    expected_sorted[shuffled_blank[target_sorted]] = np.nan
    expected = np.full(shuffled.shape[1], np.nan)
    expected[target_sorted] = expected_sorted
    np.testing.assert_allclose(
        result.iloc[0].to_numpy(dtype=float),
        expected,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )

    # Blank magnitude is not used by qc.rlsc: only rows labelled QC enter the
    # LOESS fit and QC centering mean.  The adapter still returns Blank as NA
    # so the production correction layer can restore the original value.
    altered = shuffled.copy()
    altered.iloc[0, shuffled_blank] = 1e-12
    altered_result, _ = predict_r_regression(
        altered,
        np.zeros(altered.shape[1], dtype=int),
        shuffled_order,
        shuffled_qc,
        shuffled_blank,
        "QC-RLSC",
        {"rlsc_span_selection": "fixed", "loess_span": 0.75},
    )
    np.testing.assert_allclose(
        result.to_numpy(dtype=float)[:, ~shuffled_blank],
        altered_result.to_numpy(dtype=float)[:, ~shuffled_blank],
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_qc_rfsc_stat_target_global_preserves_endpoint_contract() -> None:
    """The strict R route calls the global internal statTarget worker."""
    require_r_package("statTarget")
    n = 8
    order = np.arange(n, dtype=float)
    qc = np.array([True, True, False, True, False, True, True, True])
    blank = np.array([False, False, True, False, False, False, False, False])
    values = np.vstack(
        [
            100.0 + 0.8 * order,
            80.0 + 0.4 * order,
        ]
    )
    frame = pd.DataFrame(values, index=["F1", "F2"])
    result, provenance = predict_r_regression(
        frame,
        np.repeat("B1", n),
        order,
        qc,
        blank,
        "QC-RFSC",
        {"rfsc_mode": "statTarget-global", "rf_n_tree": 20},
    )
    assert provenance["package"] == "statTarget"
    assert (
        provenance["function"]
        == "statTarget::REGfit (internal shiftCor worker)"
    )
    assert np.isnan(result.iloc[0, 2])
    assert np.isfinite(result.iloc[:, ~blank].to_numpy(dtype=float)).any()


def test_qc_rfsc_stat_target_global_matches_shiftcor_imputation_boundary() -> (
    None
):
    """A missing QC is completed only for REGfit, then remains unavailable in
    output.
    """
    require_r_package("statTarget")
    n = 10
    order = np.arange(n, dtype=float)
    qc = np.array(
        [True, True, False, True, False, True, True, False, True, True]
    )
    blank = np.zeros(n, dtype=bool)
    values = np.vstack([100.0 + 0.8 * order, 80.0 + 0.4 * order])
    values[0, 3] = np.nan  # one QC response is missing in the raw feature trace
    frame = pd.DataFrame(values, index=["F1", "F2"])
    result, provenance = predict_r_regression(
        frame,
        np.repeat("B1", n),
        order,
        qc,
        blank,
        "QC-RFSC",
        {"rfsc_mode": "statTarget-global", "rf_n_tree": 20},
    )
    assert provenance["package"] == "statTarget"
    assert provenance["diagnostics"]["temporary_imputation"].startswith(
        "impute::impute.knn"
    )
    # The low-level adapter returns the temporary REGfit baseline. The
    # production RegressionCorrector restores this raw missing cell after
    # multiplying the baseline back into the original intensity matrix.
    assert np.isfinite(result.iloc[0, 3])
    assert np.isfinite(result.iloc[1].to_numpy(dtype=float)).any()


def test_numpy_direct_loess_matches_r_trace_fits_and_span_selection():
    """Compare fitted curves, smoother traces, and GCV spans with R."""
    from pimqc.processing.correction.loess_gcv import (
        loess_gcv,
        select_loess_span,
    )

    require_r_package("qcrlscR")
    x = np.arange(1.0, 17.0)
    y = 100 + 2 * x + 4 * np.sin(x)
    direct = ro.r("""function(x,y,sp) {
        m <- loess(y~x,span=sp,degree=2,control=loess.control(surface="direct"))
        c(m$trace.hat,m$fitted)
    }""")
    for span in (0.5, 0.75, 0.9):
        expected = np.asarray(
            direct(ro.FloatVector(x), ro.FloatVector(y), span)
        )
        _, fitted, trace = loess_gcv(x, y, span, 2)
        np.testing.assert_allclose(fitted, expected[1:], rtol=1e-11, atol=1e-11)
        assert abs(trace - expected[0]) < 1e-10
    reference = ro.r("""function(x,y) {
        m <- get("loess_gcv",asNamespace("qcrlscR"))(x,y,degree=2)
        m$pars$span
    }""")
    selected, _ = select_loess_span(x, y)
    assert (
        abs(
            selected - float(reference(ro.FloatVector(x), ro.FloatVector(y))[0])
        )
        < 2e-4
    )


def test_masscleaner_svr_complete_adapter_preserves_na_blank_and_qc_support():
    """Check the R SVR adapter on original missing cells, Blanks, and supported
    QCs.
    """
    require_r_package("masscleaner")
    require_r_package("massdataset")
    n = 18
    order = np.arange(1.0, n + 1)
    qc = np.zeros(n, bool)
    qc[[0, 2, 4, 6, 8, 10, 12, 14, 17]] = True
    blank = np.zeros(n, bool)
    blank[5] = True
    values = np.vstack(
        [100 + 0.3 * order + np.sin(order), 80 + 0.4 * order + np.cos(order)]
    )
    values[0, 7] = np.nan
    values[1, 4] = np.nan
    frame = pd.DataFrame(values, index=["F1", "F2"])
    result, provenance = predict_r_regression(
        frame,
        np.repeat("B", n),
        order,
        qc,
        blank,
        "QC-SVR",
        {"r_threads": 1, "_original_qc_mask": qc.tolist()},
    )
    assert provenance["package"] == "masscleaner"
    assert np.isnan(result.iloc[0, 7]) and np.isnan(result.iloc[1, 4])
    assert result.iloc[:, blank].isna().all().all()
    supported = np.isfinite(values) & (~blank)[None, :]
    assert np.isfinite(result.to_numpy()[supported]).all()


def test_svr_intra_stage_preserves_masscleaner_median_anchor():
    """Verify the intra-batch SVR scale against the QC median used by
    massCleaner.
    """
    from pimqc.processing.correction.regression import RegressionCorrector

    require_r_package("masscleaner")
    require_r_package("massdataset")
    n = 12
    order = np.arange(1.0, n + 1)
    qc = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1], bool)
    values = 50 + order + np.sin(order)
    values[-1] = 120
    frame = pd.DataFrame([values], index=["F1"])
    direct = ro.r("""function(v,q) {
        ids<-paste0('S',seq_along(v))
        x<-matrix(v,nrow=1,dimnames=list('F1',ids))
        object<-massdataset::create_mass_dataset(
            expression_data=as.data.frame(x),
            sample_info=data.frame(sample_id=ids,class=ifelse(q,'QC','Subject'),
                                   batch='B',injection.order=seq_along(v)),
            variable_info=data.frame(variable_id='F1'))
        ans<-masscleaner::normalize_data(object,method='svr',multiple=1,threads=1)
        as.numeric(massdataset::extract_expression_data(ans)[1,ids])
    }""")
    expected = np.asarray(
        direct(ro.FloatVector(values), ro.BoolVector(qc))
    ).copy()
    assert not np.isclose(np.mean(values[qc]), np.median(values[qc]))
    for implementation in ["r", "python"]:
        engine = RegressionCorrector(
            "QC-SVR", implementation=implementation, n_jobs=1, r_threads=1
        )
        full, _ = engine.fit_transform(
            frame, np.repeat("B", n), qc, order, fold_ids=np.full(n, -1)
        )["Intra-batch corrected"]
        np.testing.assert_allclose(
            full.iloc[0], expected, rtol=1e-5, atol=1e-5, err_msg=implementation
        )
