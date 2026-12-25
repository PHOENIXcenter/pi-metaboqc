"""Small real-package RF checks against independent missForest/ranger calls."""

import json

import numpy as np
import pandas as pd
import pytest
import rpy2.robjects as ro

from pimqc import MetaboDataset, MissingValueImputer
from pimqc.processing.imputation.rf import impute_rf
from pimqc.processing.r_backend import run_r_method

from .helpers import require_r_package


def _frame():
    rng = np.random.default_rng(4)
    values = rng.normal(6.0, 0.7, (7, 24))
    values[1, [2, 5, 9]] = np.nan
    values[3, [7, 14]] = np.nan
    return pd.DataFrame(
        values,
        index=[f"F{i}" for i in range(7)],
        columns=[f"S{i}" for i in range(24)],
    )


def _require():
    require_r_package("missForest")
    require_r_package("ranger")
    if not bool(
        ro.r("'backend' %in% names(formals(missForest::missForest))")[0]
    ):
        pytest.skip("Installed missForest lacks the ranger backend")


@pytest.mark.parametrize("iterations,workers", [(1, 1), (4, 1), (2, 2)])
def test_rf_matches_direct_original_ranger_and_preserves_rng(
    iterations, workers
):
    """Match a direct missForest call and restore the R random number state."""
    _require()
    frame = _frame()
    matrix = ro.r.matrix(
        ro.FloatVector(frame.to_numpy().ravel(order="F")), nrow=len(frame)
    )
    direct = ro.r("""function(mat, count, workers) {
        RNGkind("Mersenne-Twister", "Inversion", "Rejection")
        set.seed(123)
        x <- as.data.frame(t(mat))
        invisible(capture.output(fit <- missForest::missForest(
            x, backend="ranger", ntree=7L, maxiter=count,
            mtry=as.integer(floor(sqrt(ncol(x)))), nodesize=c(5L,1L),
            replace=TRUE, parallelize="no",
                num.threads=workers, verbose=FALSE)))
        t(as.matrix(fit$ximp))
    }""")
    expected = np.asarray(direct(matrix, iterations, workers)).copy()
    ro.r('RNGkind("L\'Ecuyer-CMRG"); set.seed(411)')
    before = np.array(ro.r(".Random.seed"), copy=True)
    kind = tuple(ro.r("RNGkind()"))
    result, provenance = run_r_method(
        "RF",
        frame,
        seed=123,
        n_estimators=7,
        max_iter=iterations,
        n_jobs=workers,
    )
    np.testing.assert_array_equal(result.to_numpy(), expected)
    np.testing.assert_array_equal(ro.r(".Random.seed"), before)
    assert tuple(ro.r("RNGkind()")) == kind
    assert result.index.equals(frame.index) and result.columns.equals(
        frame.columns
    )
    assert provenance["package"] == "missForest"
    assert provenance["additional_packages"]["ranger"]["version"]
    assert provenance["r_arguments"]["backend"] == "ranger"
    assert provenance["r_arguments"]["num.threads"] == workers
    details = provenance["diagnostics"]
    assert 1 <= details["iterations"] <= iterations
    assert details["returned_iteration"] == (
        details["iterations"]
        if details["iterations"] == iterations
        else details["iterations"] - 1
    )
    assert details["forest_fits"] == details["iterations"] * 2
    assert details["oob_error_computed"]
    json.dumps(provenance, allow_nan=False)


def test_rf_both_engines_leave_unsupported_axes_and_preserve_supported_r_fit():
    """Check empty axes in both engines and verify the supported R
    predictions.
    """
    _require()
    frame = _frame()
    expanded = frame.copy()
    expanded.loc["empty-feature"] = np.nan
    expanded["empty-sample"] = np.nan
    expected, _ = run_r_method(
        "RF", frame, seed=123, n_estimators=5, max_iter=2
    )
    actual, provenance = run_r_method(
        "RF", expanded, seed=123, n_estimators=5, max_iter=2
    )
    pd.testing.assert_frame_equal(
        actual.loc[frame.index, frame.columns], expected
    )
    for result in [
        actual,
        impute_rf(expanded, n_estimators=5, max_iter=2, global_seed=123),
    ]:
        assert result.loc["empty-feature"].isna().all()
        assert result["empty-sample"].isna().all()
        observed = expanded.notna().to_numpy()
        np.testing.assert_array_equal(
            result.to_numpy()[observed], expanded.to_numpy()[observed]
        )
    assert provenance["diagnostics"]["unsupported_features"] == 1
    assert provenance["diagnostics"]["unsupported_samples"] == 1


def test_rf_public_r_stage_uses_ranger_and_records_auto_eligibility():
    """Confirm ranger provenance and eligibility in a public RF imputation
    run.
    """
    _require()
    log_frame = _frame()
    raw = np.exp2(log_frame) - 1.0
    metadata = pd.DataFrame(
        {
            "Sample Type": ["QC"] * 8 + ["Sample"] * 16,
            "Batch": ["B1"] * 24,
            "Inject Order": np.arange(1, 25),
            "Bio Group": ["QC"] * 8 + ["A"] * 8 + ["B"] * 8,
        },
        index=raw.columns,
    )
    dataset = MetaboDataset.from_tables(raw, metadata)
    result = MissingValueImputer(
        dataset,
        r_route_method="RF",
        r_route_implementation="r",
        s_route_implementation="python",
        rf_n_estimators=5,
        rf_max_iter=2,
        global_seed=123,
        completion_policy="retain",
    ).run_imputation()
    assert result.audit.selected_method == "RF"
    selection = result.audit.metrics["selection"]
    candidate = next(
        row for row in selection["candidate_results"] if row["method"] == "RF"
    )
    assert candidate["eligible_for_auto"] is True
    records = selection["implementation_provenance"]
    assert records and all(row["package"] == "missForest" for row in records)
    assert all(row["r_arguments"]["backend"] == "ranger" for row in records)
    assert {row["phase"] for row in records} >= {"evaluation_mar", "final_mar"}
    observed = raw.notna().to_numpy()
    np.testing.assert_allclose(
        result.data.intensity.to_numpy()[observed],
        raw.to_numpy()[observed],
        rtol=1e-12,
    )
    json.dumps(records, allow_nan=False)
