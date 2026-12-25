"""Exercise complete original-R imputation stages and portable audit output."""

import json

import numpy as np
import pandas as pd
import pytest

from pimqc.core import MetaboDataset
from pimqc.processing.imputation import MissingValueImputer
from pimqc.serialization import read_audit_payload, write_audit_payload

from tests.datasets import imputation_dataset as _dataset
from tests.imputation_checks import check_degenerate_tail, check_empty_sample
from .helpers import require_r_package


def test_original_qrilc_degenerate_tail_is_a_numerical_failure():
    """Identify a degenerate QRILC tail as a numerical fit failure."""
    from pimqc.processing.r_backend import RImputationFitError, run_r_method

    require_r_package("imputeLCMD")
    frame = pd.DataFrame(3.0, index=range(5), columns=range(4))
    frame.iat[0, 0] = np.nan
    with pytest.raises(RImputationFitError, match="checkTmvArgs"):
        run_r_method("QRILC", frame, seed=123, allow_partial_predictions=True)


def test_original_r_missing_dependency_has_a_distinct_provider_error(
    monkeypatch,
):
    """Distinguish an unavailable R package from an unsuccessful model fit."""
    from pimqc.processing.r_backend import (
        RBackendUnavailable,
        _METHODS,
        run_r_method,
    )

    monkeypatch.setitem(
        _METHODS["BPCA"], "package", "pimqcUnavailableTestPackage"
    )
    frame = pd.DataFrame([[2.0, np.nan, 3.0], [1.0, 5.0, 7.0]])
    with pytest.raises(
        RBackendUnavailable, match="pimqcUnavailableTestPackage"
    ):
        run_r_method("BPCA", frame, allow_partial_predictions=True)


def test_r_partial_imputation_keeps_good_cells_and_detects_adapter_errors(
    monkeypatch,
):
    """Keep valid predictions and reject malformed output from the R worker."""
    from pimqc.processing.r_backend import (
        RBackendError,
        RImputationFitError,
        _METHODS,
        run_r_method,
    )

    require_r_package("pcaMethods")
    frame = pd.DataFrame([[2.0, np.nan, 3.0], [3.0, 1.0, np.nan]])
    specification = _METHODS["BPCA"]
    monkeypatch.setitem(
        specification,
        "code",
        "function(mat, p) {mat[1L,2L] <- 4; mat[2L,3L] <- Inf; mat}",
    )
    result, _ = run_r_method("BPCA", frame, allow_partial_predictions=True)
    assert result.iat[0, 1] == 4.0
    assert np.isinf(result.iat[1, 2])
    with pytest.raises(RBackendError, match="nonfinite"):
        run_r_method("BPCA", frame)
    for code, reason in [
        ("function(mat, p) {mat[1L,1L] <- 99; mat}", "changed observations"),
        ("function(mat, p) {mat[-1L,,drop=FALSE]}", "output shape"),
        (
            "function(mat, p) {pimqcFunctionDoesNotExist(mat)}",
            "pimqcFunctionDoesNotExist",
        ),
        ("function(mat, p) {solve.default(matrix(1, 2, 3))}", "square"),
    ]:
        monkeypatch.setitem(specification, "code", code)
        with pytest.raises(RBackendError, match=reason) as failure:
            run_r_method("BPCA", frame, allow_partial_predictions=True)
        assert not isinstance(failure.value, RImputationFitError)


def test_minprob_uses_original_r_sampling_parameters(monkeypatch):
    """Observe the normal distributions requested by both implementations."""
    import rpy2.robjects as ro

    require_r_package("imputeLCMD")
    frame = pd.DataFrame(
        [
            [1.0, 2.0, np.nan, 7.0],
            [np.nan, 2.0, 11.0, 9.0],
            [3.0, np.nan, 2.0, 5.0],
            [6.0, 5.0, 8.0, np.nan],
            [50.0, 70.0, np.nan, np.nan],
        ]
    )
    mat = ro.r.matrix(
        ro.FloatVector(frame.to_numpy().ravel("F")), nrow=len(frame)
    )
    trace_draws = ro.r("""function(x) {
        f <- imputeLCMD::impute.MinProb
        env <- new.env(parent=environment(f))
        env$params <- matrix(numeric(), ncol=2)
        env$rnorm <- function(n, mean, sd) {
            env$params <- rbind(env$params, c(mean, sd))
            rep(mean, n)
        }
        environment(f) <- env
        invisible(capture.output(f(x)))
        env$params
    }""")
    original = np.asarray(trace_draws(mat))
    params = []

    class Draws:
        def normal(self, center, sigma, size):
            params.append((center, sigma))
            return np.full(size, center)

    monkeypatch.setattr(np.random, "default_rng", lambda seed: Draws())
    completed = MissingValueImputer.impute_by_minprob(frame)
    np.testing.assert_allclose(params, original, atol=1e-12)
    assert np.isfinite(completed).all().all()
    np.testing.assert_equal(
        completed.to_numpy()[frame.notna()], frame.to_numpy()[frame.notna()]
    )


def test_role_aware_original_qrilc_ignores_unobserved_axes():
    """An unsupported feature or sample cannot change a supported R QRILC
    fit.
    """
    require_r_package("imputeLCMD")
    data = _dataset(False)
    complete = data.intensity.apply(lambda row: row.fillna(row.mean()), axis=1)
    complete.loc["F0", "S1"] = np.nan
    complete.loc["F2", "S2"] = np.nan
    complete.loc["F3", "S3"] = np.nan
    full = complete.copy()
    full.loc["F59", ["S0", "S1", "S2", "S3"]] = np.nan
    full.loc[:, "S0"] = np.nan
    evidence = [
        {"feature": f, "role": "QC", "batch": "B1", "source": "dilution series"}
        for f in complete.index
    ]

    def apply(raw):
        ds = MetaboDataset.from_tables(
            raw,
            data.sample_metadata.reindex(raw.columns),
            data.feature_metadata.reindex(raw.index),
        )
        return MissingValueImputer(
            ds,
            r_route_method="BPCA",
            s_route_method="QRILC",
            implementation="r",
            censoring_evidence=evidence,
            global_seed=18,
            completion_policy="retain",
        ).transform_imputation()

    result = apply(full)
    trimmed = apply(full.drop(index="F59", columns="S0"))
    assert np.isfinite(result.data.intensity.at["F0", "S1"])
    assert (
        result.data.intensity.at["F0", "S1"]
        == trimmed.data.intensity.at["F0", "S1"]
    )
    assert result.data.intensity["S0"].isna().all()
    assert result.data.intensity.loc["F59", ["S1", "S2", "S3"]].isna().all()
    entries = result.audit.route_entries.set_index(["feature", "sample"])
    assert (
        entries.loc[("F0", "S0"), "reason"]
        == "no_observations_in_target_sample"
    )
    assert entries.loc[("F59", "S1"), "reason"] == "no_role_observations"
    assert (
        result.audit.metrics["missingness_routing"]["counts"]["left_censored"]
        == 3
    )
    (record,) = result.audit.metrics["selection"]["implementation_provenance"]
    assert record["method"] == "QRILC"
    assert (record["feature_count"], record["sample_count"]) == (59, 3)


@pytest.mark.parametrize("policy", ["complete", "retain"])
def test_r_qrilc_bad_sample_does_not_discard_neighboring_tail(policy):
    """Isolate a failed QRILC tail while preserving its neighboring fit."""
    require_r_package("imputeLCMD")
    data = _dataset(False)
    engine = MissingValueImputer(data, completion_policy=policy)
    frame = engine.frame.iloc[:, :4].copy()
    frame.iloc[:, 0] = 3.0
    frame.iloc[0, 0] = np.nan
    frame.iloc[1, 1] = np.nan
    engine._implementation_provenance = []
    engine._imputation_phase = "final_mar"
    r = engine._impute_by_r(frame, method="QRILC", global_seed=123)
    python = engine.impute_by_qrilc(
        frame, global_seed=123, constant_extension=policy == "retain"
    )
    for result in (r, python):
        assert np.isfinite(result.iat[1, 1])
        if policy == "complete":
            assert np.isnan(result.iat[0, 0])
        else:
            assert result.iat[0, 0] == 3.0
        np.testing.assert_array_equal(
            result.to_numpy()[frame.notna()], frame.to_numpy()[frame.notna()]
        )


@pytest.mark.parametrize("mixed", [False, True], ids=["bpca", "bpca-qrilc"])
def test_original_r_imputation_stage_roundtrip(
    mixed, tmp_path, monkeypatch
) -> None:
    """Production dispatch reaches original packages and survives R-free IO."""
    require_r_package("pcaMethods")
    if mixed:
        require_r_package("imputeLCMD")
    data = _dataset(mixed)
    result = MissingValueImputer(
        data,
        mar_method="BPCA",
        implementation="r",
        imputation_policy="legacy_routes",
        bpca_max_iter=100,
        global_seed=18,
    ).run_imputation()
    assert not result.audit.skipped
    assert result.audit.selected_method == "BPCA"
    assert np.isfinite(result.data.intensity.to_numpy()).all()
    assert (result.data.intensity.to_numpy() >= 0).all()
    observed = data.intensity.notna().to_numpy()
    np.testing.assert_allclose(
        result.data.intensity.to_numpy()[observed],
        data.intensity.to_numpy()[observed],
        rtol=1e-12,
    )
    pd.testing.assert_index_equal(
        result.data.intensity.index, data.intensity.index
    )
    pd.testing.assert_index_equal(
        result.data.intensity.columns, data.intensity.columns
    )
    provenance = result.audit.metrics["selection"]["implementation_provenance"]
    assert {item["package"] for item in provenance} == (
        {"pcaMethods", "imputeLCMD"} if mixed else {"pcaMethods"}
    )
    assert all(item["package_version"] for item in provenance)
    assert all(item["seed"] == 18 for item in provenance)
    assert {item["phase"] for item in provenance}.issuperset(
        {"evaluation_mar", "final_mar"}
    )
    json.dumps(provenance, allow_nan=False)
    path = write_audit_payload(result.audit, tmp_path / "audit")

    def no_r(*args, **kwargs):
        raise AssertionError("Saved results must not need embedded R")

    monkeypatch.setattr("pimqc.processing.r_backend._load_r", no_r)
    loaded = read_audit_payload(path)
    assert loaded.metrics["selection"]["implementation_provenance"] == (
        provenance
    )


@pytest.mark.parametrize("bound", [None, 4.0])
def test_qrilc_degenerate_tail_respects_censoring_evidence(bound):
    """Check QRILC delivery with and without a documented upper bound."""
    require_r_package("imputeLCMD")
    check_degenerate_tail(bound, "r")


def test_bpca_excludes_empty_sample_before_fit():
    """Exclude unobserved sample columns from the BPCA fit."""
    require_r_package("pcaMethods")
    check_empty_sample("r")
