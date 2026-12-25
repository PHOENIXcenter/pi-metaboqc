"""Verify explicit R imputation dispatch without requiring an R runtime."""

import json
from dataclasses import replace

import numpy as np
import pytest

from pimqc.processing.imputation import MissingValueImputer
from tests.reference.contracts.imputation_fixtures import (
    _dataset_with_missing_values,
)


def test_fixed_python_only_method_uses_python_with_r_preference(
    monkeypatch,
) -> None:
    """KNN has the same fit and backend label under either preference."""

    def unexpected_r(*args, **kwargs):
        pytest.fail("KNN should not initialize R")

    monkeypatch.setattr("pimqc.processing.r_backend.run_r_method", unexpected_r)
    data = _dataset_with_missing_values()
    expected = MissingValueImputer(
        data, mar_method="KNN", implementation="python"
    ).fit_full()
    result = MissingValueImputer(
        data, mar_method="KNN", implementation="r"
    ).fit_full()
    np.testing.assert_array_equal(result.frame, expected.frame)
    selection = result.audit["stage_audit"].metrics["selection"]
    assert selection["requested_implementation"] == "r"
    assert selection["implementation"] == result.implementation == "python"


def test_r_implementation_records_backend_provenance(
    monkeypatch, tmp_path
) -> None:
    """A selected R method remains auditable and preserves matrix labels."""
    data = _dataset_with_missing_values()
    features = data.feature_metadata.copy()
    features.loc["F0", "missingness_type"] = "MNAR"
    intensity = data.intensity.copy()
    intensity.loc["F1", intensity.columns[-1]] = np.nan
    data = type(data).from_tables(
        intensity,
        data.sample_metadata,
        features,
        schema=data.schema,
        context=data.context,
    )
    calls: list[tuple[str, tuple[str, ...]]] = []

    def fake_run_r_method(method, frame, *, seed=None, **parameters):
        calls.append((method, tuple(frame.columns.names)))
        values = frame.copy()
        values = values.apply(lambda row: row.fillna(row.mean()), axis=1)
        return values, {
            "implementation": "r",
            "method": method,
            "package": "test-package",
            "package_version": "0.0",
            "function": "test::function",
            "parameters": parameters,
            "seed": seed,
            "warnings": [],
        }

    monkeypatch.setattr(
        "pimqc.processing.r_backend.run_r_method", fake_run_r_method
    )
    engine = MissingValueImputer(
        data,
        mar_method="BPCA",
        implementation="r",
        sim_mask_ratio=0.05,
        imputation_policy="legacy_routes",
    )
    result = engine.run_imputation()

    assert not result.data.intensity.isna().any().any()
    selection = result.audit.metrics["selection"]
    assert selection["implementation"] == "r"
    assert selection["implementation_provenance"]
    json.dumps(selection["implementation_provenance"], allow_nan=False)
    mar_records = [
        item
        for item in selection["implementation_provenance"]
        if item["phase"] != "final_mnar"
    ]
    assert all(len(item["sample_roles"]) == 1 for item in mar_records)
    methods = {
        item["method"] for item in selection["implementation_provenance"]
    }
    assert methods == {
        "BPCA",
        "QRILC",
    }
    assert calls
    expected_names = ("Batch", "Sample Type", "Inject Order", "Sample Name")
    assert all(name == expected_names for _, name in calls)
    from pimqc.serialization import read_audit_payload, write_audit_payload

    path = write_audit_payload(result.audit, tmp_path / "audit")

    def no_r(*args, **kwargs):
        raise AssertionError("Loading a saved audit must not initialize R")

    monkeypatch.setattr("pimqc.processing.r_backend._load_r", no_r)
    loaded = read_audit_payload(path)
    assert (
        loaded.metrics["selection"]["implementation_provenance"]
        == selection["implementation_provenance"]
    )


@pytest.mark.parametrize("mnar_method", ["Row-wise", "Column-wise", "Global"])
def test_r_preference_uses_python_censoring_heuristics(
    mnar_method, monkeypatch
) -> None:
    """Compare actual censored-cell predictions under either backend
    preference.
    """
    data = _dataset_with_missing_values()
    evidence = [
        {
            "feature": "F0",
            "role": "Subject",
            "batch": str(data.sample_metadata.at["S0", data.schema.batch]),
            "source": "spiked dilution series",
        }
    ]

    def unexpected_r(*args, **kwargs):
        pytest.fail("Neither Median nor this censoring method has an R adapter")

    monkeypatch.setattr("pimqc.processing.r_backend.run_r_method", unexpected_r)
    params = dict(
        mar_method="Median",
        mnar_method=mnar_method,
        censoring_evidence=evidence,
    )
    expected = MissingValueImputer(
        data, implementation="python", **params
    ).fit_full()
    result = MissingValueImputer(data, implementation="r", **params).fit_full()
    selection = result.audit["stage_audit"].metrics["selection"]
    assert selection["s_route_implementation"] == "python"
    assert selection["requested_implementation"] == "r"
    assert result.implementation == "python"
    assert np.isfinite(result.frame.to_numpy()).all()
    np.testing.assert_array_equal(result.frame, expected.frame)


def test_r_failure_never_falls_back_to_native_bpca(monkeypatch) -> None:
    """Explicit R execution errors remain visible to the caller."""
    from pimqc.processing.r_backend import RBackendError

    def fail(*args, **kwargs):
        raise RBackendError("upstream failure")

    monkeypatch.setattr("pimqc.processing.r_backend.run_r_method", fail)
    engine = MissingValueImputer(
        _dataset_with_missing_values(),
        mar_method="BPCA",
        implementation="r",
    )
    with pytest.raises(RBackendError, match="upstream failure"):
        engine.run_imputation()


def test_fixed_r_numerical_failure_uses_declared_delivery(monkeypatch):
    """Apply the configured delivery rule after a numerical BPCA failure."""
    from pimqc.processing.r_backend import RImputationFitError

    def fail(*args, **kwargs):
        raise RImputationFitError("original BPCA singular solve")

    def no_native_fit(*args, **kwargs):
        pytest.fail("Original R BPCA must not be retried with Python BPCA")

    monkeypatch.setattr("pimqc.processing.r_backend.run_r_method", fail)
    data = _dataset_with_missing_values()
    engine = MissingValueImputer(
        data, r_route_method="BPCA", implementation="r"
    )
    monkeypatch.setattr(engine, "impute_by_bpca", no_native_fit)
    result = engine.run_imputation()
    entries = result.audit.route_entries.set_index(["feature", "sample"])
    assert entries.at[("F0", "S0"), "delivery_method"] == "Observed median"
    assert np.isfinite(result.data.intensity.to_numpy()).all()
    records = result.audit.metrics["numerical_domain"]
    final = next(item for item in records if item["phase"] == "final_mar")
    assert (
        final["block_failures"][0]["reason"] == "original BPCA singular solve"
    )


@pytest.mark.parametrize(
    "failure", [RuntimeError("API mismatch"), ValueError("bad input")]
)
def test_fixed_censoring_contract_error_propagates(monkeypatch, failure):
    """Propagate interface errors from a required R censoring method."""

    def fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr("pimqc.processing.r_backend.run_r_method", fail)
    data = _dataset_with_missing_values()
    batch = str(data.sample_metadata.at["S0", data.schema.batch])
    engine = MissingValueImputer(
        data,
        r_route_method="BPCA",
        implementation="r",
        censoring_evidence=[
            {
                "feature": "F0",
                "role": "Subject",
                "batch": batch,
                "source": "spiked dilution series",
            }
        ],
    )
    with pytest.raises(type(failure), match=str(failure)):
        engine.run_imputation()


def test_implementation_runtime_overrides_config(monkeypatch) -> None:
    """Runtime settings take precedence over both config and constructor."""

    def fail(*args, **kwargs):
        raise AssertionError("Python execution must not load R")

    monkeypatch.setattr("pimqc.processing.r_backend.run_r_method", fail)
    engine = MissingValueImputer(
        _dataset_with_missing_values(),
        pipeline_params={
            "MissingValueImputer": {
                "implementation": "r",
                "mar_method": "BPCA",
            }
        },
        implementation="python",
    )
    assert engine.config["implementation"] == "python"
    engine.config["implementation"] = "r"
    result = engine.run_imputation(implementation="python", mar_method="Median")
    assert result.audit.metrics["selection"]["implementation"] == "python"
    assert result.audit.metrics["selection"]["implementation_provenance"] == []


@pytest.mark.parametrize("flag", ["is_logged", "is_scaled"])
def test_r_rejects_transformed_input_before_r_call(flag, monkeypatch) -> None:
    """Never double-transform data already logged or scaled upstream."""
    data = _dataset_with_missing_values()
    data.context = replace(data.context, **{flag: True})

    def no_r(*args, **kwargs):
        raise AssertionError("Invalid input must fail before initializing R")

    monkeypatch.setattr("pimqc.processing.r_backend.run_r_method", no_r)
    with pytest.raises(ValueError, match="unlogged, unscaled"):
        MissingValueImputer(
            data, mar_method="BPCA", implementation="r"
        ).run_imputation()


@pytest.mark.parametrize("value", [-1.0, 0.0, 2000.0, np.inf])
def test_r_linear_reconstruction_uses_stage_policy(value, monkeypatch) -> None:
    """Finite signed draws are repaired; nonfinite inverses remain failures."""

    def fake(method, frame, *, seed=None, **parameters):
        return frame.fillna(value), {"method": method}

    monkeypatch.setattr("pimqc.processing.r_backend.run_r_method", fake)
    engine = MissingValueImputer(
        _dataset_with_missing_values(),
        mar_method="BPCA",
        implementation="r",
        completion_policy="retain",
    )
    monkeypatch.setattr(
        engine,
        "_evaluate_imputation_candidate",
        lambda *args, **kwargs: ({}, np.array([]), np.array([])),
    )
    if value > 1000:
        with pytest.raises(ValueError, match="nonfinite"):
            engine.run_imputation()
    else:
        result = engine.run_imputation()
        expected = engine.dataset.intensity.loc["F0", "S1":].min() / 2
        assert result.data.intensity.loc["F0", "S0"] == pytest.approx(expected)
        domain = result.audit.metrics["numerical_domain"]
        assert domain[-1]["repaired_count"] == 1


@pytest.mark.parametrize("value", [-2.0, np.inf])
def test_r_invalid_observation_fails_before_transformation(
    value, monkeypatch
) -> None:
    """Invalid raw observations must not be converted to fillable NaNs."""
    data = _dataset_with_missing_values()
    intensity = data.intensity.copy()
    intensity.iloc[1, 1] = value

    def no_r(*args, **kwargs):
        raise AssertionError("Invalid observations must not initialize R")

    monkeypatch.setattr("pimqc.processing.r_backend._load_r", no_r)
    with pytest.raises(ValueError, match="nonnegative observed"):
        MissingValueImputer(
            data.with_intensity(intensity),
            mar_method="BPCA",
            implementation="r",
        ).run_imputation()


def test_complete_r_stage_skips_without_initializing_r(monkeypatch) -> None:
    """Valid R selections with no missing values need no installed R."""
    from tests.datasets import regression_dataset as _dataset

    def fail(*args, **kwargs):
        raise AssertionError("Skipped imputation must not load R")

    monkeypatch.setattr("pimqc.processing.r_backend.run_r_method", fail)
    result = MissingValueImputer(
        _dataset(), mar_method="BPCA", implementation="r"
    ).run_imputation()
    assert result.audit.skipped
    assert result.audit.metrics["selection"]["implementation"] == "r"
    assert result.audit.metrics["selection"]["implementation_provenance"] == []
