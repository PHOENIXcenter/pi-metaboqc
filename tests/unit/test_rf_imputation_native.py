"""RF supports reproducible fixed fits and shared-holdout AUTO evaluation."""

import numpy as np
import pandas as pd
import pytest

from pimqc import MetaboDataset, MissingValueImputer
from pimqc.config.schema import MissingValueImputerConfig
from pimqc.processing.imputation.methods import IMPUTATION_METHODS
from pimqc.processing.imputation.rf import (
    impute_numeric_rf,
    impute_rf,
    prepare_rf_frame,
)
from pimqc.serialization import read_audit_payload, write_audit_payload
from tests.imputation_fixtures import rf_imputation_dataset as _dataset


@pytest.mark.parametrize("alias", ["RF", "rf", "missForest", "Random Forest"])
def test_rf_aliases_and_parameters(alias):
    """Resolve RF aliases and validate the native forest configuration."""
    cfg = MissingValueImputerConfig(r_route_method=alias)
    assert cfg.mar_method == "RF"
    assert (cfg.rf_n_estimators, cfg.rf_max_iter, cfg.rf_n_jobs) == (100, 10, 1)
    spec = IMPUTATION_METHODS.resolve(alias)
    assert spec.key == "RF" and spec.supports_auto
    for invalid in [0, -1, True, 1.5]:
        with pytest.raises(ValueError):
            MissingValueImputerConfig(rf_n_estimators=invalid)
        with pytest.raises(ValueError):
            MissingValueImputerConfig(rf_max_iter=invalid)
        with pytest.raises(ValueError):
            MissingValueImputerConfig(rf_n_jobs=invalid)


def test_rf_observed_response_rows_and_sequential_order():
    """Train on observed responses and update missing features in sequence."""
    calls = []

    class Predictor:
        def __init__(self, **kwargs):
            self.seed = kwargs["random_state"]

        def fit(self, x, y):
            calls.append((x.copy(), y.copy(), self.seed))
            self.mean = y.mean()
            return self

        def predict(self, x):
            return np.repeat(self.mean + 1, len(x))

    x = np.array(
        [[1, np.nan, 10], [3, 4, 20], [np.nan, 6, 30], [np.nan, 8, 40]]
    )
    result, details = impute_numeric_rf(
        x, max_iter=1, estimator_factory=Predictor
    )
    assert details["forest_parameters"]["min_samples_leaf"] == 5
    assert details["target_column_count"] == 2 and details["forest_fits"] == 2
    assert details["returned_iteration"] == 1
    np.testing.assert_array_equal(calls[0][1], [4, 6, 8])
    np.testing.assert_array_equal(calls[1][1], [1, 3])
    np.testing.assert_array_equal(calls[1][0][:, 0], [7, 4])
    assert calls[0][2] != calls[1][2]
    np.testing.assert_array_equal(result[~np.isnan(x)], x[~np.isnan(x)])


@pytest.mark.parametrize("cap,expected,returned", [(2, 100, 2), (5, 3, 1)])
def test_rf_rollback_and_iteration_cap(cap, expected, returned):
    """Check which iteration is returned after rollback or a hard iteration
    cap.
    """
    values = iter([3.0, 100.0])

    class Predictor:
        def __init__(self, **kwargs):
            self.value = next(values)

        def fit(self, x, y):
            return self

        def predict(self, x):
            return np.full(len(x), self.value)

    x = np.array([[np.nan, 1], [2, 1], [2, 1]], dtype=float)
    result, details = impute_numeric_rf(
        x, max_iter=cap, estimator_factory=Predictor
    )
    assert result[0, 0] == expected
    assert (
        details["iterations"] == 2 and details["returned_iteration"] == returned
    )


def test_rf_no_unobserved_axes_or_one_feature_fabrication():
    """Keep empty axes and unresolved single-feature gaps in the output."""
    frame = pd.DataFrame(
        [[np.nan, np.nan, np.nan], [1.0, 2.0, np.nan], [2.0, np.nan, np.nan]],
        index=["empty", "f1", "f2"],
        columns=["s1", "s2", "empty"],
    )
    supported, support = prepare_rf_frame(frame)
    assert supported.shape == (2, 2)
    assert (
        support["unsupported_features"] == support["unsupported_samples"] == 1
    )
    result = impute_rf(frame, n_estimators=3, max_iter=1)
    assert result.loc["empty"].isna().all() and result["empty"].isna().all()
    assert np.isfinite(result.loc["f2", "s2"])
    one = frame.loc[["f1"]]
    unfitted = impute_rf(one, n_estimators=3)
    pd.testing.assert_frame_equal(unfitted, one)
    assert unfitted.attrs["rf"]["forest_fits"] == 0
    assert unfitted.attrs["rf"]["unresolved_cells"] == 1


@pytest.mark.parametrize("workers", [1, 2])
def test_rf_stage_preserves_input_replays_and_records_no_auto(
    monkeypatch, tmp_path, workers
):
    """Check fixed native RF execution, replay settings and audit round
    trips.
    """

    def no_r(*args, **kwargs):
        raise AssertionError("Python RF must not load R")

    monkeypatch.setattr("pimqc.processing.r_backend.run_r_method", no_r)
    data = _dataset()
    result = MissingValueImputer(
        data,
        r_route_method="RF",
        rf_n_estimators=3,
        rf_max_iter=2,
        rf_n_jobs=workers,
        sim_mask_ratio=0.2,
    ).transform_imputation()
    observed = data.intensity.notna() & data.intensity.gt(0)
    np.testing.assert_array_equal(
        result.data.intensity.to_numpy()[observed],
        data.intensity.to_numpy()[observed],
    )
    blanks = ["s14", "s29"]
    pd.testing.assert_frame_equal(
        result.data.intensity[blanks], data.intensity[blanks]
    )
    selection = result.audit.metrics["selection"]
    assert selection["selected_method"] == "RF" and not selection["is_auto"]
    assert len(selection["candidate_results"]) == 1
    assert selection["candidate_results"][0]["eligible_for_auto"]
    assert selection["candidate_results"][0]["benchmark_role"] == "production"
    records = selection["rf_fits"]
    assert {r["phase"] for r in records} == {"evaluation_mar", "final_mar"}
    assert all(
        len(r["sample_roles"]) == 1 and r["batches"] == ["B1", "B2"]
        for r in records
    )
    assert all(r["forest_parameters"]["n_jobs"] == workers for r in records)
    assert all(
        r["package_version"] and not r["oob_error_computed"] for r in records
    )
    replay = selection["replay_config"]
    assert replay["rf_n_estimators"] == 3 and replay["rf_max_iter"] == 2
    assert replay["rf_n_jobs"] == workers
    again = MissingValueImputer(data, **replay).transform_imputation()
    pd.testing.assert_frame_equal(result.data.intensity, again.data.intensity)
    restored = read_audit_payload(
        write_audit_payload(result.audit, tmp_path / "rf_audit")
    )
    assert restored.metrics["selection"]["rf_fits"] == records


def test_explicit_candidate_list_can_exclude_rf(monkeypatch):
    """Skip every RF fit when the configured AUTO pool omits RF."""

    def forbidden(*args, **kwargs):
        raise AssertionError("Excluded RF must not be fitted")

    monkeypatch.setattr(
        MissingValueImputer, "impute_by_rf", staticmethod(forbidden)
    )
    result = MissingValueImputer(
        _dataset(), auto_methods=["KNN", "Median"]
    ).transform_imputation()
    selection = result.audit.metrics["selection"]
    assert {r["method"] for r in selection["candidate_results"]} == {
        "KNN",
        "Median",
    }
    assert selection["rf_fits"] == []


def test_rf_competes_in_auto_and_reuses_shared_mask():
    """Compare RF and Median using the same held-out observations."""
    result = MissingValueImputer(
        _dataset(),
        r_route_method="Auto",
        auto_methods=["RF", "Median"],
        mask_sensitivity=True,
        rf_n_estimators=3,
        rf_max_iter=1,
        mask_sensitivity_ratios=[0.15],
        mask_sensitivity_seeds=[17],
    ).run_imputation()
    rf = next(
        r
        for r in result.audit.metrics["selection"]["candidate_results"]
        if r["method"] == "RF"
    )
    assert rf["eligible_for_auto"] and rf["benchmark_role"] == "production"
    table = result.mask_sensitivity["candidates"].set_index("method")
    assert table.loc["RF", "eligible_for_auto"]
    assert table.loc["RF", "held_out"] == table.loc["Median", "held_out"] > 0
    assert table.loc["RF", "predicted"] == table.loc["RF", "held_out"]
    assert np.isfinite(table.loc["RF", "auto_score"])


def test_single_feature_rf_gap_uses_existing_exclusion_policy():
    """Apply the configured sample exclusion when a single feature has a gap."""
    ids = pd.Index(["s0", "s1", "s2", "s3"], name="Sample Name")
    meta = pd.DataFrame(
        {
            "Sample Type": "Sample",
            "Batch": "B1",
            "Inject Order": range(1, 5),
            "Bio Group": "A",
        },
        index=ids,
    )
    values = pd.DataFrame(
        [[10.0, 20.0, 30.0, np.nan]], index=["f1"], columns=ids
    )
    data = MetaboDataset.from_tables(values, meta)
    result = MissingValueImputer(
        data, r_route_method="RF", rf_n_estimators=3
    ).transform_imputation()
    final = [
        r
        for r in result.audit.metrics["selection"]["rf_fits"]
        if r["phase"] == "final_mar"
    ]
    assert final and all(r["forest_fits"] == 0 for r in final)
    assert "s3" not in result.data.intensity.columns
    completion = result.audit.metrics["missingness_routing"]["completion"]
    assert any(row["sample"] == "s3" for row in completion["excluded_samples"])
