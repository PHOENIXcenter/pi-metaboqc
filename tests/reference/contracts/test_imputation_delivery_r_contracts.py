"""Exercise R imputation scoring, delivery and replay with simulated fits."""

import numpy as np
import pandas as pd
import pytest

from pimqc import MetaboDataset, MissingValueImputer
from pimqc.processing.r_backend import RImputationFitError
from tests.imputation_checks import check_qrilc_routing as _check_qrilc_routing
from tests.imputation_fixtures import complete_dataset as _complete_dataset
from tests.imputation_fixtures import donor_dataset as _data
from tests.imputation_fixtures import role_aware_design as _design
from tests.reference.contracts.imputation_fixtures import (
    _dataset_with_missing_values,
)


def test_r_partial_predictions_and_median_fallback_share_the_nrmse(monkeypatch):
    """Include both R predictions and median replacements in the same NRMSE."""
    engine = MissingValueImputer(
        _complete_dataset(),
        implementation="r",
        mar_method="Auto",
        completion_min_observed=2,
    )
    frame = engine.frame
    logged = np.log2(frame + 1)
    sample_names = frame.columns.get_level_values("Sample Name")
    held = pd.DataFrame(False, index=frame.index, columns=frame.columns)
    held.loc["F0", sample_names == "s1"] = True
    held.loc["F1", sample_names == "q1"] = True
    engine._evaluation_mask = held
    engine._imputation_phase = "evaluation_mar"
    engine._implementation_provenance = []
    calls = []

    def partial_r_fit(method, training, *, seed=None, **kwargs):
        calls.append(method)
        output = training.copy()
        for row, column in zip(*np.where(training.isna().to_numpy())):
            output.iat[row, column] = (
                np.inf if training.index[row] == "F1" else np.log2(3.0)
            )
        return output, {
            "implementation": "r",
            "method": method,
            "function": f"pcaMethods::{method}",
            "seed": seed,
        }

    monkeypatch.setattr(
        "pimqc.processing.r_backend.run_r_method", partial_r_fit
    )
    monkeypatch.setattr(
        MissingValueImputer,
        "impute_by_bpca",
        lambda *_args, **_kwargs: pytest.fail(
            "Python BPCA must not replace R BPCA."
        ),
    )
    metrics, truth, predicted = engine._evaluate_imputation_candidate(
        logged,
        logged.index,
        logged.columns,
        "BPCA",
    )

    expected = np.sqrt(np.mean((truth - predicted) ** 2)) / np.ptp(truth)
    assert calls == ["BPCA", "BPCA"]
    assert metrics["status"] == "ok"
    assert metrics["implementation"] == "r"
    assert metrics["NRMSE_Total"] == pytest.approx(expected)
    assert metrics["numerical_domain"]["native_count"] == 1
    assert metrics["numerical_domain"]["fallback_count"] == 1
    assert metrics["numerical_domain"]["predicted_count"] == 2
    assert set(metrics["prediction_source"]) == {"native", "fallback"}


def test_r_fit_failure_scores_the_same_local_median_fallback(monkeypatch):
    """Score the local training median when the simulated R fit fails."""
    engine = MissingValueImputer(
        _complete_dataset(),
        implementation="r",
        mar_method="Auto",
        completion_min_observed=2,
    )
    frame = engine.frame
    logged = np.log2(frame + 1)
    sample_names = frame.columns.get_level_values("Sample Name")
    held = pd.DataFrame(False, index=frame.index, columns=frame.columns)
    held.loc["F0", sample_names == "s1"] = True
    held.loc["F1", sample_names == "q1"] = True
    engine._evaluation_mask = held
    engine._imputation_phase = "evaluation_mar"
    engine._implementation_provenance = []
    engine._block_fit_failures = []

    def failed_r_fit(*_args, **_kwargs):
        raise RImputationFitError("R BPCA fit did not converge.")

    monkeypatch.setattr("pimqc.processing.r_backend.run_r_method", failed_r_fit)
    monkeypatch.setattr(
        MissingValueImputer,
        "impute_by_bpca",
        lambda *_args, **_kwargs: pytest.fail(
            "Python BPCA must not replace R BPCA."
        ),
    )
    metrics, truth, predicted = engine._evaluate_imputation_candidate(
        logged,
        logged.index,
        logged.columns,
        "BPCA",
    )

    expected = np.sqrt(np.mean((truth - predicted) ** 2)) / np.ptp(truth)
    assert metrics["status"] == "ok"
    assert metrics["numerical_domain"]["native_count"] == 0
    assert metrics["numerical_domain"]["fallback_count"] == 2
    assert metrics["NRMSE_Total"] == pytest.approx(expected)
    assert set(metrics["prediction_source"]) == {"fallback"}
    assert any(
        "R BPCA fit did not converge" in record["reason"]
        for record in metrics["numerical_domain"]["block_failures"]
    )


def test_role_pooled_r_kernel_sees_only_same_role_and_qc_pool(monkeypatch):
    """Restrict R inputs to donors with the same role and QC material."""
    engine = MissingValueImputer(
        _data(),
        r_route_method="BPCA",
        implementation="r",
        completion_qc_pool_column="Pool",
    )
    calls = []

    def r_fit(frame, **kwargs):
        calls.append(tuple(frame.columns.get_level_values("Sample Name")))
        return frame.T.fillna(frame.median(axis=1)).T

    monkeypatch.setattr(engine, "_impute_by_r", r_fit)
    engine.fit_full()
    assert sorted(calls) == [("q1", "q2", "q3"), ("s1", "s2", "s3", "s4")]


@pytest.mark.parametrize(
    "scoring,delivery", [("retain", "complete"), ("complete", "retain")]
)
def test_partial_kernel_decision_follows_the_current_phase(
    monkeypatch, scoring, delivery
):
    """Masked validation and original-gap delivery pass independent options to
    the R kernel.
    """

    def adapter(method, training, **options):
        return training.fillna(2.0), {
            "allow_partial": options["allow_partial_predictions"]
        }

    monkeypatch.setattr("pimqc.processing.r_backend.run_r_method", adapter)
    result = MissingValueImputer(
        _dataset_with_missing_values(),
        mar_method="BPCA",
        implementation="r",
        candidate_completion_policy=scoring,
        completion_policy=delivery,
        sim_mask_ratio=0.20,
    ).transform_imputation()
    records = result.audit.metrics["selection"]["implementation_provenance"]
    assert {
        record["allow_partial"]
        for record in records
        if record["phase"] == "evaluation_mar"
    } == {scoring == "complete"}
    assert {
        record["allow_partial"]
        for record in records
        if record["phase"] == "final_mar"
    } == {delivery == "complete"}


def test_auto_mixed_providers_replay_with_original_censoring_evidence(
    monkeypatch,
):
    """Use a Python reconstruction winner and a named R censoring adapter."""
    values, meta, annotations = _design()
    values.loc["F", "qa"] = np.nan
    values.loc["G", "ab"] = np.nan
    data = MetaboDataset.from_tables(values, meta, annotations)
    evidence = [
        {
            "feature": "F",
            "batch": "one",
            "role": "QC",
            "source": "dilution record",
        }
    ]

    def r_method(method, frame, *, seed=None, **kwargs):
        if method in {"BPCA", "RF"}:
            raise RImputationFitError(f"unavailable masked fit for {method}")
        assert method == "QRILC"
        return frame.fillna(1.0), {
            "implementation": "r",
            "method": method,
            "seed": seed,
        }

    monkeypatch.setattr("pimqc.processing.r_backend.run_r_method", r_method)
    auto = MissingValueImputer(
        data,
        implementation="r",
        censoring_evidence=evidence,
        sim_mask_ratio=0.18,
        global_seed=37,
        mask_seed=5,
    ).transform_imputation()
    selection = auto.audit.metrics["selection"]
    replay = selection["replay_config"]
    assert replay["r_route_implementation"] == "python"
    assert replay["s_route_implementation"] == "r"
    assert auto.audit.selected_method in {"KNN", "Median", "LLS"}
    assert auto.data.intensity.at["F", "qa"] == pytest.approx(1.0)
    fixed = MissingValueImputer(data, **replay).transform_imputation()
    pd.testing.assert_frame_equal(
        auto.data.intensity, fixed.data.intensity, check_exact=True
    )
    pd.testing.assert_frame_equal(
        auto.audit.route_entries, fixed.audit.route_entries, check_exact=True
    )


def test_qrilc_fits_all_original_features_and_writes_only_mnar(monkeypatch):
    """Pass all original observations to R and commit only MNAR fills."""

    def patch_kernel(engine, qrilc):
        monkeypatch.setattr(engine, "_impute_by_r", qrilc)

    _check_qrilc_routing("r", monkeypatch, patch_kernel)
