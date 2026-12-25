"""Production output policies stay separate from raw imputation kernels."""

import numpy as np
import pandas as pd
import pytest

from pimqc.processing.imputation import MissingValueImputer
from tests.datasets import regression_dataset as _dataset
from tests.imputation_checks import _skip_evaluation
from tests.imputation_checks import check_qrilc_routing as _check_qrilc_routing


def test_zero_input_is_imputed_and_observations_preserved(monkeypatch):
    """Zero is missing before the skipped-stage check, not after it."""
    data = _dataset()
    intensity = data.intensity.copy()
    intensity.loc["F0", "S0"] = 0
    engine = MissingValueImputer(
        data.with_intensity(intensity), mar_method="Median"
    )
    _skip_evaluation(engine, monkeypatch)
    result = engine.transform_imputation()
    assert not result.audit.skipped
    assert result.data.intensity.loc["F0", "S0"] > 0
    observed = intensity.to_numpy() > 0
    np.testing.assert_array_equal(
        result.data.intensity.to_numpy()[observed],
        intensity.to_numpy()[observed],
    )
    assert result.data.context.extra_attrs["value_scale"] == "raw_positive"


def test_evaluation_floor_uses_only_unmasked_same_role(monkeypatch):
    """An artificially hidden tiny value cannot define its own substitute."""
    engine = MissingValueImputer(
        _dataset(), mar_method="BPCA", completion_policy="retain"
    )
    training = np.log1p(engine.frame) / np.log(2)
    training.loc["F0", engine.actual_data.columns[0]] = np.log2(1.01)
    mask = pd.DataFrame(False, index=training.index, columns=training.columns)
    mask.loc["F0", engine.actual_data.columns[0]] = True
    engine._evaluation_mask = mask
    monkeypatch.setattr(
        engine,
        "_run_mar_method",
        lambda frame, method, seed: frame.fillna(-3.0),
    )
    metrics, _, predicted = engine._evaluate_imputation_candidate(
        training, training.index, training.columns, "BPCA"
    )
    observed = engine.frame.loc["F0", engine.actual_data.columns[1:]]
    expected = np.log1p(observed.min() / 2) / np.log(2)
    assert predicted[0] == pytest.approx(expected)
    assert metrics["numerical_domain"]["repaired_count"] == 1


def test_correction_gaps_do_not_relabel_or_use_mnar_fills(monkeypatch):
    """Two mechanisms can route separately within one feature's old label."""
    data = _dataset(missing=True, mechanism="MNAR")
    intensity = data.intensity.copy()
    intensity.loc["F0", "S1"] = np.nan
    features = data.feature_metadata.copy()
    features["correction_missing_samples"] = [()] * len(features)
    features.at["F0", "correction_missing_samples"] = ("S1",)
    data = data.with_intensity(intensity, feature_metadata=features)
    engine = MissingValueImputer(
        data, mar_method="Median", imputation_policy="legacy_routes"
    )
    _skip_evaluation(engine, monkeypatch)
    monkeypatch.setattr(
        MissingValueImputer,
        "impute_by_qrilc",
        staticmethod(lambda *args, **kwargs: kwargs["df_log"].fillna(1.0)),
    )

    def reconstruct(frame, method, seed):
        # Fixed MNAR fills must never become MAR training evidence.
        assert frame.loc["F0", engine.actual_data.columns[0]] != 1.0
        assert pd.isna(frame.loc["F0", engine.actual_data.columns[0]])
        return frame.fillna(2.0)

    monkeypatch.setattr(engine, "_run_mar_method", reconstruct)
    result = engine.transform_imputation()
    assert result.data.intensity.loc["F0", "S0"] == pytest.approx(1)
    assert result.data.intensity.loc["F0", "S1"] == pytest.approx(3)
    assert result.data.feature_metadata["missingness_type"].eq("MNAR").all()
    assert (
        result.audit.metrics["missingness_routing"][
            "correction_reconstruction_count"
        ]
        == 1
    )


def test_auto_refit_failure_uses_predeclared_local_backup(monkeypatch):
    """A failed production fit uses the same backup assessed by the
    benchmark.
    """
    engine = MissingValueImputer(_dataset(missing=True))
    cache = {
        "BPCA": ({"Auto_Score": 0.9}, np.array([]), np.array([])),
        "Median": ({"Auto_Score": 0.8}, np.array([]), np.array([])),
    }

    def select(*args, **kwargs):
        engine._ranked_imputation_methods = ["BPCA", "Median"]
        return "BPCA", cache

    monkeypatch.setattr(engine, "_select_best_imputation_method", select)
    monkeypatch.setattr(
        engine,
        "_run_mar_method",
        lambda frame, method, seed: frame.fillna(
            np.inf if method == "BPCA" else 2.0
        ),
    )
    result = engine.transform_imputation()
    assert result.audit.selected_method == "BPCA"
    records = result.audit.metrics["selection"]["candidate_results"]
    assert records[0]["final_numerical_domain"]["predicted_count"] == 0
    assert records[0]["selected"]
    assert result.audit.route_entries.delivery_method.eq(
        "Observed median"
    ).all()


def test_candidate_low_nrmse_is_diagnostic_only():
    """The shared total NRMSE endpoint controls reconstruction scoring."""
    reference = {
        "NRMSE_Total": 1,
        "NRMSE_Low": 1,
        "JSD_Total": 1,
        "Wasserstein_Normalized": 1,
        "Sample_Structure_Score": 1,
    }
    metrics = {key: 0.5 for key in reference}
    metrics["Sample_Structure_Score"] = 1
    incomplete = {**metrics, "NRMSE_Low": np.nan}
    result = MissingValueImputer._score_imputation_candidates(
        {
            "complete": (metrics, [], []),
            "incomplete": (incomplete, [], []),
            "failed": ({"status": "failed"}, [], []),
        },
        reference,
    ).set_index("method")
    assert "failed" not in result.index
    assert result.loc["incomplete", "auto_score"] == pytest.approx(
        result.loc["complete", "auto_score"]
    )


def test_auto_candidate_failure_does_not_abort_others(monkeypatch):
    """All candidate benchmarks share one mask and isolate model failures."""
    engine = MissingValueImputer(_dataset(missing=True))
    training = np.log1p(engine.frame) / np.log(2)
    mask_ids = []

    def evaluate(*args, **kwargs):
        mask_ids.append(id(engine._evaluation_mask))
        if kwargs["method"] == "BPCA":
            raise FloatingPointError("synthetic nonfinite failure")
        return (
            {
                "NRMSE_Total": 0.3,
                "NRMSE_Low": 0.3,
                "JSD_Total": 0.2,
                "Wasserstein_Normalized": 0.2,
                "Sample_Structure_Score": 0.9,
            },
            np.array([]),
            np.array([]),
        )

    monkeypatch.setattr(engine, "_evaluate_imputation_candidate", evaluate)
    selected, cache = engine._select_best_imputation_method(
        training, training.index, training.columns
    )
    assert selected != "BPCA"
    assert cache["BPCA"][0]["status"] == "failed"
    assert len(set(mask_ids)) == 1


def test_perseus_kernel_preserves_historical_signed_draws():
    """The old left-shift draw remains available explicitly as Perseus."""
    frame = pd.DataFrame({"sample": [0.01, 0.02, 10, np.nan]})
    result = MissingValueImputer.impute_by_perseus(frame, global_seed=0)
    assert result.iloc[-1, 0] < 0


def test_runner_preserves_failed_candidate_for_dashboard_status_panels(
    monkeypatch, tmp_path
):
    """Both AUTO views receive the status for every attempted candidate."""
    from pimqc.processing.imputation.runner import ImputationStageRunner

    engine = MissingValueImputer(_dataset(missing=True))
    cache = {
        "Median": ({"Auto_Score": 0.8}, np.array([1.0]), np.array([1.0])),
        "BPCA": ({"status": "failed"}, np.array([]), np.array([])),
    }
    monkeypatch.setattr(
        engine,
        "_select_best_imputation_method",
        lambda *args, **kwargs: ("Median", cache),
    )
    result = engine.transform_imputation()
    rendered = []

    def plot(self, results_dict, **kwargs):
        rendered.append(set(results_dict))
        return None

    monkeypatch.setattr(
        "pimqc.processing.imputation.runner.ImputationPlotter."
        "plot_imputation_auto_dashboard",
        plot,
    )
    monkeypatch.setattr(
        "pimqc.processing.imputation.runner.ImputationPlotter."
        "plot_imputation_nrmse_appendix_dashboard",
        plot,
    )
    ImputationStageRunner(engine, tmp_path).render(result)
    assert rendered == [{"Median", "BPCA"}, {"Median", "BPCA"}]
    assert "BPCA" in result.audit.candidate_results


def test_native_default_matches_explicit_python(monkeypatch) -> None:
    """The added selector leaves the default Python scientific path intact."""
    import pandas as pd

    def no_r(*args, **kwargs):
        raise AssertionError("Native imputation must not initialize R")

    monkeypatch.setattr("pimqc.processing.r_backend._load_r", no_r)
    data = _dataset(missing=True)
    default = MissingValueImputer(data, mar_method="Median").run_imputation()
    explicit = MissingValueImputer(
        data, mar_method="Median", implementation="python"
    ).run_imputation()
    pd.testing.assert_frame_equal(
        default.data.intensity, explicit.data.intensity
    )
    assert default.audit.metrics["selection"]["implementation"] == "python"


@pytest.mark.parametrize("value", [-1.0, 0.0, 2000.0, np.inf])
def test_native_qrilc_inverse_uses_stage_policy(value, monkeypatch) -> None:
    """Fixed MNAR production fills use the same declared output policy."""
    data = _dataset(missing=True)
    features = data.feature_metadata.copy()
    features["missingness_type"] = "MNAR"
    data = type(data).from_tables(
        data.intensity,
        data.sample_metadata,
        features,
        schema=data.schema,
        context=data.context,
    )
    monkeypatch.setattr(
        MissingValueImputer,
        "impute_by_qrilc",
        staticmethod(lambda df_log, **kw: df_log.fillna(value)),
    )
    engine = MissingValueImputer(
        data, mar_method="Median", imputation_policy="legacy_routes"
    )
    if value > 1000:
        with pytest.raises(ValueError, match="Fixed S-route.*nonfinite"):
            engine.run_imputation()
    else:
        result = engine.run_imputation()
        expected = data.intensity.loc["F0", "S1":].min() / 2
        assert result.data.intensity.loc["F0", "S0"] == pytest.approx(expected)
        assert (
            result.audit.metrics["numerical_domain"][0]["repaired_count"] == 1
        )


def test_qrilc_fits_all_original_features_and_writes_only_mnar(monkeypatch):
    """Use the full input for native QRILC and commit only MNAR fills."""

    def patch_kernel(engine, qrilc):
        monkeypatch.setattr(
            MissingValueImputer,
            "impute_by_qrilc",
            staticmethod(lambda df_log, **kwargs: qrilc(df_log, **kwargs)),
        )

    _check_qrilc_routing("python", monkeypatch, patch_kernel)
