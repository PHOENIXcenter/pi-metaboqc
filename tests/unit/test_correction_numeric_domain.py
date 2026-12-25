"""Correction output, provenance, and fixed-support scoring contracts."""

import numpy as np
import pandas as pd
import pytest

from pimqc.processing.correction import SignalCorrector
from pimqc.processing.correction.algorithms import (
    fit_predict_intra_batch_safely,
)
from tests.correction_fixtures import (
    numeric_domain_dataset as _supported_dataset,
)
from tests.datasets import regression_dataset as _dataset


def test_full_and_oof_domain_policy_precedes_metrics(monkeypatch, tmp_path):
    """Invalid results become missing with plain IDs, not changed MV labels."""
    from pimqc.processing.correction import analysis
    from pimqc.serialization import read_metabo_dataset, write_metabo_dataset

    class Provider:
        def __init__(self, **kwargs):
            pass

        def fit_transform(self, intensity_df, **kwargs):
            result = intensity_df.copy()
            result.iloc[0, 0] = -1
            result.iloc[0, 3] = 0
            result.iloc[1, 4] = np.inf
            result.iloc[2, 5] = -np.inf
            return {"Changed": (result, result.copy())}

    monkeypatch.setattr(analysis, "RegressionCorrector", Provider)
    source = _supported_dataset(with_oof=True, mechanism="MNAR")
    source.feature_metadata["correction_missing_samples"] = pd.Series(
        [("earlier",)] + [()] * 19,
        index=source.feature_metadata.index,
        dtype=object,
    )
    stage = SignalCorrector(source, base_est="QC-SVR").run_signal_correction()
    result = stage.data["Changed"]
    assert result.intensity.isna().sum().sum() == 4
    assert result.feature_metadata.loc["F0", "missingness_type"] == "MNAR"
    assert result.feature_metadata.loc["F0", "correction_missing_samples"] == (
        "earlier",
        "Q0",
        "S2",
    )
    assert result.context.extra_attrs["value_scale"] == "raw_positive"
    assert source.intensity.notna().all().all()
    selected = stage.audit.metrics["selection"]
    domain = selected["numeric_domain"]["Changed"]
    assert domain["full"]["new_missing_count"] == 4
    assert domain["oof"]["new_missing_count"] == 4
    validation = selected["validation"]
    assert validation["score_qc_observed_coverage"] < 1
    assert validation["score_sample_observed_coverage"] < 1
    path = write_metabo_dataset(result, tmp_path / "corrected")
    restored = read_metabo_dataset(path)
    assert tuple(
        restored.feature_metadata.loc["F0", "correction_missing_samples"]
    ) == ("earlier", "Q0", "S2")
    assert restored.context.extra_attrs["value_scale"] == "raw_positive"


def test_explicit_all_invalid_output_is_audited_not_stopped(monkeypatch):
    """Expose invalid explicit-method output in the audit without inventing
    data.
    """
    from pimqc.processing.correction import analysis

    class Provider:
        def __init__(self, **kwargs):
            pass

        def fit_transform(self, intensity_df, **kwargs):
            return {"Invalid": (intensity_df * 0 - 1, None)}

    monkeypatch.setattr(analysis, "RegressionCorrector", Provider)
    result = SignalCorrector(
        _supported_dataset(), base_est="QC-SVR"
    ).run_signal_correction()
    assert result.data["Invalid"].intensity.isna().all().all()
    validation = result.audit.metrics["selection"]["validation"]
    assert validation["eligible_for_auto"] is False


def test_candidate_missing_metric_never_renormalizes_weights():
    """Missing a candidate metric yields zero, not a better partial score."""
    score = SignalCorrector._correction_auto_score
    values = {"qc_performance": 1, "sample_structure": np.nan}
    support = {key: True for key in values}
    assert score(values, support) == pytest.approx(2 / 3)
    assert score(dict(values, sample_structure=0.5), support) == pytest.approx(
        5 / 6
    )
    # A genuinely absent input structure metric is excluded for everyone.
    assert score(
        values, dict(support, sample_structure=False)
    ) == pytest.approx(1)


@pytest.mark.parametrize("support", [(True, True), (True, False)])
def test_score_bar_contributions_match_common_support_score(support):
    """Require displayed component contributions to sum to the common-support
    score.
    """
    values = {
        "qc_performance": 0.75,
        "heldout_qc_gain": 0.6,
        "oof_consistency": 0.8,
        "sample_structure": np.nan,
    }
    weights = {key: 1 for key in values}
    supported = {
        "qc_performance": support[0],
        "heldout_qc_gain": True,
        "oof_consistency": True,
        "sample_structure": support[1],
    }
    effective, components = SignalCorrector._correction_score_payload(
        values,
        weights,
        supported,
    )
    expected = SignalCorrector._correction_auto_score(
        values,
        supported,
        score_weights=weights,
    )
    assert sum(effective.values()) == pytest.approx(1)
    assert sum(
        part["contribution"] for part in components.values()
    ) == pytest.approx(expected)
    assert effective["sample_structure"] == pytest.approx(
        0.25 if support[1] else 0
    )


def test_unsupported_batch_is_preserved_but_excluded_from_metrics(monkeypatch):
    """Retain unsupported batch values while scoring only eligible
    observations.
    """
    from pimqc.processing.correction import analysis

    class Provider:
        def __init__(self, **kwargs):
            pass

        def fit_transform(self, intensity_df, **kwargs):
            return {"Changed": (intensity_df * 0.8, None)}

    monkeypatch.setattr(analysis, "RegressionCorrector", Provider)
    supported = _supported_dataset()
    extra = supported.intensity.copy()
    extra.columns = pd.Index(
        [f"extra_{x}" for x in extra.columns],
        name=supported.intensity.columns.name,
    )
    # An unsupported batch with deliberately different QC dispersion.
    extra *= np.arange(1, extra.shape[1] + 1) ** 3
    metadata = supported.sample_metadata.copy()
    metadata.index = extra.columns
    metadata[supported.schema.batch] = "B2"
    metadata[supported.schema.sample_type] = "Sample"
    metadata.iloc[
        [0, 4, -1], metadata.columns.get_loc(supported.schema.sample_type)
    ] = "QC"
    combined = type(supported).from_tables(
        pd.concat([supported.intensity, extra], axis=1),
        pd.concat([supported.sample_metadata, metadata]),
        supported.feature_metadata,
        schema=supported.schema,
        context=supported.context,
    )
    result = SignalCorrector(
        combined, base_est="QC-SVR"
    ).run_signal_correction()
    pd.testing.assert_frame_equal(
        result.data["Changed"].intensity.loc[:, extra.columns], extra
    )
    candidate = result.audit.candidate_results["QC-SVR"]
    expected = SignalCorrector.calculate_median_qc_rsd(
        supported.annotated_frame()
    )
    assert candidate["final_rsd_full"] == pytest.approx(expected)
    assert candidate["validation"]["score_qc_observed_coverage"] == 1.0
    assert candidate["validation"]["score_sample_observed_coverage"] == 1.0


def test_correction_auto_score_combines_qc_and_oof_dimensions():
    """AUTO combines Full QC performance with held-out and preservation
    evidence.
    """
    technical = SignalCorrector._technical_precision_score(
        1.0, 0.5, (True, True)
    )
    assert technical == pytest.approx(0.75)
    assert SignalCorrector._technical_precision_score(
        -0.2, 0.5, (True, True)
    ) == pytest.approx(0.25)
    values = {
        "qc_performance": 0.6,
        "heldout_qc_gain": 0.4,
        "oof_consistency": 0.8,
        "sample_structure": 0.5,
    }
    support = {key: True for key in values}
    assert SignalCorrector._correction_auto_score(
        values, support
    ) == pytest.approx(0.58)
    # An input-unsupported component is excluded, while a failed candidate
    # component remains a zero contribution under the planned denominator.
    values["heldout_qc_gain"] = np.nan
    support["heldout_qc_gain"] = False
    assert SignalCorrector._correction_auto_score(
        values, support
    ) == pytest.approx(0.625)
    support["heldout_qc_gain"] = True
    assert SignalCorrector._correction_auto_score(
        values, support
    ) == pytest.approx(0.50)


def test_auto_excludes_candidates_without_usable_evidence():
    """Require usable validation evidence before a candidate can win
    selection.
    """
    engine = SignalCorrector(_dataset())
    candidate = {
        "auto_score": 1.0,
        "eval_rsd": 0.0,
        "validation": {"eligible_for_auto": False},
    }
    with pytest.raises(ValueError, match="No correction AUTO candidate"):
        engine._rank_correction_methods({"QC-SVR": candidate})
    valid = {
        "auto_score": 0.0,
        "eval_rsd": 1.0,
        "validation": {"eligible_for_auto": True},
    }
    runner_up = {**valid, "auto_score": 0.1}
    winner = {**runner_up, "runtime_seconds": 1.0}
    assert engine._rank_correction_methods(
        {
            "QC-SVR": candidate,
            "SERRF": valid,
            "TIGER": runner_up,
            "MetaNorm-tGAM": winner,
        }
    ) == ["MetaNorm-tGAM", "TIGER", "SERRF"]


def test_feature_score_retains_input_support_after_candidate_loss():
    """Keep the input feature denominator when a candidate loses QC coverage."""
    source = _dataset().annotated_frame()
    target = source.copy()
    qc = target.columns.get_level_values("Sample Type") == "QC"
    target.loc[:, qc] = np.repeat(
        source.loc[:, qc].mean(axis=1).to_numpy()[:, None], qc.sum(), axis=1
    )
    complete = SignalCorrector.calculate_featurewise_qc_rsd_improvement(
        source, target
    )
    target.iloc[0, 0] = np.nan
    partial = SignalCorrector.calculate_featurewise_qc_rsd_improvement(
        source, target
    )
    assert complete["support_count"] == partial["support_count"] == 20
    assert complete["evaluated_count"] == 20
    assert partial["evaluated_count"] == 19
    assert partial["score"] == pytest.approx(complete["score"] * 19 / 20)


def test_canonical_d_ratio_uses_fixed_positive_support():
    """D-ratio compares QC SD with combined QC/sample dispersion."""
    source = _dataset().annotated_frame()
    target = source.copy()
    qc = target.columns.get_level_values("Sample Type") == "QC"
    target.loc[:, qc] = np.repeat(
        source.loc[:, qc].mean(axis=1).to_numpy()[:, None], qc.sum(), axis=1
    )
    diagnostics = SignalCorrector.calculate_featurewise_d_ratio(source, target)
    assert diagnostics["support_count"] == 20
    assert diagnostics["evaluated_count"] == 20
    assert diagnostics["current_median"] <= diagnostics["baseline_median"]
    assert 0.0 <= diagnostics["score"] <= 1.0

    target.iloc[0, 0] = np.nan
    partial = SignalCorrector.calculate_featurewise_d_ratio(source, target)
    assert partial["support_count"] == diagnostics["support_count"]
    assert partial["evaluated_count"] == 19


def test_regression_prediction_does_not_hide_nonpositive_values():
    """Preserve nonpositive predictions for downstream domain validation."""

    def negative_model(x_train, y_train, x_test):
        return np.full(len(x_test), -2.0)

    x = np.arange(6, dtype=float).reshape(-1, 1)
    full, oof = fit_predict_intra_batch_safely(
        negative_model,
        x,
        np.ones(6),
        x,
        cv_folds=3,
        fold_ids=np.arange(6) % 3,
    )
    assert (full == -2).all()
    assert (oof == -2).all()
