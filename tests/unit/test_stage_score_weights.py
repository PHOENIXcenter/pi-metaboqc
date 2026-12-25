"""Stage-level score profile contracts."""

import numpy as np
import pytest

from pimqc.config.schema import (
    DataNormalizerConfig,
    MissingValueImputerConfig,
    SignalCorrectorConfig,
)
from pimqc.processing.correction.analysis import SignalCorrector
from pimqc.config.schema import (
    CORRECTION_COMPLETE_WEIGHTS,
    CORRECTION_FULL_WEIGHTS,
    IMPUTATION_WEIGHTS,
    NORMALIZATION_WEIGHTS,
)
from pimqc.statistics.weights import resolve_score_weights

from pimqc.processing.imputation.analysis import MissingValueImputer
from pimqc.processing.normalization.analysis import DataNormalizer


def test_imputation_accepts_named_top_level_ratio_profile():
    """Apply the explicit three-component imputation ratio profile."""
    reference = {
        "NRMSE_Total": 1.0,
        "NRMSE_Low": 1.0,
        "JSD_Total": 1.0,
        "Wasserstein_Normalized": 1.0,
        "Sample_Structure_Score": 1.0,
    }
    metrics = {key: 0.5 for key in reference}
    scored = MissingValueImputer._score_imputation_candidates(
        {"Median": (metrics, np.array([]), np.array([]))},
        reference,
        score_weights={
            "reconstruction": 4,
            "distribution": 4,
            "sample_structure": 3,
        },
    )
    assert (
        scored.attrs["score_weight_provenance"]["normalized"]["reconstruction"]
        == 4 / 11
    )


def test_normalization_keeps_four_named_components():
    """Retain all four normalization score components under named weights."""
    records = [
        {
            "method": "ROBUST_LOG_ONLY",
            "status": "ok",
            "rle_alignment_change_score": 0.5,
            "variance_stabilization_score": 0.5,
            "qc_structure_change_score": 0.5,
            "sample_structure_score": 0.5,
        }
    ]
    scored = DataNormalizer._score_normalization_candidates(
        records,
        score_weights={
            "rle_alignment_change_score": 4,
            "variance_stabilization_score": 2,
            "qc_structure_change_score": 2,
            "sample_structure_score": 3,
        },
    )
    provenance = scored.attrs["score_weight_provenance"]
    assert set(provenance["normalized"]) == {
        "rle_alignment_change_score",
        "variance_stabilization_score",
        "qc_structure_change_score",
        "sample_structure_score",
    }


def test_default_profiles_share_structure_weight_and_fallback():
    """Configuration exposes the approved profiles without independent copies
    drifting.
    """
    correction = SignalCorrectorConfig()
    imputation = MissingValueImputerConfig()
    normalization = DataNormalizerConfig()
    assert correction.score_weights_complete == dict(
        CORRECTION_COMPLETE_WEIGHTS
    )
    assert correction.score_weights_full_fallback == dict(
        CORRECTION_FULL_WEIGHTS
    )
    assert imputation.score_weights == dict(IMPUTATION_WEIGHTS)
    assert normalization.score_weights == dict(NORMALIZATION_WEIGHTS)
    for profile, structure_key, expected_weight in [
        (correction.score_weights_complete, "sample_structure", 0.2),
        (imputation.score_weights, "sample_structure", 0.2),
        (normalization.score_weights, "sample_structure_score", 0.2),
    ]:
        normalized = resolve_score_weights(profile, tuple(profile))
        assert normalized[structure_key] == pytest.approx(expected_weight)
    assert correction.score_weights_full_fallback == {
        "qc_performance": correction.score_weights_complete["qc_performance"],
        "sample_structure": correction.score_weights_complete[
            "sample_structure"
        ],
    }
    fallback = correction.score_weights_full_fallback
    assert resolve_score_weights(fallback, tuple(fallback)) == pytest.approx(
        {
            "qc_performance": 2 / 3,
            "sample_structure": 1 / 3,
        }
    )
    correction.score_weights_complete["sample_structure"] = 100
    assert (
        SignalCorrectorConfig().score_weights_complete["sample_structure"] == 2
    )


def test_correction_default_score_uses_approved_complete_and_fallback_ratios():
    """Check the canonical correction ratios for OOF scoring and Full
    fallback.
    """
    score = SignalCorrector._correction_auto_score
    complete = {
        "qc_performance": 0.2,
        "heldout_qc_gain": 0.4,
        "oof_consistency": 0.9,
        "sample_structure": 0.8,
    }
    complete_support = {key: True for key in complete}
    assert score(complete, complete_support) == pytest.approx(0.50)
    fallback = {"qc_performance": 0.2, "sample_structure": 0.8}
    assert score(fallback, {key: True for key in fallback}) == pytest.approx(
        0.4
    )


def test_imputation_default_provenance_and_scorecard_match_production():
    """Compare default imputation weights and the total-NRMSE endpoint."""
    reference = dict(
        NRMSE_Total=1.0,
        NRMSE_Low=1.0,
        JSD_Total=1.0,
        Wasserstein_Normalized=1.0,
        Sample_Structure_Score=1.0,
    )
    metrics = dict(
        NRMSE_Total=0.2,
        NRMSE_Low=0.4,
        JSD_Total=0.6,
        Wasserstein_Normalized=0.8,
        Sample_Structure_Score=0.9,
    )
    scored = MissingValueImputer._score_imputation_candidates(
        {"KNN": (metrics, np.array([]), np.array([]))}, reference
    )
    row = scored.iloc[0]
    assert row["auto_score"] == pytest.approx(
        0.4 * row["reconstruction_score"]
        + 0.4 * row["distribution_preservation_score"]
        + 0.2 * row["sample_structure_score"]
    )
    assert scored.attrs["score_weight_provenance"]["raw_ratios"] == dict(
        IMPUTATION_WEIGHTS
    )
    assert scored.attrs["scorecard"]["default_weights"] == {
        "reconstruction": 0.4,
        "distribution": 0.4,
        "sample_structure": 0.2,
    }
    changed_low = dict(metrics, NRMSE_Low=0.99)
    changed = MissingValueImputer._score_imputation_candidates(
        {"KNN": (changed_low, np.array([]), np.array([]))}, reference
    ).iloc[0]
    assert changed["reconstruction_score"] == pytest.approx(
        row["reconstruction_score"]
    )


def test_normalization_default_provenance_and_scorecard_match_production():
    """Compare default normalization weights across scoring, provenance, and
    replay.
    """
    scored = DataNormalizer._score_normalization_candidates(
        [
            {
                "method": "TIC",
                "status": "ok",
                "rle_alignment_change_score": 0.5,
                "variance_stabilization_score": 0.2,
                "qc_structure_change_score": 0.1,
                "sample_structure_score": 0.8,
            }
        ]
    )
    row = scored.iloc[0]
    expected = {
        "rle_alignment_change_score": 0.3,
        "variance_stabilization_score": 0.3,
        "qc_structure_change_score": 0.2,
        "sample_structure_score": 0.2,
    }
    assert row["auto_score"] == pytest.approx(
        sum(row[key] * value for key, value in expected.items())
    )
    assert scored.attrs["score_weight_provenance"]["raw_ratios"] == dict(
        NORMALIZATION_WEIGHTS
    )
    assert scored.attrs["scorecard"]["default_weights"] == pytest.approx(
        expected
    )


def test_demo_toml_and_json_declare_the_same_canonical_stage_profiles():
    """Check that user-facing demo configs carry canonical candidates and
    weights.
    """
    import json
    from importlib.resources import files
    from pimqc.io import load_pipeline_config

    demo = files("pimqc.resources.demo")
    json_config = json.loads(
        demo.joinpath("pipeline_parameters.json").read_text(encoding="utf-8")
    )
    toml_config = load_pipeline_config(
        demo.joinpath("pipeline_parameters.toml")
    )
    for config in [json_config, toml_config]:
        assert config["SignalCorrector"]["score_weights_complete"] == dict(
            CORRECTION_COMPLETE_WEIGHTS
        )
        assert config["SignalCorrector"]["score_weights_full_fallback"] == dict(
            CORRECTION_FULL_WEIGHTS
        )
        assert config["MissingValueImputer"]["score_weights"] == dict(
            IMPUTATION_WEIGHTS
        )
        assert config["DataNormalizer"]["score_weights"] == dict(
            NORMALIZATION_WEIGHTS
        )
        assert "QC-RSC" in config["SignalCorrector"]["auto_methods"]

    # The editable TOML base keeps AUTO pools, score weights, and sensitivity
    # settings in the user-facing layer. Its companion only supplies fit
    # details.
    from pimqc.io.config import _load_toml

    basic = _load_toml(demo.joinpath("pipeline_parameters.toml"))
    advanced_path = demo.joinpath("pipeline_parameters.advanced.toml")
    advanced = _load_toml(advanced_path)
    assert basic["SignalCorrector"]["score_weights_complete"] == dict(
        CORRECTION_COMPLETE_WEIGHTS
    )
    assert basic["SignalCorrector"]["score_weights_full_fallback"] == dict(
        CORRECTION_FULL_WEIGHTS
    )
    assert basic["MissingValueImputer"]["score_weights"] == dict(
        IMPUTATION_WEIGHTS
    )
    assert basic["DataNormalizer"]["score_weights"] == dict(
        NORMALIZATION_WEIGHTS
    )
    assert basic["WeightSensitivity"]["enabled"] is True
    assert (
        basic["SignalCorrector"]["auto_methods"]
        == toml_config["SignalCorrector"]["auto_methods"]
    )
    assert "loess_span" in advanced["SignalCorrector"]
    assert "loess_span" not in basic["SignalCorrector"]
