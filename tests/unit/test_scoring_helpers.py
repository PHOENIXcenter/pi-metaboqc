"""Candidate ranking and named score-weight helpers have stable contracts."""

import numpy as np
import pandas as pd
import pytest

from pimqc.statistics.selection import rank_candidates, selection_margin
from pimqc.statistics.weights import (
    resolve_score_weights,
    score_weight_provenance,
)
from pimqc.config.schema import SignalCorrectorConfig


def test_rank_candidates_applies_score_and_deterministic_tie_breakers() -> None:
    """Rank finite candidates with stable, ordered tie breakers."""
    candidates = pd.DataFrame(
        {
            "method": ["B", "A", "Unavailable"],
            "score": [0.8, 0.8, np.nan],
            "error": [0.2, 0.1, 0.0],
        }
    )

    ranked = rank_candidates(
        candidates,
        score_column="score",
        tie_breakers=(("error", True), ("method", True)),
    )

    assert ranked["method"].tolist() == ["A", "B"]
    assert selection_margin(ranked["score"]) == 0.0


def test_ratio_profile_is_normalized_in_stable_key_order():
    """Normalize named ratio profiles deterministically."""
    result = resolve_score_weights(
        {"technical_precision": 4, "d_ratio": 4, "sample_structure": 3},
        ("technical_precision", "d_ratio", "sample_structure"),
    )
    assert list(result) == [
        "technical_precision",
        "d_ratio",
        "sample_structure",
    ]
    assert result["technical_precision"] == pytest.approx(4 / 11)
    assert sum(result.values()) == pytest.approx(1.0)


def test_provenance_preserves_raw_and_normalized_profiles():
    """Record both user ratios and normalized weights for audit provenance."""
    payload = score_weight_provenance(
        None,
        ("a", "b", "c"),
        defaults={"a": 4, "b": 4, "c": 3},
    )
    assert payload["raw_ratios"] == {"a": 4.0, "b": 4.0, "c": 3.0}
    assert payload["normalized"]["c"] == pytest.approx(3 / 11)
    assert payload["sum"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "profile, error",
    [
        ({"a": -1, "b": 1}, ValueError),
        ({"a": np.nan, "b": 1}, ValueError),
        ({"a": 0, "b": 0}, ValueError),
        ({"a": 1, "c": 1}, ValueError),
        ({"a": True, "b": 1}, TypeError),
    ],
)
def test_invalid_profiles_are_rejected(profile, error):
    """Reject malformed, negative, or incomplete weight profiles."""
    with pytest.raises(error):
        resolve_score_weights(profile, ("a", "b"))


def test_sparse_profile_can_be_explicitly_allowed_and_keeps_zero_keys():
    """Permit intentional zero-weight entries when sparse profiles are
    allowed.
    """
    result = resolve_score_weights({"a": 2}, ("a", "b"), require_all=False)
    assert result == {"a": 1.0, "b": 0.0}


def test_correction_profiles_are_named_and_separate():
    """Expose distinct complete and Full-fallback correction profiles."""
    config = SignalCorrectorConfig()
    assert config.score_weights_complete == {
        "qc_performance": 4.0,
        "heldout_qc_gain": 2.0,
        "oof_consistency": 2.0,
        "sample_structure": 2.0,
    }
    assert config.score_weights_full_fallback == {
        "qc_performance": 4.0,
        "sample_structure": 2.0,
    }


def test_large_finite_ratios_do_not_overflow_normalization():
    """Normalize large finite weight ratios without overflowing their sum."""
    weights = resolve_score_weights({"a": 1e308, "b": 1e308}, ("a", "b"))
    assert weights == {"a": 0.5, "b": 0.5}
