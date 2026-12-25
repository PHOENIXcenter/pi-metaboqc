"""Frozen scorecards reproduce production selection without refitting
methods.
"""

import copy
import json

import numpy as np
import pandas as pd
import pytest

from pimqc.processing.imputation.analysis import MissingValueImputer
from pimqc.processing.normalization.analysis import DataNormalizer
from pimqc.statistics.sensitivity import (
    analyze_weight_paths,
    analyze_weight_sensitivity,
    build_scorecard,
    reweight_scorecard,
    simplex_weight_grid,
)
from pimqc.statistics.weights import (
    weighted_component_score,
    weighted_component_scores,
)


def _scorecard():
    return build_scorecard(
        pd.DataFrame(
            [
                {"method": "A", "a": 1.0, "b": 0.0, "c": 0.5, "order": 1},
                {"method": "B", "a": 0.0, "b": 1.0, "c": 0.5, "order": 0},
                {"method": "failed", "a": 1.0, "b": 1.0, "c": 1.0, "order": 2},
            ]
        ),
        stage="test",
        profile="full",
        weights={"a": 4, "b": 4, "c": 3},
        eligible_mask=[True, True, False],
        tie_breakers=(("order", True),),
    )


def test_missing_candidate_component_keeps_weight_unless_input_unsupported():
    """Penalize a candidate's missing metric and exclude globally unsupported
    metrics.
    """
    frame = pd.DataFrame(
        {"a": [1.0, 1.0], "b": [1.0, np.nan], "c": [np.nan, 1.0]}
    )
    weights = {"a": 4, "b": 4, "c": 3}
    result = weighted_component_scores(
        frame, weights, supported_components=["a", "b"]
    )
    assert result.tolist() == pytest.approx([1.0, 0.5])
    assert weighted_component_score(
        frame.iloc[1].to_dict(), weights
    ) == pytest.approx(7 / 11)


def test_scorecard_is_json_snapshot_and_preserves_fixed_eligibility_and_ties():
    """Replay a serialized scorecard with frozen eligibility and
    tie-breaking.
    """
    card = _scorecard()
    snapshot = json.loads(json.dumps(card, allow_nan=False))
    original = copy.deepcopy(snapshot)
    result = reweight_scorecard(snapshot)
    assert result["ranking"] == ["B", "A"]
    assert result["margin"] == 0
    assert (
        reweight_scorecard(snapshot, {"a": 1, "b": 0, "c": 0})["winner"] == "A"
    )
    assert snapshot == original
    assert result["candidates"][-1]["eligible"] is False
    assert result["candidates"][-1]["rank"] is None


def test_unsupported_weights_prevent_scoring_without_changing_eligibility():
    """Leave scores undefined when all requested weight falls outside input
    support.
    """
    card = _scorecard()
    card["supported_components"] = ["a", "b"]
    result = reweight_scorecard(card, {"a": 0, "b": 0, "c": 1})
    assert result["status"] == "no_supported_weight"
    assert result["winner"] is None
    assert [item["eligible"] for item in result["candidates"]] == [
        True,
        True,
        False,
    ]
    assert all(item["score"] is None for item in result["candidates"])
    json.dumps(result, allow_nan=False)


def test_vertex_profile_does_not_invent_ratios_for_other_components():
    """Check one-weight paths when a vertex gives the remaining components zero
    mass.
    """
    card = _scorecard()
    card["weight_provenance"]["raw_ratios"] = {"a": 1, "b": 0, "c": 0}
    paths = analyze_weight_paths(card, resolution=5)["paths"]
    assert paths[0]["status"] == "not_evaluated"
    assert paths[0]["reason"] == "other_configured_weights_are_zero"
    assert paths[0]["points"] == []
    assert all(path["status"] == "evaluated" for path in paths[1:])
    # Along b the remaining mass belongs to a, so the declared tie rule
    # switches to B at equal a/b weights, not at an arbitrary renormalization.
    assert [point["winner"] for point in paths[1]["points"]] == [
        "A",
        "A",
        "B",
        "B",
        "B",
    ]


def test_one_weight_intervals_capture_off_grid_switches_and_endpoint_ties():
    """Detect changes of winner between grid points and ties at the
    endpoints.
    """
    frame = pd.DataFrame(
        {
            "method": ["mid", "left", "right", "point", "excluded"],
            "a": [0.56, 0.0, 1.0, 1.0, 2.0],
            "b": [0.56, 1.0, 0.0, -0.1, 2.0],
        }
    )
    # 'point' ties right at the endpoint and wins there by the secondary
    # ordering.
    card = build_scorecard(
        frame,
        stage="normalization",
        profile="full",
        weights={"a": 1, "b": 1},
        eligible_mask=[True, True, True, True, False],
        tie_breakers=[("method", True)],
    )
    path = analyze_weight_paths(card, resolution=2)["paths"][0]
    assert [p["winner"] for p in path["points"]] == ["left", "point"]
    exact = path["continuous_intervals"]
    assert [r["winner"] for r in exact] == ["left", "mid", "right", "point"]
    assert [r["start"] for r in exact] == pytest.approx([0, 0.44, 0.56, 1])
    assert [r["end"] for r in exact] == pytest.approx([0.44, 0.56, 1, 1])


def test_simplex_and_fixed_fourth_weight_slice_include_vertices():
    """Include the appropriate vertices in the full grid and fixed-weight
    slice.
    """
    triangle = simplex_weight_grid(["a", "b", "c"], resolution=2)
    assert len(triangle) == 6
    assert {"a": 1.0, "b": 0.0, "c": 0.0} in triangle
    grid = simplex_weight_grid(
        ["a", "b", "c", "d"], resolution=2, fixed_weights={"d": 3 / 14}
    )
    assert len(grid) == 6
    for point in grid:
        assert point["d"] == 3 / 14
        assert sum(point.values()) == pytest.approx(1.0)
    assert simplex_weight_grid(["a", "b"], fixed_weights={"a": 1}) == [
        {"a": 1.0, "b": 0.0}
    ]


def test_sensitivity_omits_unsupported_axes_and_ineligible_winners():
    """Count winners over supported axes using the original candidate
    eligibility.
    """
    card = _scorecard()
    card["supported_components"] = ["a", "b"]
    result = analyze_weight_sensitivity(card, resolution=2)
    assert result["point_count"] == 3
    assert result["scored_point_count"] == 3
    assert all(point["weights"]["c"] == 0 for point in result["points"])
    assert all(point["winner"] != "failed" for point in result["points"])
    assert result["candidate_summary"][-1]["win_fraction"] == 0
    assert sum(row["win_fraction"] for row in result["candidate_summary"]) == 1
    json.dumps(result, allow_nan=False)


def test_scorecard_missing_values_roundtrip_and_profiles_remain_separate():
    """Preserve missing scores and distinct Full and OOF profiles after
    serialization.
    """
    frame = pd.DataFrame({"method": ["A"], "a": [np.nan], "b": [1.0]})
    full = build_scorecard(
        frame, stage="correction", profile="full", weights={"a": 1, "b": 1}
    )
    oof = build_scorecard(
        frame, stage="correction", profile="oof", weights={"a": 1, "b": 2}
    )
    assert full["candidates"][0]["components"]["a"] is None
    full = json.loads(json.dumps(full, allow_nan=False))
    assert reweight_scorecard(full)["candidates"][0]["score"] == 0.5
    assert reweight_scorecard(oof)["candidates"][0]["score"] == pytest.approx(
        2 / 3
    )


def test_snapshot_is_detached_and_accepts_duplicate_indices():
    """Detach scorecard values from a table whose row labels contain
    duplicates.
    """
    frame = pd.DataFrame(
        {"method": ["A", "B"], "a": [0.8, 0.2], "b": [0.2, 0.8]}, index=[0, 0]
    )
    card = build_scorecard(
        frame, stage="test", profile="full", weights={"a": 1, "b": 1}
    )
    frame.loc[:, "a"] = 0
    assert card["candidates"][0]["components"]["a"] == 0.8
    assert card["candidates"][1]["components"]["a"] == 0.2


def test_unsupported_large_ratio_cannot_underflow_supported_weight():
    """Retain the eligible component's contribution beside an extreme
    unsupported ratio.
    """
    result = weighted_component_score(
        {"a": 0.75, "b": 1.0},
        {"a": 1e-308, "b": 1e308},
        supported_components=["a"],
    )
    assert result == 0.75


def test_frozen_imputation_scores_match_production_and_missing_penalty():
    """Reproduce imputation scores including the penalty for missing candidate
    evidence.
    """
    reference = {
        "NRMSE_Total": 1.0,
        "NRMSE_Low": 1.0,
        "JSD_Total": 1.0,
        "Wasserstein_Normalized": 1.0,
        "Sample_Structure_Score": 1.0,
    }
    complete = {key: 0.25 for key in reference}
    missing = {**complete, "Sample_Structure_Score": np.nan}
    cache = {
        method: (metrics, np.array([]), np.array([]))
        for method, metrics in {
            "A": complete,
            "B": missing,
            "failed": {"status": "failed", "reason": "Imputer fit failed"},
        }.items()
    }
    scored = MissingValueImputer._score_imputation_candidates(cache, reference)
    frozen = reweight_scorecard(
        json.loads(json.dumps(scored.attrs["scorecard"], allow_nan=False))
    )
    for candidate in frozen["candidates"]:
        if candidate["eligible"]:
            expected = scored.loc[
                scored["method"].eq(candidate["method"]), "auto_score"
            ].iloc[0]
            assert candidate["score"] == pytest.approx(expected)
    assert frozen["winner"] == "A"
    assert frozen["candidates"][-1]["eligible"] is False
    assert (
        frozen["candidates"][-1]["ineligibility_reason"] == "Imputer fit failed"
    )
    assert scored.loc[1, "auto_score"] < scored.loc[0, "auto_score"]


def test_default_imputation_reweight_handles_unsupported_components():
    """Replay exact imputation scores when the input lacks a component."""
    reference = {
        "NRMSE_Total": np.nan,
        "NRMSE_Low": np.nan,
        "JSD_Total": 1.0,
        "Wasserstein_Normalized": 1.0,
        "Sample_Structure_Score": 1.0,
    }
    metrics = {**reference, "JSD_Total": 0.2, "Wasserstein_Normalized": 0.3}
    scored = MissingValueImputer._score_imputation_candidates(
        {"A": (metrics, np.array([]), np.array([]))}, reference
    )
    frozen = reweight_scorecard(scored.attrs["scorecard"])
    assert frozen["candidates"][0]["score"] == scored.loc[0, "auto_score"]


def test_normalization_transforms_and_eligibility_ignore_weights():
    """Vary normalization weights while keeping transforms and eligibility
    frozen.
    """
    keys = list(DataNormalizer._AUTO_SCORE_COMPONENT_WEIGHTS)
    records = [
        {
            "method": "ROBUST_LOG_ONLY",
            "status": "ok",
            **dict.fromkeys(keys, 0.5),
        },
        {"method": "TIC", "status": "ok", **dict.fromkeys(keys, 0.5)},
        {
            "method": "MEDIAN",
            "status": "ok",
            **dict.fromkeys(keys, np.nan),
            keys[0]: 0.75,
        },
        {
            "method": "failed",
            "status": "failed",
            "error": "Normalizer fit failed",
            **dict.fromkeys(keys, 1.0),
        },
    ]
    scored = DataNormalizer._score_normalization_candidates(records)
    card = scored.attrs["scorecard"]
    frozen = reweight_scorecard(card)
    assert frozen["winner"] == scored.loc[scored["selected"], "method"].iloc[0]
    assert (
        frozen["candidates"][-1]["ineligibility_reason"]
        == "Normalizer fit failed"
    )
    for candidate in frozen["candidates"]:
        if candidate["eligible"]:
            assert candidate["score"] == pytest.approx(
                scored.loc[
                    scored["method"].eq(candidate["method"]), "auto_score"
                ].iloc[0]
            )
    alternate = dict.fromkeys(keys, 0.0)
    alternate[keys[-1]] = 1.0
    alternate_scored = DataNormalizer._score_normalization_candidates(
        records, alternate
    )
    assert [
        item["eligible"]
        for item in alternate_scored.attrs["scorecard"]["candidates"]
    ] == [True, True, True, False]
    assert alternate_scored.loc[2, "auto_score"] == 0
    assert reweight_scorecard(card, alternate)["winner"] == "ROBUST_LOG_ONLY"


@pytest.mark.parametrize(
    "fixed",
    [{"unknown": 0.5}, {"a": -0.1}, {"a": float("nan")}, {"a": 0.8, "b": 0.3}],
)
def test_invalid_fixed_slice_is_rejected(fixed):
    """Reject fixed weights that cannot define a valid simplex slice."""
    with pytest.raises(ValueError):
        simplex_weight_grid(["a", "b", "c"], fixed_weights=fixed)


def test_batch_scan_matches_scalar_production_scores_ranks_and_ties():
    # Includes exact ties, an ineligible perfect candidate, missing values,
    # unsupported dimensions, and weights with zero supported mass.
    """Compare batched scans with scalar production scoring, ranks, and tie
    resolution.
    """
    card = _scorecard()
    card["candidates"][0]["components"]["c"] = None
    profiles = simplex_weight_grid(card["components"], resolution=8)
    for supported in [card["components"], ["a", "c"]]:
        card["supported_components"] = supported
        scanned = analyze_weight_sensitivity(card, weight_profiles=profiles)
        for profile, point in zip(profiles, scanned["points"]):
            scalar = reweight_scorecard(card, profile)
            assert point["ranking"] == scalar["ranking"]
            assert point["winner"] == scalar["winner"]
            assert point["status"] == scalar["status"]
            for actual, expected in zip(
                point["candidates"], scalar["candidates"]
            ):
                assert actual["score"] == expected["score"]
                assert actual["rank"] == expected["rank"]
                assert "components" not in actual
                assert "tie_break_values" not in actual


def test_step_grid_counts_and_exact_off_grid_baseline():
    """Check grid and path counts while retaining the exact configured
    baseline.
    """
    assert len(simplex_weight_grid(["a", "b", "c"], step=0.01)) == 5151
    assert len(simplex_weight_grid(["a", "b", "c", "d"], step=0.02)) == 23426
    card = _scorecard()  # 4:4:3 intentionally falls between regular grid nodes
    scanned = analyze_weight_sensitivity(card, step=0.02)
    assert scanned["point_count"] == 1326
    assert scanned["baseline"] == reweight_scorecard(card)
    assert not any(
        p["weights"] == scanned["baseline"]["weights"]
        for p in scanned["points"]
    )
    assert (
        sum(r["wins"] for r in scanned["candidate_summary"])
        == scanned["point_count"]
    )
    assert (
        len(analyze_weight_paths(card, step=0.02)["paths"][0]["points"]) == 51
    )


@pytest.mark.parametrize("step", [0, -0.01, 0.03, float("nan"), float("inf")])
def test_invalid_steps_fail_before_allocating_grid(step):
    """Reject invalid grid spacing before constructing the simplex."""
    with pytest.raises(ValueError):
        simplex_weight_grid(["a", "b", "c"], step=step)
