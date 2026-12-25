"""Continuous patches faithfully depict frozen linear-score winner regions."""

import copy
import json

from matplotlib.path import Path
import numpy as np
import pandas as pd
import pytest

from pimqc.plotting.sensitivity_regions import (
    TERNARY_VERTICES,
    ternary_winner_regions,
)
from pimqc.statistics.sensitivity import build_scorecard, reweight_scorecard


def _card(rows, components=("a", "b", "c"), **kwargs):
    return build_scorecard(
        pd.DataFrame(rows),
        stage="test",
        profile="full",
        weights=dict.fromkeys(components, 1),
        **kwargs,
    )


def _area(vertices):
    x, y = np.asarray(vertices).T
    return abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2


def test_pure_component_winners_partition_triangle_into_equal_regions():
    """Verify equal areas when each candidate wins exactly one pure
    component.
    """
    card = _card(
        [
            {"method": "A", "a": 1, "b": 0, "c": 0},
            {"method": "B", "a": 0, "b": 1, "c": 0},
            {"method": "C", "a": 0, "b": 0, "c": 1},
        ]
    )
    original = copy.deepcopy(card)
    regions = ternary_winner_regions(card)
    full_area = _area(TERNARY_VERTICES)
    assert [r["method"] for r in regions] == ["A", "B", "C"]
    assert [_area(r["vertices"]) / full_area for r in regions] == pytest.approx(
        [1 / 3] * 3
    )
    assert card == original
    json.dumps(regions, allow_nan=False)


def test_fixed_component_score_offset_changes_the_boundary_and_area():
    """Check the shift in a winner boundary when a fourth weight stays fixed."""
    card = _card(
        [
            {"method": "A", "a": 1, "b": 0, "c": 0, "d": 0},
            {"method": "B", "a": 0, "b": 1, "c": 0, "d": 1},
        ],
        components=("a", "b", "c", "d"),
    )
    regions = ternary_winner_regions(card, fixed_weights={"d": 0.25})
    by_method = {row["method"]: row["vertices"] for row in regions}
    full_area = _area(TERNARY_VERTICES)
    # A wins when a-b >= 1/3 in the remaining ternary mass.
    assert _area(by_method["A"]) / full_area == pytest.approx(2 / 9)
    assert sum(_area(row["vertices"]) for row in regions) == pytest.approx(
        full_area
    )
    assert np.max(np.asarray(by_method["A"])[:, 0]) == pytest.approx(1 / 3)


def test_interior_polygon_winners_agree_with_production_reweighting():
    """Compare each region's interior winner with the production scorecard."""
    card = _card(
        [
            {
                "method": "A",
                "a": 0.9,
                "b": None,
                "c": 0.2,
                "d": 0.7,
                "order": 2,
            },
            {"method": "B", "a": 0.2, "b": 0.9, "c": 0.3, "d": 0.2, "order": 1},
            {"method": "C", "a": 0.3, "b": 0.4, "c": 0.9, "d": 0.4, "order": 0},
            {"method": "failed", "a": 1, "b": 1, "c": 1, "d": 1, "order": -1},
        ],
        components=("a", "b", "c", "d"),
        eligible_mask=[True, True, True, False],
        tie_breakers=(("order", True),),
    )
    regions = ternary_winner_regions(card, fixed_weights={"d": 0.2})
    assert "failed" not in [row["method"] for row in regions]
    paths = {row["method"]: Path(row["vertices"]) for row in regions}
    weights = np.random.default_rng(123).dirichlet(np.ones(3), size=60)
    for point in weights:
        actual = reweight_scorecard(
            card, dict(zip(("a", "b", "c", "d"), [*(point * 0.8), 0.2]))
        )
        xy = point @ TERNARY_VERTICES
        matches = [
            name for name, path in paths.items() if path.contains_point(xy)
        ]
        assert matches == [actual["winner"]]


def test_coincident_surfaces_use_frozen_tie_policy_even_if_components_differ():
    """Apply frozen tie rules to score surfaces that coincide on the slice."""
    card = _card(
        [
            {"method": "A", "a": 0, "b": 0, "c": 0, "d": 1, "order": 9},
            {"method": "B", "a": 1, "b": 1, "c": 1, "d": 0, "order": 1},
        ],
        components=("a", "b", "c", "d"),
        tie_breakers=(("order", True),),
    )
    regions = ternary_winner_regions(card, fixed_weights={"d": 0.5})
    assert [row["method"] for row in regions] == ["B"]
    assert _area(regions[0]["vertices"]) == pytest.approx(
        _area(TERNARY_VERTICES)
    )


def test_complete_tie_retains_input_order_and_edge_only_winner_has_no_patch():
    """Honor input order for exact ties and omit regions with zero area."""
    card = _card(
        [
            {"method": "first", "a": 0.5, "b": 0.5, "c": 0.5},
            {"method": "second", "a": 0.5, "b": 0.5, "c": 0.5},
            {"method": "edge_only", "a": 0.5, "b": 0.5, "c": 0},
        ]
    )
    assert [row["method"] for row in ternary_winner_regions(card)] == ["first"]


def test_near_equal_scores_are_not_collapsed_to_a_tie_by_absolute_epsilon():
    """Keep both regions when distinct candidate scores differ only slightly."""
    card = _card(
        [
            {"method": "A", "a": 1e-18, "b": 0, "c": 0},
            {"method": "B", "a": 0, "b": 1e-18, "c": 0},
        ]
    )
    regions = ternary_winner_regions(card)
    assert [
        _area(row["vertices"]) / _area(TERNARY_VERTICES) for row in regions
    ] == pytest.approx([0.5, 0.5])


def test_degenerate_or_unsupported_axes_do_not_make_a_fake_triangle():
    """Omit ternary regions when the supported slice has fewer than three
    axes.
    """
    card = _card([{"method": "A", "a": 0.8, "b": 0.2, "c": 0.4}])
    assert ternary_winner_regions(card, fixed_weights={"a": 1}) == []
    card["supported_components"] = ["a", "b"]
    assert ternary_winner_regions(card) == []
    with pytest.raises(ValueError, match="unknown"):
        ternary_winner_regions(card, fixed_weights={"c": 0.2})
