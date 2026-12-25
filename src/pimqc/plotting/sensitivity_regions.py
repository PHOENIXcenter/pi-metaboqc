"""Continuous winner polygons for a frozen linear scorecard.

These regions are presentation geometry, not another sensitivity evaluation.
Grid counts and winner fractions continue to come from the declared discrete
grid. A polygon contains weight vectors at which its candidate has the largest
linear score; shared edges can be ties and have zero area.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from ..statistics.selection import rank_candidates
from ..statistics.sensitivity import simplex_weight_grid


TERNARY_VERTICES = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3.0) / 2.0]])
_GEOMETRY_EPS = 64 * np.finfo(float).eps


def _clip_half_plane(
    polygon: np.ndarray, coefficients: np.ndarray
) -> np.ndarray:
    """Clip an ordered convex polygon to ``a*x + b*y + c >= 0``."""
    if len(polygon) == 0:
        return polygon
    # Scaling first preserves meaningful comparisons between almost-equal
    # scores without imposing a score-sized epsilon on their difference.
    scale = float(np.max(np.abs(coefficients)))
    if scale == 0:
        return polygon
    a, b, c = coefficients / scale
    distances = polygon @ np.array([a, b]) + c
    output = []
    for index, endpoint in enumerate(polygon):
        start = polygon[index - 1]
        start_value, end_value = distances[index - 1], distances[index]
        start_inside = start_value >= -_GEOMETRY_EPS
        end_inside = end_value >= -_GEOMETRY_EPS
        if start_inside != end_inside:
            position = start_value / (start_value - end_value)
            output.append(start + position * (endpoint - start))
        if end_inside:
            output.append(endpoint)
    if not output:
        return np.empty((0, 2), dtype=float)
    # A corner on a clipping line may otherwise appear twice.
    clean = [output[0]]
    for vertex in output[1:]:
        if np.max(np.abs(vertex - clean[-1])) > _GEOMETRY_EPS:
            clean.append(vertex)
    if len(clean) > 1 and np.max(np.abs(clean[-1] - clean[0])) <= _GEOMETRY_EPS:
        clean.pop()
    return np.asarray(clean, dtype=float)


def _polygon_area(vertices: np.ndarray) -> float:
    if len(vertices) < 3:
        return 0.0
    x, y = vertices.T
    return abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))) / 2


def ternary_winner_regions(
    scorecard: Mapping[str, Any],
    *,
    fixed_weights: Mapping[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Return convex polygons for eligible winners on a ternary weight slice.

    The first three unfixed supported components are mapped respectively to
    ``(0, 0)``, ``(1, 0)`` and ``(0.5, sqrt(3)/2)``. Exactly three unfixed
    components and positive remaining weight are required; otherwise an empty
    list is returned. Fixed weights are absolute proportions, validated by the
    same helper as the exported sensitivity grid.

    Missing/non-finite component values contribute zero, while eligibility is
    frozen. Coincident affine score surfaces use the scorecard's tie-breakers
    and original candidate order, as in production ranking. Regions of zero
    area (edge-only or point-only winners) are omitted from the filled map; they
    still retain their original discrete-grid wins in the audit and bar chart.

    Each result is ``{"method": name, "vertices": [[x, y], ...]}`` and can be
    passed directly to ``matplotlib.patches.Polygon``. This function never
    changes the scorecard or calculates replacement winner fractions.
    """
    if scorecard.get("schema_version") != 1:
        raise ValueError("Unsupported scorecard schema_version.")
    supported = list(scorecard["supported_components"])
    if not supported:
        return []
    fixed = dict(fixed_weights or {})
    # One-interval grid only validates the public fixed-weight contract.
    simplex_weight_grid(supported, resolution=1, fixed_weights=fixed)
    free = [component for component in supported if component not in fixed]
    remaining = 1.0 - float(sum(fixed.values()))
    if len(free) != 3 or remaining <= 0:
        return []
    candidates = [row for row in scorecard["candidates"] if row["eligible"]]
    if not candidates:
        return []

    # Assign all candidates the same score to obtain only the frozen tie order.
    tie_frame = pd.DataFrame(
        [
            {**row["tie_break_values"], "method": row["method"]}
            for row in candidates
        ]
    )
    score_column = "__region_tie_score__"
    while score_column in tie_frame:
        score_column += "_"
    tie_frame[score_column] = 0.0
    tie_order = rank_candidates(
        tie_frame,
        score_column,
        tuple(
            (item["column"], item["ascending"])
            for item in scorecard["tie_breakers"]
        ),
    )["method"].tolist()
    tie_rank = {method: index for index, method in enumerate(tie_order)}

    def component_value(candidate: Mapping[str, Any], key: str) -> float:
        value = candidate["components"].get(key)
        if value is None:
            return 0.0
        numeric = float(value)
        return numeric if np.isfinite(numeric) else 0.0

    surfaces = []
    for candidate in candidates:
        offset = sum(
            value * component_value(candidate, key)
            for key, value in fixed.items()
        )
        # A linear surface is fully specified by its three corner values.
        surfaces.append(
            np.array(
                [
                    offset + remaining * component_value(candidate, component)
                    for component in free
                ]
            )
        )

    regions = []
    for index, candidate in enumerate(candidates):
        polygon = TERNARY_VERTICES.copy()
        for other_index, other in enumerate(candidates):
            if index == other_index:
                continue
            difference = surfaces[index] - surfaces[other_index]
            if np.all(difference == 0):
                if tie_rank[candidate["method"]] > tie_rank[other["method"]]:
                    polygon = np.empty((0, 2), dtype=float)
                    break
                continue
            d0, d1, d2 = difference
            coefficients = np.array(
                [
                    d1 - d0,
                    (2 * d2 - d0 - d1) / np.sqrt(3.0),
                    d0,
                ]
            )
            polygon = _clip_half_plane(polygon, coefficients)
            if len(polygon) < 3:
                break
        area = _polygon_area(polygon)
        if area > _GEOMETRY_EPS:
            regions.append(
                {
                    "method": candidate["method"],
                    "vertices": polygon.tolist(),
                    "area": area,
                }
            )
    return regions


__all__ = ["TERNARY_VERTICES", "ternary_winner_regions"]
