"""Reweight frozen stage scorecards without rerunning algorithms or metrics.

Each scorecard represents one evaluation profile (for example correction Full
or OOF). Component transformations, input support, eligibility, and tie values
are snapshots. Only the named top-level weights vary during an analysis.
All public results are ordinary dictionaries/lists and support strict JSON.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from numbers import Integral, Real
from typing import Any

import numpy as np
import pandas as pd

from .selection import rank_candidates, selection_margin
from .weights import (
    effective_score_weights,
    resolve_score_weights,
    score_weight_provenance,
    weighted_component_scores,
)


def _json_value(value: Any) -> Any:
    """Copy a payload into JSON-native values, representing missing data as
    null.
    """
    if value is None or value is pd.NA:
        return None
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_value(item) for item in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, str):
        return value
    raise TypeError(
        f"Scorecard value is not JSON serializable: {type(value).__name__}"
    )


def build_scorecard(
    candidates: pd.DataFrame,
    *,
    stage: str,
    profile: str,
    weights: Mapping[str, Real],
    supported_components: Mapping[str, bool] | Sequence[str] | None = None,
    eligible_mask: pd.Series | np.ndarray | Sequence[bool] | None = None,
    tie_breakers: Sequence[tuple[str, bool]] = (),
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Snapshot transformed candidate components and fixed selection policy.

    ``candidates`` has a unique ``method`` column, one column per weight name,
    and all tie-break columns. Missing component columns/values are retained as
    null and contribute zero, not a smaller denominator. Explicit eligibility
    is frozen independently of weights. A scorecard must contain a single
    evaluation profile; construct Full and OOF scorecards separately.
    """
    normalized = resolve_score_weights(weights, tuple(weights))
    # Validate names even when all declared components are unsupported.
    effective_score_weights(weights, supported_components=supported_components)
    if supported_components is None:
        supported = list(normalized)
    elif isinstance(supported_components, Mapping):
        supported = [
            key for key in normalized if supported_components.get(key, False)
        ]
    else:
        supported = [key for key in normalized if key in supported_components]
    if "method" not in candidates:
        raise KeyError("Candidate method column is missing: method")
    methods = candidates["method"].astype(str)
    if methods.duplicated().any():
        raise ValueError("Scorecard methods must be unique within a profile.")
    eligible = (
        pd.Series(True, index=candidates.index)
        if eligible_mask is None
        else (
            pd.Series(eligible_mask, index=candidates.index)
            .fillna(False)
            .astype(bool)
        )
    )
    for column, _ in tie_breakers:
        if column not in candidates:
            raise KeyError(f"Candidate tie-break column is missing: {column}")
    values = candidates.reindex(columns=list(normalized)).apply(
        pd.to_numeric, errors="coerce"
    )
    records = []
    for position, (_, row) in enumerate(candidates.iterrows()):
        records.append(
            {
                "method": str(row["method"]),
                "eligible": bool(eligible.iloc[position]),
                "ineligibility_reason": row.get("ineligibility_reason")
                if not eligible.iloc[position]
                else None,
                "components": values.iloc[position].to_dict(),
                "tie_break_values": {
                    column: row[column] for column, _ in tie_breakers
                },
            }
        )
    return _json_value(
        {
            "schema_version": 1,
            "stage": stage,
            "profile": profile,
            "components": list(normalized),
            "supported_components": supported,
            "default_weights": normalized,
            "weight_provenance": score_weight_provenance(
                weights, tuple(weights)
            ),
            "tie_breakers": [
                {"column": column, "ascending": bool(ascending)}
                for column, ascending in tie_breakers
            ],
            "candidates": records,
            "metadata": {} if metadata is None else metadata,
        }
    )


def reweight_scorecard(
    scorecard: Mapping[str, Any],
    weights: Mapping[str, Real] | None = None,
) -> dict[str, Any]:
    """Score and rank a frozen scorecard under one named weight profile."""
    if scorecard.get("schema_version") != 1:
        raise ValueError("Unsupported scorecard schema_version.")
    source_weights = (
        scorecard.get("weight_provenance", {}).get(
            "raw_ratios", scorecard["default_weights"]
        )
        if weights is None
        else weights
    )
    normalized = resolve_score_weights(
        source_weights,
        scorecard["components"],
    )
    effective = effective_score_weights(
        source_weights, supported_components=scorecard["supported_components"]
    )
    candidates = list(scorecard["candidates"])
    frame = pd.DataFrame(
        [
            {
                **candidate["components"],
                **candidate["tie_break_values"],
                "method": candidate["method"],
                "eligible": bool(candidate["eligible"]),
            }
            for candidate in candidates
        ]
    )
    ranking: list[str] = []
    margin = float("nan")
    if not frame.empty:
        frame["score"] = weighted_component_scores(
            frame,
            source_weights,
            supported_components=scorecard["supported_components"],
        )
        tie_breakers = tuple(
            (item["column"], item["ascending"])
            for item in scorecard["tie_breakers"]
        )
        ranked = rank_candidates(
            frame, "score", tie_breakers, frame["eligible"]
        )
        ranking = ranked["method"].tolist()
        margin = selection_margin(ranked["score"])
    rank_by_method = {
        method: rank for rank, method in enumerate(ranking, start=1)
    }
    results = []
    for index, candidate in enumerate(candidates):
        results.append(
            {
                **candidate,
                "score": frame.iloc[index]["score"],
                "rank": rank_by_method.get(candidate["method"]),
                "selected": bool(ranking and candidate["method"] == ranking[0]),
            }
        )
    return _json_value(
        {
            "stage": scorecard["stage"],
            "profile": scorecard["profile"],
            "weights": normalized,
            "effective_weights": effective,
            "status": "scored"
            if ranking
            else (
                "no_supported_weight"
                if not effective
                else "no_eligible_candidates"
            ),
            "candidates": results,
            "ranking": ranking,
            "winner": ranking[0] if ranking else None,
            "margin": margin,
        }
    )


def resolve_weight_resolution(*, step=None, resolution=None) -> int:
    """Resolve a simplex interval count; explicit interval counts remain
    usable.
    """
    if resolution is not None:
        if (
            isinstance(resolution, bool)
            or not isinstance(resolution, Integral)
            or resolution < 1
        ):
            raise ValueError("resolution must be a positive integer.")
        if step is not None and not np.isclose(
            float(step) * resolution, 1.0, rtol=0, atol=1e-10
        ):
            raise ValueError("step and resolution describe different grids.")
        return int(resolution)
    step = 0.01 if step is None else step
    if isinstance(step, (bool, np.bool_)) or not isinstance(step, Real):
        raise TypeError("step must be a numeric fraction.")
    if not np.isfinite(step) or not 0 < step <= 1:
        raise ValueError("step must be in (0, 1].")
    intervals = round(1.0 / step)
    if not np.isclose(intervals * step, 1.0, rtol=0, atol=1e-10):
        raise ValueError(
            "step must divide one exactly (for example 0.01 or 0.02)."
        )
    return intervals


def _batch_reweight(scorecard, profiles):
    """Score arrays in production column order, with one fixed secondary sort.

    Avoid BLAS summation differences around exact ties. Each row uses the same
    normalization and elementwise sum as weighted_component_scores; tie order
    is prepared once with the production ranking helper.
    """
    keys = list(scorecard["components"])
    candidates = list(scorecard["candidates"])
    n, m = len(profiles), len(candidates)
    normalized = np.empty((n, len(keys)), dtype=float)
    for i, profile in enumerate(profiles):
        normalized[i] = list(resolve_score_weights(profile, keys).values())
    supported = np.array(
        [key in scorecard["supported_components"] for key in keys]
    )
    effective = np.zeros_like(normalized)
    # Use raw supported ratios, including when a much larger unsupported ratio
    # would underflow a supported normalized weight.
    if supported.all():
        effective = normalized.copy()
    elif supported.any() and n:
        active_keys = [key for key, yes in zip(keys, supported) if yes]
        for i, profile in enumerate(profiles):
            raw = {key: profile[key] for key in active_keys}
            if max(raw.values()) > 0:
                effective[i, supported] = list(
                    resolve_score_weights(raw, active_keys).values()
                )
    valid = effective.sum(axis=1) > 0
    values = np.array(
        [[c["components"].get(key) for key in keys] for c in candidates],
        dtype=float,
    ).reshape(m, len(keys))
    values = np.where(np.isfinite(values), values, 0.0)
    eligible = np.array([c["eligible"] for c in candidates], dtype=bool)
    frame = pd.DataFrame(
        [
            {"method": c["method"], **c["tie_break_values"], "score": 0.0}
            for c in candidates
        ]
    )
    ties = tuple(
        (t["column"], t["ascending"]) for t in scorecard["tie_breakers"]
    )
    tie_order = (
        rank_candidates(frame, "score", ties, eligible).index.to_numpy(
            dtype=int
        )
        if m
        else np.empty(0, dtype=int)
    )
    scores = np.full((n, m), np.nan)
    ranks = np.zeros((n, m), dtype=np.int32)
    winners = np.full(n, -1, dtype=int)
    margins = np.full(n, np.nan)
    # Restrict to supported columns before summing, matching production even
    # when some input-level components have been omitted.
    for start in range(0, n, 8192):
        stop = min(n, start + 8192)
        block = np.sum(
            effective[start:stop, None, supported] * values[None, :, supported],
            axis=2,
        )
        block[~valid[start:stop]] = np.nan
        scores[start:stop] = block
        if len(tie_order):
            order = tie_order[
                np.argsort(-block[:, tie_order], axis=1, kind="stable")
            ]
            rr = np.arange(stop - start)[:, None]
            ranks[start:stop][rr, order] = np.arange(1, len(tie_order) + 1)
            ranks[start:stop][~valid[start:stop]] = 0
            winners[start:stop] = np.where(valid[start:stop], order[:, 0], -1)
            if len(tie_order) > 1:
                margins[start:stop] = (
                    block[rr[:, 0], order[:, 0]] - block[rr[:, 0], order[:, 1]]
                )
    return normalized, effective, scores, ranks, winners, margins


def _compact_points(scorecard, arrays):
    """Per-point records contain only changing values, never frozen metadata."""
    normalized, effective, scores, ranks, winners, margins = arrays
    keys = scorecard["components"]
    supported = scorecard["supported_components"]
    candidates = scorecard["candidates"]
    methods = [c["method"] for c in candidates]
    for i, winner in enumerate(winners):
        yield {
            "weights": dict(zip(keys, normalized[i].tolist())),
            "effective_weights": {
                k: float(effective[i, j])
                for j, k in enumerate(keys)
                if k in supported and effective[i].sum() > 0
            },
            "status": "scored"
            if winner >= 0
            else (
                "no_supported_weight"
                if effective[i].sum() == 0
                else "no_eligible_candidates"
            ),
            "candidates": [
                {
                    "method": c["method"],
                    "eligible": bool(c["eligible"]),
                    "score": float(scores[i, j])
                    if np.isfinite(scores[i, j])
                    else None,
                    "rank": int(ranks[i, j]) or None,
                    "selected": bool(winner == j),
                }
                for j, c in enumerate(candidates)
            ],
            "ranking": [
                methods[j] for j in np.argsort(ranks[i]) if ranks[i, j] > 0
            ],
            "winner": methods[winner] if winner >= 0 else None,
            "margin": float(margins[i]) if np.isfinite(margins[i]) else None,
        }


def simplex_weight_grid(
    components: Sequence[str],
    resolution: int | None = None,
    *,
    fixed_weights: Mapping[str, Real] | None = None,
    step: float | None = None,
) -> list[dict[str, float]]:
    """Enumerate a simplex lattice, optionally holding a fourth weight fixed.

    ``step`` defaults to .01. It divides the remaining mass into intervals.
    With a fixed component of .2, the others sum to .8 and their absolute
    increment is .8 * step. Vertices and edges are included.
    """
    keys = tuple(components)
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("components must contain unique names.")
    resolution = resolve_weight_resolution(step=step, resolution=resolution)
    fixed = dict(fixed_weights or {})
    if set(fixed).difference(keys):
        raise ValueError("fixed_weights contains unknown components.")
    for key, value in fixed.items():
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise TypeError(f"Fixed weight for '{key}' must be a real number.")
        if not np.isfinite(value) or value < 0 or value > 1:
            raise ValueError(
                "Fixed weights must be finite proportions in [0, 1]."
            )
    fixed_total = float(sum(fixed.values()))
    if fixed_total > 1.0:
        raise ValueError("Fixed weights must sum to at most one.")
    free = [key for key in keys if key not in fixed]
    if not free and not np.isclose(fixed_total, 1.0, rtol=0, atol=1e-12):
        raise ValueError("Fully fixed weights must sum to one.")
    remaining = 1.0 - fixed_total
    if not free or remaining == 0:
        return [{key: float(fixed.get(key, 0.0)) for key in keys}]

    def partitions(total: int, count: int):
        if count == 1:
            yield (total,)
        else:
            for first in range(total + 1):
                for rest in partitions(total - first, count - 1):
                    yield (first, *rest)

    profiles = []
    for partition in partitions(int(resolution), len(free)):
        profile = {
            **fixed,
            **{
                key: remaining * part / resolution
                for key, part in zip(free, partition, strict=True)
            },
        }
        profiles.append({key: float(profile[key]) for key in keys})
    return profiles


def _configured_candidate_summary(candidate):
    """Report ranked AUTO scores and preserve missing provenance in older
    scorecards.
    """
    eligible = candidate["eligible"]
    return {
        "configured_score": candidate["score"] if eligible else None,
        "configured_rank": candidate["rank"],
        "ineligibility_reason": (
            None
            if eligible
            else candidate.get("ineligibility_reason")
            or "Exclusion reason not recorded."
        ),
    }


def analyze_weight_sensitivity(
    scorecard: Mapping[str, Any],
    weight_profiles: Sequence[Mapping[str, Real]] | None = None,
    *,
    resolution: int | None = None,
    fixed_weights: Mapping[str, Real] | None = None,
    step: float | None = None,
) -> dict[str, Any]:
    """Evaluate a grid and summarize winner frequency, rank and score ranges.

    Default grids contain only input-supported components; unsupported keys
    receive zero. Frequencies describe this deterministic grid, not a posterior
    probability. Explicit profiles retain their named full component schema.
    """
    if weight_profiles is not None and fixed_weights is not None:
        raise ValueError("Specify weight_profiles or fixed_weights, not both.")
    baseline = reweight_scorecard(scorecard)
    intervals = resolve_weight_resolution(step=step, resolution=resolution)
    if weight_profiles is None:
        supported = scorecard["supported_components"]
        if not supported:
            weight_profiles = []
        else:
            grid = simplex_weight_grid(
                supported, intervals, fixed_weights=fixed_weights
            )
            weight_profiles = [
                {key: profile.get(key, 0.0) for key in scorecard["components"]}
                for profile in grid
            ]
    arrays = _batch_reweight(scorecard, weight_profiles)
    _, _, scores, ranks, winners, _ = arrays
    valid = winners >= 0
    valid_count = int(valid.sum())
    rank_count = sum(
        candidate["eligible"] for candidate in scorecard["candidates"]
    )
    rank_frequency = []
    summaries = []
    for j, candidate in enumerate(scorecard["candidates"]):
        method = candidate["method"]
        used = ranks[:, j] > 0
        wins = int((winners == j).sum())
        counts = np.bincount(ranks[:, j], minlength=rank_count + 1)
        for rank in range(1, rank_count + 1):
            count = (
                int(counts[rank])
                if candidate["eligible"] and valid_count
                else None
            )
            rank_frequency.append(
                {
                    "method": method,
                    "eligible": candidate["eligible"],
                    "rank": rank,
                    "count": count,
                    "fraction": count / valid_count
                    if count is not None
                    else None,
                    "scored_point_count": valid_count,
                }
            )
        summaries.append(
            {
                "method": method,
                "eligible": candidate["eligible"],
                **_configured_candidate_summary(baseline["candidates"][j]),
                "wins": wins,
                "win_fraction": wins / valid_count if valid_count else None,
                "best_rank": int(ranks[used, j].min()) if used.any() else None,
                "worst_rank": int(ranks[used, j].max()) if used.any() else None,
                "min_score": float(scores[used, j].min())
                if used.any()
                else None,
                "max_score": float(scores[used, j].max())
                if used.any()
                else None,
            }
        )
    # A candidate whose fit raised has no grid scores at any weight.
    for failure in scorecard.get("metadata", {}).get("failed_candidates", []):
        summaries.append(
            {
                "method": failure["method"],
                "eligible": False,
                "configured_score": None,
                "configured_rank": None,
                "ineligibility_reason": failure.get("error")
                or "Exclusion reason not recorded.",
                "wins": 0,
                "win_fraction": 0.0 if valid_count else None,
                "best_rank": None,
                "worst_rank": None,
                "min_score": None,
                "max_score": None,
            }
        )
    baseline_idx = next(
        (
            i
            for i, c in enumerate(scorecard["candidates"])
            if c["method"] == baseline["winner"]
        ),
        -2,
    )
    return {
        "schema_version": 1,
        "stage": scorecard["stage"],
        "profile": scorecard["profile"],
        "components": scorecard["components"],
        "supported_components": scorecard["supported_components"],
        "fixed_weights": dict(fixed_weights or {}),
        "baseline": baseline,
        "step": 1.0 / intervals,
        "resolution": intervals,
        "point_count": len(weight_profiles),
        "scored_point_count": valid_count,
        "baseline_winner_fraction": (
            float((winners == baseline_idx).sum() / valid_count)
            if valid_count and baseline["winner"] is not None
            else None
        ),
        "candidate_summary": summaries,
        "rank_frequency": rank_frequency,
        "points": list(_compact_points(scorecard, arrays)),
    }


def _continuous_weight_intervals(points, tie_order):
    """Locate changes of the highest eligible linear score, including between
    grid points.
    """
    first, last = points[0], points[-1]
    methods = [method for method in tie_order if method in first["scores"]]
    if not methods:
        return []
    left = np.array([first["scores"][method] for method in methods])
    right = np.array([last["scores"][method] for method in methods])
    # Along this path the other weights retain their relative ratios, so the
    # endpoint scores determine the entire line, including narrow intervals.
    boundaries = {0.0, 1.0}
    for i in range(len(methods)):
        for j in range(i):
            start_gap, end_gap = left[i] - left[j], right[i] - right[j]
            if (start_gap < 0 < end_gap) or (end_gap < 0 < start_gap):
                boundaries.add(float(start_gap / (start_gap - end_gap)))
    bounds = sorted(boundaries)
    intervals = []
    for start, end in zip(bounds, bounds[1:]):
        middle = (start + end) / 2
        winner = methods[int(np.argmax((1 - middle) * left + middle * right))]
        if intervals and intervals[-1]["winner"] == winner:
            intervals[-1]["end"] = end
        else:
            intervals.append({"winner": winner, "start": start, "end": end})
    # A production tie-break can give a single endpoint a different winner.
    # Represent it as a point, never as a positive-width interval.
    if first["winner"] != intervals[0]["winner"]:
        intervals.insert(
            0, {"winner": first["winner"], "start": 0.0, "end": 0.0}
        )
    if last["winner"] != intervals[-1]["winner"]:
        intervals.append({"winner": last["winner"], "start": 1.0, "end": 1.0})
    return intervals


def analyze_weight_paths(
    scorecard: Mapping[str, Any],
    *,
    resolution: int | None = None,
    step: float | None = None,
) -> dict[str, Any]:
    """Sweep each supported top-level weight while preserving other ratios.

    The sweep is a deterministic one-dimensional companion to the simplex
    lattice.  At position ``x`` the selected component receives ``x`` and the
    remaining supported components retain their configured relative ratios.
    It is intended for readable boundary plots; the complete simplex remains
    available from :func:`analyze_weight_sensitivity`.
    """
    if resolution is None:
        resolution = resolve_weight_resolution(step=step) + 1
    elif (
        step is not None
        and resolve_weight_resolution(step=step) + 1 != resolution
    ):
        raise ValueError("step and path resolution describe different scans.")
    if isinstance(resolution, bool) or not isinstance(resolution, Integral):
        raise TypeError("resolution must be a positive integer.")
    if resolution < 2:
        raise ValueError("resolution must be at least two for a path.")
    card = json.loads(json.dumps(scorecard, allow_nan=False))
    supported = list(card.get("supported_components", []))
    baseline = reweight_scorecard(card)
    base = {
        key: float(baseline["effective_weights"].get(key, 0.0))
        for key in card["components"]
    }
    x_values = np.linspace(0.0, 1.0, int(resolution))
    paths: list[dict[str, Any]] = []
    comparison = pd.DataFrame(
        [
            {**c["tie_break_values"], "method": c["method"], "score": 0.0}
            for c in card["candidates"]
            if c["eligible"]
        ]
    )
    tie_breakers = [
        (key["column"], key["ascending"]) for key in card["tie_breakers"]
    ]
    tie_order = (
        rank_candidates(comparison, "score", tie_breakers)["method"].tolist()
        if not comparison.empty
        else []
    )
    for component in supported:
        others = [key for key in supported if key != component]
        other_total = float(sum(base.get(key, 0.0) for key in others))
        if other_total <= 0:
            # A vertex profile has no relative ratios for the other axes.
            # Do not normalize x to 1 and mislabel that as an absolute sweep.
            paths.append(
                {
                    "component": component,
                    "configured_weight": base.get(component, 0.0),
                    "resolution": 0,
                    "status": "not_evaluated",
                    "reason": "other_configured_weights_are_zero",
                    "points": [],
                    "intervals": [],
                    "continuous_intervals": [],
                }
            )
            continue
        profiles = []
        for x_value in x_values:
            weights = {key: 0.0 for key in card["components"]}
            weights[component] = float(x_value)
            if others and other_total > 0:
                for key in others:
                    weights[key] = float(
                        (1.0 - x_value) * base.get(key, 0.0) / other_total
                    )
            profiles.append(weights)
        arrays = _batch_reweight(card, profiles)
        methods = [c["method"] for c in card["candidates"]]
        points = []
        for i, (x_value, winner, margin) in enumerate(
            zip(x_values, arrays[4], arrays[5])
        ):
            points.append(
                {
                    "weight": float(x_value),
                    "winner": methods[winner] if winner >= 0 else None,
                    "margin": float(margin) if np.isfinite(margin) else None,
                    "scored_point": bool(winner >= 0),
                    "scores": {
                        method: float(arrays[2][i, j])
                        for j, method in enumerate(methods)
                        if arrays[3][i, j] > 0
                    },
                }
            )

        intervals: list[dict[str, Any]] = []
        if points:
            start = 0
            current = points[0]["winner"]
            for index in range(1, len(points) + 1):
                winner = (
                    points[index]["winner"] if index < len(points) else object()
                )
                if winner == current:
                    continue
                interval_points = points[start:index]
                intervals.append(
                    {
                        "winner": current,
                        "start": interval_points[0]["weight"],
                        "end": interval_points[-1]["weight"],
                        "point_count": len(interval_points),
                        "fraction": len(interval_points) / len(points),
                    }
                )
                start = index
                current = winner
        paths.append(
            {
                "component": component,
                "configured_weight": base.get(component, 0.0),
                "resolution": int(resolution),
                "status": "evaluated",
                "points": points,
                "intervals": intervals,
                "continuous_intervals": _continuous_weight_intervals(
                    points, tie_order
                ),
            }
        )
    return _json_value(
        {
            "schema_version": 1,
            "stage": card["stage"],
            "profile": card["profile"],
            "components": card["components"],
            "supported_components": supported,
            "baseline": baseline,
            "resolution": int(resolution),
            "paths": paths,
        }
    )


__all__ = [
    "build_scorecard",
    "reweight_scorecard",
    "simplex_weight_grid",
    "analyze_weight_sensitivity",
    "analyze_weight_paths",
    "resolve_weight_resolution",
]
