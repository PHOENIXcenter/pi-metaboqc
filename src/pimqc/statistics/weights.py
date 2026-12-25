"""Validated score-weight profiles shared by AUTO processing stages.

Weights are deliberately represented as named mappings rather than positional
tuples.  A caller may provide either normalized weights or arbitrary nonnegative
ratios (for example ``{"technical_precision": 4, "d_ratio": 4,
"sample_structure": 3}``); this module validates and normalizes the mapping
while preserving a provenance-ready copy of the raw ratios.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd


def resolve_score_weights(
    weights: Mapping[str, Real] | None,
    allowed_keys: Sequence[str],
    *,
    defaults: Mapping[str, Real] | None = None,
    require_all: bool = True,
) -> dict[str, float]:
    """Validate and normalize a named score-weight profile.

    Parameters
    ----------
    weights:
        Explicit nonnegative weights or ratios.  ``None`` selects ``defaults``
        when provided, otherwise equal weights over ``allowed_keys``.
    allowed_keys:
        Stable ordered component names accepted by the caller.
    defaults:
        Optional default profile.  Defaults are validated by the same rules as
        an explicit profile.
    require_all:
        Require every allowed component to be supplied.  Set to ``False`` only
        when a caller intentionally supports a sparse profile; omitted keys are
        assigned zero and remain visible in the returned mapping.

    Returns
    -------
    dict[str, float]
        Normalized weights in ``allowed_keys`` order.  The values sum to one.

    Raises
    ------
    TypeError
        If a profile is not a mapping or a value is not a real scalar.
    ValueError
        For unknown/missing keys, negative/non-finite/all-zero values, or an
        empty key set.
    """
    keys = tuple(str(key) for key in allowed_keys)
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("allowed_keys must contain unique component names.")

    profile = defaults if weights is None else weights
    if profile is None:
        profile = {key: 1.0 for key in keys}
    if not isinstance(profile, Mapping):
        raise TypeError("score weights must be provided as a mapping.")

    unknown = [str(key) for key in profile if str(key) not in keys]
    if unknown:
        raise ValueError(
            "Unknown score-weight component(s): " + ", ".join(unknown)
        )

    missing = [key for key in keys if key not in profile]
    if require_all and missing:
        raise ValueError(
            "Missing score-weight component(s): " + ", ".join(missing)
        )

    parsed: dict[str, float] = {}
    for key in keys:
        value: Any = profile.get(key, 0.0)
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise TypeError(f"Weight for '{key}' must be a real number.")
        numeric = float(value)
        if not np.isfinite(numeric):
            raise ValueError(f"Weight for '{key}' must be finite.")
        if numeric < 0.0:
            raise ValueError(f"Weight for '{key}' must be nonnegative.")
        parsed[key] = numeric

    maximum = max(parsed.values())
    if maximum <= 0.0:
        raise ValueError("At least one score weight must be positive.")
    scaled = {key: value / maximum for key, value in parsed.items()}
    total = float(sum(scaled.values()))
    return {key: value / total for key, value in scaled.items()}


def score_weight_provenance(
    weights: Mapping[str, Real] | None,
    allowed_keys: Sequence[str],
    *,
    defaults: Mapping[str, Real] | None = None,
    require_all: bool = True,
) -> dict[str, Any]:
    """Return raw and normalized forms suitable for audit/report payloads."""
    source = defaults if weights is None else weights
    normalized = resolve_score_weights(
        weights,
        allowed_keys,
        defaults=defaults,
        require_all=require_all,
    )
    raw = {
        str(key): float(source[key])
        for key in allowed_keys
        if source is not None and key in source
    }
    return {
        "raw_ratios": raw,
        "normalized": normalized,
        "components": list(normalized),
        "sum": float(sum(normalized.values())),
        "require_all": bool(require_all),
    }


def effective_score_weights(
    weights: Mapping[str, Real],
    *,
    supported_components: Mapping[str, bool] | Sequence[str] | None = None,
) -> dict[str, float]:
    """Remove input-unsupported components once, then normalize their weights.

    Support describes the input, never the availability of an individual
    candidate's metrics. An empty result means the profile assigns no positive
    mass to any supported component and cannot produce an interpretable score.
    """
    normalized = resolve_score_weights(weights, tuple(weights))
    if supported_components is None:
        supported = set(normalized)
    elif isinstance(supported_components, Mapping):
        supported = {
            key for key, value in supported_components.items() if value
        }
    else:
        supported = set(supported_components)
    unknown = supported.difference(normalized)
    if unknown:
        raise ValueError(
            "Unknown supported component(s): " + ", ".join(sorted(unknown))
        )
    # Restrict the original ratios before normalizing again, so an enormous
    # unsupported ratio cannot underflow a small supported ratio to zero.
    active = {key: weights[key] for key in normalized if key in supported}
    if not active or max(active.values()) <= 0:
        return {}
    return resolve_score_weights(active, tuple(active))


def weighted_component_scores(
    component_scores: pd.DataFrame,
    weights: Mapping[str, Real],
    *,
    supported_components: Mapping[str, bool] | Sequence[str] | None = None,
) -> pd.Series:
    """Combine frozen component values without candidate-wise renormalization.

    Non-finite/missing candidate values contribute zero while retaining their
    weight. Component transformations and eligibility belong to the stage and
    must be decided before calling this shared production/sensitivity kernel.
    No supported positive weight yields NaN for every candidate.
    """
    effective = effective_score_weights(
        weights, supported_components=supported_components
    )
    if not effective:
        return pd.Series(np.nan, index=component_scores.index, dtype=float)
    values = component_scores.reindex(columns=list(effective)).apply(
        pd.to_numeric, errors="coerce"
    )
    values = values.where(np.isfinite(values), 0.0).fillna(0.0)
    return values.mul(pd.Series(effective)).sum(axis=1)


def weighted_component_score(
    values: Mapping[str, object],
    weights: Mapping[str, Real],
    *,
    supported_components: Mapping[str, bool] | Sequence[str] | None = None,
) -> float:
    """Scalar version of :func:`weighted_component_scores`."""
    return float(
        weighted_component_scores(
            pd.DataFrame([dict(values)]),
            weights,
            supported_components=supported_components,
        ).iloc[0]
    )
