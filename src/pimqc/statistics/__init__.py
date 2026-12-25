"""Shared statistical helpers and numerical-engine exports.

PCAEngine and generic candidate-ranking helpers are exported for use across
processing stages. Other metric functions remain internal implementation details
of the statistics package to keep the public surface concise.
"""

from .pca import PCAEngine
from .selection import rank_candidates, selection_margin
from .weights import (
    effective_score_weights,
    resolve_score_weights,
    score_weight_provenance,
    weighted_component_score,
    weighted_component_scores,
)
from .sensitivity import (
    analyze_weight_paths,
    analyze_weight_sensitivity,
    build_scorecard,
    reweight_scorecard,
    simplex_weight_grid,
)
from .sensitivity_output import export_weight_sensitivity
from .missingness import (
    DistributionTestResult,
    cucconi_statistic,
    cucconi_test,
    truncated_ks_statistic,
    truncated_ks_test,
)

__all__ = [
    "PCAEngine",
    "rank_candidates",
    "selection_margin",
    "resolve_score_weights",
    "score_weight_provenance",
    "effective_score_weights",
    "weighted_component_score",
    "weighted_component_scores",
    "build_scorecard",
    "reweight_scorecard",
    "simplex_weight_grid",
    "analyze_weight_sensitivity",
    "analyze_weight_paths",
    "export_weight_sensitivity",
    "DistributionTestResult",
    "cucconi_statistic",
    "cucconi_test",
    "truncated_ks_statistic",
    "truncated_ks_test",
]
