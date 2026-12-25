"""Allocate workers and random streams for feature-parallel forests.

Assign tree seeds in input-feature order so that changing the number of
workers preserves the fitted results for a fixed seed.
"""

import numpy as np
from joblib import effective_n_jobs


def feature_worker_count(n_jobs: int, n_features: int) -> int:
    """Respect the active joblib CPU budget without spawning idle workers."""
    return max(1, min(effective_n_jobs(n_jobs), n_features))


def reserve_forest_rngs(seed: int, n_estimators: int, eligible):
    """Reserve the same RNG segments as sequential sklearn forest fits.

    sklearn draws one int32 seed per tree before fitting any trees. Advance
    that stream in input-feature order, and give workers private copies of
    the pre-fit state. Unsupported features consume no tree seeds. This
    preserves Python results across scheduling choices; it does not equate
    NumPy's random stream with the R randomForest stream.
    """
    stream = np.random.RandomState(seed)
    generators = []
    for fit_allowed in eligible:
        if not fit_allowed:
            generators.append(None)
            continue
        local = np.random.RandomState()
        local.set_state(stream.get_state())
        generators.append(local)
        stream.randint(np.iinfo(np.int32).max, size=n_estimators)
    return generators
