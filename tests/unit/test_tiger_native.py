"""Exercise native TIGER forests, predictor selection and response targets."""

import numpy as np

from pimqc.processing.correction.tiger_forest import predict_forest
from pimqc.processing.correction.tiger_python import (
    _select_predictors,
    _target_mean,
)


def test_tiger_forest_is_seeded_and_bootstrap_node_size_counts_draws():
    """Check seeded forests and count bootstrap draws when splitting nodes."""
    training = np.arange(8.0, dtype=float).reshape(-1, 1)
    response = training[:, 0] ** 2
    first = predict_forest(training, response, training, 1, 8, 40, 17)
    repeated = predict_forest(training, response, training, 1, 8, 40, 17)
    np.testing.assert_array_equal(first, repeated)
    # Each bootstrap root has eight draws, so nodesize=8 prevents splits.
    np.testing.assert_array_equal(first, np.repeat(first[0], len(training)))
    split = predict_forest(training, response, training, 1, 1, 40, 17)
    assert split[-1] > split[0]


def test_tiger_target_and_predictor_selection():
    """Exclude the response from its predictors and trim outliers from the
    target.
    """
    assert _target_mean(np.array([1.0, 2.0, 3.0, 4.0, 100.0])) == 2.5
    rng = np.random.default_rng(6)
    values = rng.lognormal(size=(8, 24))
    qc = np.arange(24) < 12
    selected = _select_predictors(values, qc, ~qc)
    assert len(selected) == 8
    assert all(5 <= len(indices) <= 7 for indices in selected)
    assert all(index not in indices for index, indices in enumerate(selected))
