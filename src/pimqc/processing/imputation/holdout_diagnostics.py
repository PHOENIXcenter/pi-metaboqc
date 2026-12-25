"""Interpret final shared-mask predictions in the original intensity domain."""

import numpy as np
import pandas as pd


DIAGNOSTIC_FIELDS = (
    "features_better_than_median",
    "features_compared_with_median",
    "worst_log2p1_abs_error",
    "worst_fold_error",
    "worst_feature",
    "worst_sample",
    "worst_direction",
)


def _feature_log_sse(truth, prediction, codes, n_features):
    """Compare raw-domain squared errors without overflowing during
    back-transformation.
    """
    # The -1 offsets in raw intensities cancel. Compute log(|2**t - 2**p|)
    # with expm1 for precision at close t and p. Exact predictions give -inf.
    with np.errstate(divide="ignore"):
        log_error = np.maximum(truth, prediction) * np.log(2) + np.log(
            -np.expm1(-np.abs(truth - prediction) * np.log(2))
        )
    result = np.full(n_features, -np.inf)
    np.logaddexp.at(result, codes, 2 * log_error)
    return result


def final_holdout_diagnostics(cache, features, samples):
    """Count feature-level wins versus paired Median and identify the worst
    delivered cell.
    """
    features, samples = (
        np.asarray(features, dtype=object),
        np.asarray(samples, dtype=object),
    )
    if not features.size or features.size != samples.size:
        return {}
    codes, ids = pd.factorize(features, sort=False)
    median = cache.get("Median")

    def complete(record):
        if record is None:
            return False
        _, truth, prediction = record
        return (
            len(truth) == len(prediction) == len(features)
            and np.isfinite(truth).all()
            and np.isfinite(prediction).all()
        )

    median_sse = (
        _feature_log_sse(median[1], median[2], codes, len(ids))
        if complete(median)
        else None
    )
    rows = {}
    for method, record in cache.items():
        if not complete(record):
            continue
        _, truth, prediction = record
        signed_error = prediction - truth
        i = int(np.argmax(np.abs(signed_error)))
        delta = float(signed_error[i])
        with np.errstate(over="ignore"):
            fold_error = float(np.exp2(abs(delta)))
        row = dict(
            worst_log2p1_abs_error=abs(delta),
            worst_fold_error=fold_error,
            worst_feature=features[i],
            worst_sample=samples[i],
            worst_direction="over"
            if delta > 0
            else "under"
            if delta < 0
            else "exact",
        )
        if median_sse is not None and np.array_equal(truth, median[1]):
            # Every method has the same held-out counts for each feature.
            # Comparing raw SSE therefore gives the same wins as comparing RMSE.
            sse = (
                median_sse
                if method == "Median"
                else _feature_log_sse(truth, prediction, codes, len(ids))
            )
            row["features_better_than_median"] = int(
                np.count_nonzero(sse < median_sse)
            )
            row["features_compared_with_median"] = len(ids)
        rows[method] = row
    return rows
