"""Python implementation of TIGER's QC-trained forest ensemble profile."""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .tiger_forest import predict_forest


def _select_predictors(values, qc, biological):
    correlations = [
        pd.DataFrame(values[:, mask].T).corr().to_numpy()
        for mask in (qc, biological)
    ]
    selected = []
    for feature in range(len(values)):
        rankings = []
        above_threshold = []
        for correlation in correlations:
            absolute = np.abs(correlation[feature]).copy()
            absolute[feature] = np.nan
            ranking = np.argsort(-absolute, kind="stable")
            ranking = ranking[np.isfinite(absolute[ranking])]
            rankings.append(ranking.tolist())
            above_threshold.append(ranking[absolute[ranking] > 0.5].tolist())
        common = set(rankings[0]).intersection(rankings[1])
        if len(common) < 5:
            raise ValueError(
                "TIGER has a feature with fewer than five common finite "
                "predictors."
            )
        predictors = [
            index for index in above_threshold[0] if index in above_threshold[1]
        ]
        limit = max(5, min(map(len, above_threshold)))
        while len(predictors) < 5:
            candidates = set(rankings[1][:limit])
            predictors = [
                index for index in rankings[0][:limit] if index in candidates
            ]
            limit += 1
        selected.append(np.asarray(predictors[:10], dtype=int))
    return selected


def _target_mean(values):
    """Match TIGER's mean after replacing Tukey-hinge outliers by the inlier
    mean.
    """
    ordered = np.sort(values[np.isfinite(values)])
    if not ordered.size:
        return np.nan
    half = (len(ordered) + 1) // 2
    lower = np.median(ordered[:half])
    upper = np.median(ordered[len(ordered) // 2 :])
    span = upper - lower
    keep = (ordered >= lower - 1.5 * span) & (ordered <= upper + 1.5 * span)
    return float(np.mean(ordered[keep]))


def _internal_folds(n_samples, rng):
    """Port TIGER's caret-style stratification of sequential QC row indices."""
    if n_samples <= 5:
        return [np.array([index]) for index in range(n_samples)]
    cuts = min(5, max(2, n_samples // 5))
    boundaries = np.unique(
        np.quantile(np.arange(1, n_samples + 1), np.linspace(0, 1, cuts))
    )
    groups = np.searchsorted(
        boundaries[1:-1], np.arange(1, n_samples + 1), side="left"
    )
    assignment = np.zeros(n_samples, dtype=int)
    for group in np.unique(groups):
        positions = np.flatnonzero(groups == group)
        repeats, remainder = divmod(len(positions), 5)
        labels = np.r_[
            np.tile(np.arange(5), repeats),
            rng.choice(5, size=remainder, replace=False),
        ]
        assignment[positions] = rng.permutation(labels)
    return [
        np.flatnonzero(assignment == label) for label in np.unique(assignment)
    ]


def _ensemble(training, response, raw_training, target, query, raw_query, seed):
    n_samples, n_predictors = training.shape
    fractions = np.arange(1, 5) / 5
    mtries = list(dict.fromkeys(np.rint(fractions * n_predictors).astype(int)))
    nodesizes = list(dict.fromkeys(np.rint(fractions * n_samples).astype(int)))
    predictions = []
    losses = []
    # R expand.grid varies mtry fastest, then nodesize.
    for grid_index, (nodesize, mtry) in enumerate(
        ((node, mtry) for node in nodesizes for mtry in mtries), start=1
    ):
        rng = np.random.RandomState((seed * grid_index) % (2**32))
        folds = _internal_folds(n_samples, rng)
        fold_losses = []

        for heldout in folds:
            keep = np.ones(n_samples, dtype=bool)
            keep[heldout] = False
            if not keep.any():
                raise ValueError(
                    "TIGER internal validation requires at least two "
                    "training QC."
                )
            prediction = predict_forest(
                training[keep],
                response[keep],
                training[heldout],
                max(1, mtry),
                nodesize,
                500,
                int(rng.randint(2**31 - 1)),
            )
            corrected = raw_training[heldout] / (1 + prediction)
            fold_losses.extend(np.abs(corrected - target) / target)
        losses.append(float(np.nanmean(fold_losses)))
        prediction = predict_forest(
            training,
            response,
            query,
            max(1, mtry),
            nodesize,
            500,
            int(rng.randint(2**31 - 1)),
        )
        predictions.append(raw_query / (1 + prediction))
    losses = np.asarray(losses)
    weights = np.exp(-losses)
    weights /= np.nansum(weights)
    return np.nansum(np.asarray(predictions) * weights[:, None], axis=0)


def fit_tiger_python(values, batch, qc, biological, *, seed, n_jobs):
    """Correct raw features using frozen selection and QC-only target
    estimation.
    """
    selected = _select_predictors(values, qc, biological)
    targets = np.array([_target_mean(row[qc]) for row in values])
    dense = np.nan_to_num(values, nan=0.0)
    levels = list(dict.fromkeys(batch.tolist()))
    noise_rng = np.random.RandomState(seed)
    responses = (dense[:, qc] - targets[:, None]) / targets[:, None]
    for response in responses:
        if np.all(response == 0):
            response[:] = noise_rng.normal(0.0005, 0.001, len(response))

    def fit_feature(feature):
        output = values[feature].copy()
        for name in levels:
            training = qc & (batch == name)
            query = batch == name
            if not training.any():
                raise ValueError(f"TIGER batch {name!r} has no training QC.")
            output[query] = _ensemble(
                dense[selected[feature]][:, training].T,
                responses[feature, (batch[qc] == name)],
                dense[feature, training],
                targets[feature],
                dense[selected[feature]][:, query].T,
                dense[feature, query],
                seed + feature + 1,
            )
        invalid = np.isnan(output) | (output < 0) | np.isnan(values[feature])
        output[invalid] = values[feature, invalid]
        return output

    output = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(fit_feature)(feature) for feature in range(len(values))
    )
    return np.vstack(output), {
        "selected_predictor_counts": [len(index) for index in selected],
        "selected_predictor_positions": [index.tolist() for index in selected],
        "targets": targets.tolist(),
        "training_qc_count": int(qc.sum()),
        "biological_selection_count": int(biological.sum()),
        "workers": n_jobs,
        "trees_per_forest": 500,
        "internal_cv_folds": 5,
        "correlation": "pearson",
        "order_predictor": False,
        "target": "pooled QC mean with outlier removal",
        "forest": (
            "Numba squared-error bootstrap CART; bootstrap-count node stopping"
        ),
    }
