"""Local least-squares imputation following the pcaMethods iteration."""

import numpy as np
import pandas as pd


_GINV_RCOND = np.sqrt(np.finfo(float).eps)
_ITERATION_TOL = 0.001
_MAX_STEPS = 100
_MIN_OBSERVED = 3
_BATCH_ROWS = 64


def training_support(observed: np.ndarray, n_neighbors: int) -> dict:
    """Find the fitting path and minimum data requirements in one block."""
    available_samples = observed.any(axis=0)
    counts = observed.sum(axis=1)
    eligible = counts >= _MIN_OBSERVED
    complete = eligible & (counts == available_samples.sum())
    effective_k = min(n_neighbors, max(0, int(eligible.sum()) - 1))
    return {
        "eligible": eligible,
        "complete": complete,
        "available_samples": available_samples,
        "effective_k": effective_k,
        "mode": (
            "unsupported"
            if effective_k == 0
            else "complete_references"
            if complete.sum() >= effective_k
            else "all_features_iterative"
        ),
    }


def _normalise_rows(values: np.ndarray) -> np.ndarray:
    centered = values - values.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1)
    # Correlation of a constant vector is undefined. Such features supply
    # no correlation-based support for a neighbourhood.
    return np.divide(
        centered,
        norms[:, None],
        out=np.full_like(centered, np.nan),
        where=norms[:, None] > 0,
    )


def _fit_complete(values, observed, eligible, complete, n_neighbors):
    fitted = values.copy()
    reference = values[complete]
    for row in np.flatnonzero(eligible & ~complete):
        present = observed[row]
        target = values[row, present]
        training = reference[:, present]
        target_unit = _normalise_rows(target[None, :])[0]
        scores = np.abs(_normalise_rows(training) @ target_unit)
        ranked = np.argsort(-scores, kind="stable")[:n_neighbors]
        neighbours = ranked[np.isfinite(scores[ranked])]
        if not neighbours.size:
            continue
        try:
            weights, _, rank, _ = np.linalg.lstsq(
                training[neighbours].T,
                target,
                rcond=_GINV_RCOND,
            )
        except np.linalg.LinAlgError:
            continue
        if rank:
            prediction = reference[neighbours][:, ~present].T @ weights
            fitted[row, ~present] = np.where(
                np.isfinite(prediction), prediction, np.nan
            )
    return fitted


def _iterative_neighbours(current, eligible, targets, n_neighbors):
    """Rank initialized correlations once, excluding the actual target row."""
    candidates = np.flatnonzero(eligible)
    normalized = _normalise_rows(current)
    blocks = []
    for start in range(0, len(targets), _BATCH_ROWS):
        rows = targets[start : start + _BATCH_ROWS]
        scores = np.abs(normalized[rows] @ normalized[candidates].T)
        scores[rows[:, None] == candidates] = np.nan
        ranked = np.argsort(-scores, axis=1, kind="stable")[:, :n_neighbors]
        valid = np.isfinite(np.take_along_axis(scores, ranked, axis=1))
        supported = valid.any(axis=1)
        if supported.any():
            blocks.append(
                (
                    rows[supported],
                    candidates[ranked[supported]],
                    valid[supported],
                )
            )
    return blocks


def _fit_iterative(values, observed, eligible, complete, n_neighbors):
    # The original R orientation is samples by features. Its row means
    # are the measured cross-feature mean of each sample.
    sample_means = np.nanmean(values, axis=0)
    current = np.where(observed, values, sample_means)
    targets = np.flatnonzero(eligible & ~complete)
    blocks = _iterative_neighbours(current, eligible, targets, n_neighbors)
    if not blocks:
        return values.copy(), 0, False
    fitted_rows = np.concatenate([rows for rows, _, _ in blocks])
    targets = np.where(observed, values, 0.0)
    previous_norm = np.linalg.norm(current)
    for step in range(1, _MAX_STEPS + 1):
        updated = current.copy()
        for rows, neighbours, valid in blocks:
            known = observed[rows]
            predictors = np.swapaxes(current[neighbours], 1, 2)
            predictors = np.where(valid[:, None, :], predictors, 0)
            # Zero rows keep different missingness patterns batchable and
            # leave the nonzero singular values/least-squares fit unchanged.
            design = np.where(known[:, :, None], predictors, 0)
            try:
                u, singular, vh = np.linalg.svd(design, full_matrices=False)
            except np.linalg.LinAlgError:
                return values.copy(), step, False
            rhs = np.matmul(u.swapaxes(1, 2), targets[rows, :, None])[:, :, 0]
            keep = singular > (_GINV_RCOND * singular[:, :1])
            scaled = np.divide(
                rhs, singular, out=np.zeros_like(rhs), where=keep
            )
            weights = vh.swapaxes(1, 2) @ scaled[:, :, None]
            predictions = (predictors @ weights)[:, :, 0]
            updated[rows] = np.where(known, values[rows], predictions)
        if not np.isfinite(updated[fitted_rows]).all():
            return values.copy(), step, False
        with np.errstate(over="ignore", invalid="ignore"):
            change = np.linalg.norm(updated - current) / previous_norm
        if not np.isfinite(change):
            return values.copy(), step, False
        if change <= _ITERATION_TOL:
            fitted = values.copy()
            fitted[fitted_rows] = updated[fitted_rows]
            return fitted, step, True
        current = updated
        previous_norm = np.linalg.norm(current)
    # A finite intermediate iterate does not establish convergence. Let
    # the stage choose an alternate candidate for unsupported predictions.
    return values.copy(), _MAX_STEPS, False


def impute_lls(frame: pd.DataFrame, n_neighbors: int = 15) -> pd.DataFrame:
    """Reconstruct missing entries, leaving unsupported entries unresolved.

    Use complete references when the requested neighbourhood is available.
    Otherwise use pcaMethods' synchronous all-feature iteration with corrected
    neighbour indexing. The numeric and fallback policies belong to the stage.
    """
    if n_neighbors < 1:
        raise ValueError("LLS needs at least one neighbour.")
    values = frame.to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError(
            "LLS training accepts finite values and missing entries."
        )
    # Resolve correlation ties by feature identity so a reordering alone
    # does not change neighbours.
    order = np.argsort(frame.index.map(str).to_numpy(), kind="stable")
    observed = np.isfinite(values[order])
    support = training_support(observed, n_neighbors)
    available = support["available_samples"]
    complete = support["complete"]
    eligible = support["eligible"]
    effective_k = support["effective_k"]
    mode = support["mode"]
    fit = values[order][:, available]
    present = observed[:, available]
    steps = 0
    converged = mode == "complete_references"
    if mode == "complete_references":
        fit = _fit_complete(fit, present, eligible, complete, effective_k)
    elif mode == "all_features_iterative":
        fit, steps, converged = _fit_iterative(
            fit,
            present,
            eligible,
            complete,
            effective_k,
        )
    result = values.copy()
    result[np.ix_(order, np.flatnonzero(available))] = fit
    output = pd.DataFrame(result, index=frame.index, columns=frame.columns)
    output.attrs["lls"] = {
        "mode": mode,
        "complete_references": int(complete.sum()),
        "effective_k": effective_k,
        "iteration_steps": steps,
        "converged": converged,
        "unresolved_cells": int(np.isnan(result).sum()),
    }
    return output
