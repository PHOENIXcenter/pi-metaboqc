"""Numeric missForest-style imputation with the sklearn forest engine.

This implements the algorithm described by Stekhoven and Buehlmann (2012),
doi:10.1093/bioinformatics/btr597, using sklearn forests. It is not a copy of
the R package and does not claim numerical equivalence to it. Inputs have
samples in rows, numeric features in columns, and NaN for missing entries.

The iteration policy follows the numeric R convention: return the previous
iterate when change fails to decrease, unless the iteration cap was reached.
Forest kernels, random streams, and stopping constraints within individual
trees still differ between sklearn and R randomForest.
"""

from __future__ import annotations

from collections.abc import Callable
from numbers import Integral
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from ..forest import FastRandomForestRegressor as RandomForestRegressor


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def impute_numeric_rf(
    array: np.ndarray,
    seed: int = 123,
    max_iter: int = 10,
    n_trees: int = 100,
    *,
    n_jobs: int = 1,
    estimator_factory: Callable[..., Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return an imputed copy and auditable numeric iteration diagnostics.

    All columns must have at least one original observation. With missing
    values, at least two columns are required. Complete columns are never
    fitted or changed. Each target uses only its originally observed response
    rows, with all other features from the current sequentially updated
    iterate as predictors. ``estimator_factory`` supports cheap deterministic
    semantic checks; omit it for the actual sklearn benchmark.

    Each terminal node requires at least five observations, matching the
    numeric min.bucket passed by missForest to ranger. The engines count
    bootstrap multiplicities differently when enforcing node size.
    Separate per-fit seeds come from NumPy PCG64, not R's random seed stream.
    """
    max_iter = _positive_integer(max_iter, "max_iter")
    n_trees = _positive_integer(n_trees, "n_trees")
    n_jobs = _positive_integer(n_jobs, "n_jobs")
    original = np.array(array, dtype=np.float64, copy=True)
    if original.ndim != 2 or min(original.shape, default=0) == 0:
        raise ValueError("Input must be a nonempty samples-by-features matrix.")
    if np.isinf(original).any():
        raise ValueError(
            "Input may contain finite numbers and NaN, not infinity."
        )
    missing = np.isnan(original)
    missing_counts = missing.sum(axis=0)
    if np.any(missing_counts == original.shape[0]):
        raise ValueError(
            "An all-missing feature has no original response data."
        )
    n_features = original.shape[1]
    if missing.any() and n_features < 2:
        raise ValueError("A missing target needs at least one other predictor.")

    # Stable sorting preserves input order when missing counts are equal.
    order = np.argsort(missing_counts, kind="stable")
    targets = order[missing_counts[order] > 0]
    max_features = max(1, int(np.sqrt(n_features)))
    parameters = {
        "n_estimators": n_trees,
        "max_features": max_features,
        "min_samples_split": 5,
        "min_samples_leaf": 5,
        "n_jobs": n_jobs,
        "bootstrap": True,
    }
    diagnostics: dict[str, Any] = {
        "method": "independent_numeric_missforest_style_sklearn",
        "shape": list(original.shape),
        "seed": int(seed),
        "max_iter": max_iter,
        "missing_cells": int(missing.sum()),
        "target_column_count": int(targets.size),
        "forest_parameters": parameters,
        "rng": "numpy.default_rng PCG64; independent integer per forest fit",
        "change_definition": "sum((new-old)^2)/sum(new^2), all matrix cells",
        "changes": [],
        "iterations": 0,
        "returned_iteration": 0,
        "forest_fits": 0,
        "stopping_reason": "no_missing_values",
        "kernel_equivalence": False,
        "semantics": (
            "sklearn min_samples_leaf=5 corresponds to ranger min.bucket=5 "
            "for numeric responses. Bootstrap counts, split logic and RNG "
            "are engine specific."
        ),
    }
    if not targets.size:
        return original, diagnostics

    filled = original.copy()
    means = np.nanmean(original, axis=0)
    filled[missing] = np.broadcast_to(means, original.shape)[missing]
    factory = estimator_factory or RandomForestRegressor
    rng = np.random.default_rng(seed)
    previous_change = np.inf
    # Observation locations never change; predictor values do change after
    # every target update. Cache indices only, preserving sequential fitting.
    feature_indices = np.arange(n_features)
    target_indices = [
        (
            int(target),
            ~missing[:, target],
            feature_indices[feature_indices != target],
        )
        for target in targets
    ]

    for iteration in range(1, max_iter + 1):
        previous = filled.copy()
        for target, observed, predictors in target_indices:
            fit_seed = int(rng.integers(0, np.iinfo(np.int32).max))
            forest = factory(**parameters, random_state=fit_seed)
            forest.fit(
                filled[np.ix_(observed, predictors)],
                original[observed, target],
            )
            predicted = np.asarray(
                forest.predict(filled[np.ix_(~observed, predictors)]),
                dtype=np.float64,
            )
            if predicted.shape != (int((~observed).sum()),):
                raise ValueError(
                    "A forest returned the wrong prediction shape."
                )
            if not np.isfinite(predicted).all():
                raise ValueError("A forest returned a nonfinite prediction.")
            filled[~observed, target] = predicted

        # Rescaling both iterates avoids overflow without changing the ratio.
        magnitude = max(
            float(np.abs(filled).max()), float(np.abs(previous).max())
        )
        if magnitude == 0:
            change = 0.0
        else:
            scaled_new, scaled_old = filled / magnitude, previous / magnitude
            numerator = float(np.square(scaled_new - scaled_old).sum())
            denominator = float(np.square(scaled_new).sum())
            change = numerator / denominator if denominator > 0 else np.inf
        diagnostics["changes"].append(float(change))
        diagnostics["iterations"] = iteration
        diagnostics["forest_fits"] += len(targets)

        # The cap wins if a non-decrease occurs on the final allowed iterate.
        if iteration == max_iter:
            diagnostics["returned_iteration"] = iteration
            diagnostics["stopping_reason"] = "max_iter"
            return filled, diagnostics
        if change >= previous_change:
            diagnostics["returned_iteration"] = iteration - 1
            diagnostics["stopping_reason"] = "non_decreasing_change"
            return previous, diagnostics
        previous_change = change

    raise AssertionError("The iteration cap must return from the loop.")


def prepare_rf_frame(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Choose identical observable axes for both supported RF engines.

    A completely unobserved sample or feature supplies no usable predictor
    information. Its gaps remain unresolved for the stage delivery policy.
    Fewer than two observed feature/sample axes cannot support this model.
    """
    if not frame.index.is_unique or not frame.columns.is_unique:
        raise ValueError(
            "RF imputation requires unique feature and sample labels."
        )
    values = frame.to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError("RF imputation accepts finite values and NaN only.")
    rows = frame.notna().any(axis=1)
    columns = frame.notna().any(axis=0)
    supported = frame.loc[rows, columns].astype(float).copy()
    diagnostics = {
        "input_features": len(frame.index),
        "input_samples": len(frame.columns),
        "unsupported_features": int((~rows).sum()),
        "unsupported_samples": int((~columns).sum()),
        "supported_features": len(supported.index),
        "supported_samples": len(supported.columns),
        "support_policy": (
            "observed axes; at least two features and samples; no synthetic "
            "predictor rows"
        ),
    }
    if min(supported.shape, default=0) < 2:
        supported = supported.iloc[:0, :0]
        diagnostics["support_status"] = "insufficient_observable_axes"
    else:
        diagnostics["support_status"] = "supported"
    return supported, diagnostics


def impute_rf(
    frame: pd.DataFrame,
    *,
    n_estimators: int = 100,
    max_iter: int = 10,
    global_seed: int = 123,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Impute supported cells without altering observations or axis labels.

    This numerical implementation uses the missForest outer loop with
    sklearn RandomForestRegressor. AUTO and fixed RF use this same kernel.
    """
    n_estimators = _positive_integer(n_estimators, "n_estimators")
    n_jobs = _positive_integer(n_jobs, "n_jobs")
    max_iter = _positive_integer(max_iter, "max_iter")
    supported, support = prepare_rf_frame(frame)
    result = frame.copy(deep=True)
    diagnostics: dict[str, Any] = {
        **support,
        "method": "RF",
        "implementation": "python",
        "engine": "sklearn.ensemble.RandomForestRegressor",
        "python_estimator": "pimqc.processing.forest.FastRandomForestRegressor",
        "package": "scikit-learn",
        "package_version": sklearn.__version__,
        "seed": int(global_seed),
        "n_estimators": n_estimators,
        "n_jobs": n_jobs,
        "max_iter": max_iter,
        "iterations": 0,
        "returned_iteration": 0,
        "forest_fits": 0,
        "oob_error_computed": False,
        "eligible_for_auto": False,
        "stopping_reason": "insufficient_observable_axes"
        if supported.empty
        else "no_missing_values",
    }
    if not supported.empty and supported.isna().any().any():
        values, details = impute_numeric_rf(
            supported.to_numpy().T,
            seed=global_seed,
            max_iter=max_iter,
            n_trees=n_estimators,
            n_jobs=n_jobs,
        )
        result.loc[supported.index, supported.columns] = values.T
        diagnostics.update(details)
        diagnostics["method"] = "RF"
    observed = frame.notna().to_numpy()
    if not np.array_equal(
        result.to_numpy()[observed], frame.to_numpy()[observed]
    ):
        raise ValueError("RF imputation altered observed values.")
    diagnostics["predicted_cells"] = int(
        (frame.isna() & result.notna()).to_numpy().sum()
    )
    diagnostics["unresolved_cells"] = int(result.isna().to_numpy().sum())
    result.attrs["rf"] = diagnostics
    return result
