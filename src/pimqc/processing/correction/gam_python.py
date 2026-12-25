"""Native Python fits for the original MetaNorm batch-wise GAM workers."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from joblib import Parallel, delayed
from scipy.linalg import eigh, null_space, solve
from scipy.optimize import minimize


def _initial_t_smoothing(x, unique_x, kernel, eigenvalues, eigenvectors):
    """Reproduce mgcv's initial.sp in its column-scaled spline coordinates.

    REML is invariant to a change of basis, but initial.sp uses *diagonal*
    design and penalty sums. Computing them after whitening can start the
    outer iteration in a different likelihood basin on short QC sequences.
    """
    dimension = len(eigenvalues)
    if len(unique_x) == dimension:
        directions = np.eye(dimension)
        penalty = kernel
    else:
        descending = np.argsort(eigenvalues)[::-1]
        directions = eigenvectors[:, descending]
        penalty = np.diag(eigenvalues[descending])
    constraints = np.stack([np.ones_like(unique_x), unique_x]) @ directions
    rotation = np.eye(dimension)
    # The thin-plate constructor places the two constrained directions last.
    for row_index, constraint in enumerate(constraints):
        cols = rotation[:, : dimension - row_index]
        v = constraint @ cols
        v[-1] += np.copysign(np.linalg.norm(v), v[-1])
        cols -= 2 * np.outer(cols @ v, v) / (v @ v)
    free = rotation[:, :-2]
    radial = (kernel @ directions @ free)[np.searchsorted(unique_x, x)]
    design = np.column_stack((radial, np.ones_like(x), x))
    rms = np.sqrt(np.mean(design**2, axis=0))
    design /= rms
    smooth_penalty = np.zeros((dimension, dimension))
    smooth_penalty[:-2, :-2] = (free.T @ penalty @ free) / np.outer(
        rms[:-2], rms[:-2]
    )

    # Absorb the sample-mean constraint, as smoothCon does before initial.sp.
    v = design.sum(axis=0)
    v[0] += np.copysign(np.linalg.norm(v), v[0])
    centered = (np.eye(dimension) - 2 * np.outer(v, v) / (v @ v))[:, 1:]
    diagonal = np.diag(centered.T @ smooth_penalty @ centered)
    penalized = diagonal > diagonal.max() * np.finfo(float).eps ** 0.8
    ss = diagonal[penalized]
    xx = np.sum((design @ centered[:, penalized]) ** 2, axis=0)
    smoothing = xx.mean() / ss.mean()
    while np.mean(xx / (xx + smoothing * ss)) > 0.4:
        smoothing *= 10.0
    while np.mean(xx / (xx + smoothing * ss)) < 0.4:
        smoothing /= 10.0
    # scat preinitializes log(df-3)=1.5 and scale=.8 on unit-SD responses.
    df = 3.0 + np.exp(1.5)
    return float(smoothing * (df + 1.0) / (df * 0.8**2))


@dataclass(frozen=True)
class _ThinPlateBasis:
    """Low-rank one-dimensional thin-plate basis with an identity penalty."""

    centers: np.ndarray
    transform: np.ndarray
    basis_dimension: int
    center: float
    scale: float
    initial_t_smoothing: float | None = None

    @classmethod
    def create(
        cls, x: np.ndarray, basis_dimension: int, scaled_t=False
    ) -> "_ThinPlateBasis":
        """Scale the predictor and construct the smooth basis."""
        center = float(np.mean(x))
        scale = float(np.ptp(x))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("GAM requires distinct finite order values.")
        normalized_x = (np.asarray(x, dtype=float) - center) / scale
        unique_x = np.unique(normalized_x)
        if unique_x.size < basis_dimension:
            raise ValueError("GAM basis dimension exceeds unique order values.")

        # mgcv's one-dimensional m=2 thin-plate kernel is proportional to
        # |x-z|^3.
        kernel = np.abs(unique_x[:, None] - unique_x[None, :]) ** 3
        eigenvalues, eigenvectors = eigh(kernel, check_finite=False)
        selected = np.argsort(np.abs(eigenvalues))[::-1][:basis_dimension]
        eigenvalues = eigenvalues[selected]
        eigenvectors = eigenvectors[:, selected]

        constraint = np.column_stack((np.ones(unique_x.size), unique_x))
        constrained = null_space(constraint.T @ eigenvectors)
        penalty = constrained.T @ (eigenvalues[:, None] * constrained)
        penalty_values, penalty_vectors = eigh(penalty, check_finite=False)
        tolerance = np.finfo(float).eps * max(
            1.0, np.max(np.abs(penalty_values))
        )
        if np.any(penalty_values <= tolerance):
            raise ValueError("GAM thin-plate penalty is not positive definite.")

        whitened = constrained @ (
            penalty_vectors / np.sqrt(penalty_values)[None, :]
        )
        transform = eigenvectors @ whitened
        initial = (
            _initial_t_smoothing(
                normalized_x, unique_x, kernel, eigenvalues, eigenvectors
            )
            if scaled_t
            else None
        )
        return cls(unique_x, transform, basis_dimension, center, scale, initial)

    @property
    def n_penalized(self) -> int:
        """Count basis terms outside the two-dimensional null space."""
        return self.basis_dimension - 2

    def __call__(self, cov, event_onset, nk, **kwargs):
        x = (
            np.asarray(cov, dtype=float).reshape(-1) - self.center
        ) / self.scale
        radial = np.abs(x[:, None] - self.centers[None, :]) ** 3
        return radial @ self.transform


def _model_matrix(x: np.ndarray, basis: _ThinPlateBasis) -> np.ndarray:
    return np.column_stack(
        (
            np.ones(len(x)),
            (x - basis.center) / basis.scale,
            basis(x, None, basis.n_penalized),
        )
    )


@lru_cache(maxsize=256)
def _cached_basis(
    coordinates: tuple, dimension: int, scaled_t=False
) -> _ThinPlateBasis:
    return _ThinPlateBasis.create(np.asarray(coordinates), dimension, scaled_t)


def _gaussian_reml_fit(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    basis: _ThinPlateBasis,
) -> tuple[np.ndarray, np.ndarray]:
    design = _model_matrix(x, basis)
    penalty = np.diag(np.r_[0.0, 0.0, np.ones(basis.n_penalized)])
    positive = weights > 0
    design = design[positive]
    response = y[positive]
    weights = weights[positive]
    n_effective = len(response)
    rank_penalty = basis.n_penalized

    weighted_cross = design.T @ (weights[:, None] * design)
    weighted_response = design.T @ (weights * response)

    def objective(parameters):
        smoothing, variance = np.exp(parameters)
        system = weighted_cross + smoothing * penalty
        try:
            coefficients = solve(system, weighted_response, assume_a="pos")
            residual = response - design @ coefficients
            rss = float(
                np.dot(weights, residual * residual)
                + smoothing * np.dot(coefficients[2:], coefficients[2:])
            )
            sign, logdet = np.linalg.slogdet(system)
            if sign <= 0 or not np.isfinite(rss) or rss <= 0:
                return np.inf, np.zeros(2)
            value = 0.5 * (
                (n_effective - 2) * parameters[1]
                + rss / variance
                + logdet
                - rank_penalty * parameters[0]
            )
            penalized_size = smoothing * np.dot(
                coefficients[2:], coefficients[2:]
            )
            penalty_trace = np.trace(
                solve(system, smoothing * penalty, assume_a="pos")
            )
            gradient = 0.5 * np.array(
                [
                    penalized_size / variance + penalty_trace - rank_penalty,
                    n_effective - 2 - rss / variance,
                ]
            )
            return value, gradient
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            return np.inf, np.zeros(2)

    # mgcv jointly optimizes log smoothing and log scale from a finite start.
    # Profiling scale and globally searching lambda can select another basin.
    initial_smoothing = np.mean(np.diag(weighted_cross)[2:])
    initial_variance = (
        np.average(
            (response - np.average(response, weights=weights)) ** 2,
            weights=weights,
        )
        / 10
    )
    initial = np.log(np.maximum([initial_smoothing, initial_variance], 1e-12))
    optimum = minimize(
        objective,
        initial,
        jac=True,
        method="L-BFGS-B",
        bounds=[(-30.0, 30.0), (-30.0, 30.0)],
        options={"ftol": 1e-12, "gtol": 1e-7, "maxiter": 200},
    )
    if not np.isfinite(optimum.fun):
        raise ValueError("Gaussian GAM REML smoothing-parameter fit failed.")
    smoothing = float(np.exp(optimum.x[0]))
    coefficients = solve(
        weighted_cross + smoothing * penalty,
        weighted_response,
        assume_a="pos",
    )
    return coefficients, design


def _tukey_bisquare_weights(residuals: np.ndarray) -> np.ndarray:
    finite = np.isfinite(residuals)
    result = np.zeros(len(residuals), dtype=float)
    if not finite.any():
        return np.ones(len(residuals), dtype=float)
    median = float(np.median(residuals[finite]))
    mad = float(
        np.median(np.abs(residuals[finite] - median)) / 0.6744897501960817
    )
    cutoff = 4.6851 * mad * 1.4826
    if cutoff <= 0 or not np.isfinite(cutoff):
        return np.ones(len(residuals), dtype=float)
    scaled = residuals[finite] / cutoff
    inside = np.abs(residuals[finite]) <= cutoff
    result[finite] = np.where(inside, (1.0 - scaled**2) ** 2, 0.0)
    if np.count_nonzero(result == 0) >= len(result) - 1:
        return np.ones(len(residuals), dtype=float)
    return result


def _fit_batch_rgam(x, y, basis_dimension):
    basis = _cached_basis(tuple(x), basis_dimension)
    first, design = _gaussian_reml_fit(
        x, y, np.ones(len(y), dtype=float), basis
    )
    robust_weights = _tukey_bisquare_weights(y - design @ first)
    try:
        second, _ = _gaussian_reml_fit(x, y, robust_weights, basis)
        return second, basis
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        return first, basis


def _fit_batch_tgam(x, y, basis_dimension, *, diagnostics=None):
    from .scaled_t_gam import fit_scaled_t_reml

    basis = _cached_basis(tuple(x), basis_dimension, scaled_t=True)
    coefficients = fit_scaled_t_reml(
        _model_matrix(x, basis),
        y,
        initial_smoothing=basis.initial_t_smoothing,
        diagnostics=diagnostics,
    )
    return coefficients, basis


def _r_batch_basis_dimension(n_observed: int, maximum: int, n_rows: int) -> int:
    dimension = min(n_observed - 3, maximum)
    if dimension > n_rows / 4:
        dimension = int(np.rint(n_rows / 4))
    return dimension


def _predict(coefficients, basis, x):
    return _model_matrix(np.asarray(x, dtype=float), basis) @ coefficients


def fit_metanorm_gam_python(
    log_values: np.ndarray,
    order: np.ndarray,
    batch: np.ndarray,
    qc_mask: np.ndarray,
    model: str,
    maximum_basis_dimension: int,
    *,
    n_jobs: int = 1,
) -> tuple[np.ndarray, dict]:
    """Return original MetaNorm worker-scale predictions for eligible rows."""
    if model not in {"rGAM", "tGAM"}:
        raise ValueError("model must be 'rGAM' or 'tGAM'.")
    n_features, n_samples = log_values.shape
    batch_levels = list(dict.fromkeys(batch.tolist()))

    def fit_feature(feature):
        feature_fit = np.isfinite(log_values[feature]) & qc_mask
        observed = np.isfinite(log_values[feature])
        if not observed.any():
            return np.full(n_samples, np.nan), {
                "feature_position": feature,
                "status": "empty",
            }
        feature_center = np.mean(log_values[feature, observed])
        maximum = min(int(maximum_basis_dimension), int(feature_fit.sum()) - 3)
        predictions = np.full(n_samples, np.nan, dtype=float)
        failures = []
        batch_fits = []
        for batch_name in batch_levels:
            batch_positions = np.flatnonzero(batch == batch_name)
            training = batch_positions[feature_fit[batch_positions]]
            if training.size == 0:
                continue
            dimension = (
                maximum
                if len(batch_levels) == 1
                else _r_batch_basis_dimension(
                    len(training), maximum, len(training)
                )
            )
            if dimension < 1:
                continue
            # mgcv's thin-plate constructor raises positive k < 3 to 3.
            dimension = max(3, dimension)
            x_train = order[training]
            y_train = log_values[feature, training]
            try:
                if model == "rGAM":
                    coefficients, basis = _fit_batch_rgam(
                        x_train, y_train, dimension
                    )
                else:
                    details = {
                        "batch": str(batch_name),
                        "training_qc": len(training),
                    }
                    batch_fits.append(details)
                    coefficients, basis = _fit_batch_tgam(
                        x_train, y_train, dimension, diagnostics=details
                    )
                query = batch_positions[
                    np.isfinite(log_values[feature, batch_positions])
                ]
                predictions[query] = _predict(coefficients, basis, order[query])
            except (ValueError, np.linalg.LinAlgError, ArithmeticError) as exc:
                # An unhandled batch fit error aborts the original per-feature
                # worker.
                predictions[:] = np.nan
                failures.append({"batch": str(batch_name), "error": str(exc)})
                break
        diagnostics = {
            "feature_position": feature,
            "status": "fit_failed" if failures else "ok",
            "failures": failures,
        }
        if model == "tGAM":
            diagnostics["batch_fits"] = batch_fits
        return log_values[feature] - predictions + feature_center, diagnostics

    fits = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(fit_feature)(feature) for feature in range(n_features)
    )
    return np.vstack([fit[0] for fit in fits]), {
        "features": [fit[1] for fit in fits],
        "workers": n_jobs,
        "basis": "one-dimensional thin-plate regression spline",
        "smoothing": "REML",
        "family": "Gaussian with bisquare refit"
        if model == "rGAM"
        else "scaled-t",
    }
