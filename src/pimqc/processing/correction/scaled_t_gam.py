"""Laplace REML for MetaNorm's identity-link, one-smooth scaled-t GAM.

The first two columns of the whitened thin-plate design span the penalty
null space. The remaining coefficients have a common quadratic penalty.
"""

from __future__ import annotations

import numpy as np
from scipy.special import betaln, digamma


def _location_fit(design, response, smoothing, scale, df, start):
    """Find the penalized likelihood mode at fixed distribution parameters."""
    penalty = np.r_[0.0, 0.0, np.full(design.shape[1] - 2, smoothing)]
    diagonal = np.diag_indices(len(penalty))
    coefficients = start.copy()
    residual = response - design @ coefficients
    spread = df * scale**2
    for _ in range(80):
        fraction = 1.0 / (spread + residual**2)
        weights = (df + 1.0) * fraction
        curvature = weights * (1.0 - 2.0 * residual**2 * fraction)
        hessian = design.T @ (curvature[:, None] * design)
        hessian[diagonal] += penalty
        score = design.T @ (weights * residual) - penalty * coefficients
        try:
            np.linalg.cholesky(hessian)
            step = np.linalg.solve(hessian, score)
        except np.linalg.LinAlgError:
            # Positive conditional scale-mixture weights majorize the loss.
            system = design.T @ (weights[:, None] * design)
            system[diagonal] += penalty
            step = np.linalg.solve(system, score)
        if np.max(np.abs(design @ step)) <= 1e-9 * max(scale, 1.0):
            break
        deviance = (df + 1.0) * np.log1p(residual**2 / spread).sum() + np.dot(
            penalty, coefficients**2
        )
        for _ in range(24):
            trial = coefficients + step
            trial_residual = response - design @ trial
            trial_deviance = (df + 1.0) * np.log1p(
                trial_residual**2 / spread
            ).sum() + np.dot(penalty, trial**2)
            if trial_deviance <= deviance + 1e-12 * (1.0 + abs(deviance)):
                coefficients, residual = trial, trial_residual
                break
            step *= 0.5
        else:
            raise ValueError(
                "Scaled-t location iteration failed to decrease the deviance."
            )
    else:
        raise ValueError("Scaled-t location iteration did not converge.")
    return coefficients, residual, hessian, penalty


def _profile(parameters, design, response, start):
    """Negative Laplace REML and its gradient at the penalized location mode."""
    log_smoothing, log_scale, log_df_offset = parameters
    smoothing, scale, df_offset = np.exp(parameters)
    df = 3.0 + df_offset
    coefficients, residual, hessian, penalty = _location_fit(
        design, response, smoothing, scale, df, start
    )
    factor = np.linalg.cholesky(hessian)
    inverse = np.linalg.solve(
        factor.T, np.linalg.solve(factor, np.eye(len(penalty)))
    )
    n, dimension = design.shape
    rank = dimension - 2
    spread = df * scale**2
    fraction = 1.0 / (spread + residual**2)
    tail = residual**2 * fraction
    log_tail = np.log1p(residual**2 / spread)
    amplitude = df + 1.0
    weights = amplitude * fraction
    curvature = weights * (1.0 - 2.0 * tail)
    quadratic = np.dot(penalty, coefficients**2)
    # At the Gaussian limit subtraction of two nearly equal digammas
    # corrupts the curvature in the outer df iteration. Use the expansion
    # of the log-gamma ratio and its derivative in that regime.
    if df > 100.0:
        inv_df = 1.0 / df
        log_normalizer = (
            0.5 * np.log(2 * np.pi)
            + inv_df / 4
            - inv_df**3 / 24
            + inv_df**5 / 20
        )
        grad_df_normalizer = -(inv_df**2) / 4 + inv_df**4 / 8 - inv_df**6 / 4
    else:
        log_normalizer = 0.5 * np.log(df) + betaln(0.5 * df, 0.5)
        grad_df_normalizer = 0.5 * (
            1.0 / df + digamma(0.5 * df) - digamma(0.5 * amplitude)
        )
    value = (
        n * (log_scale + log_normalizer)
        + 0.5 * (amplitude * log_tail.sum() + quadratic - rank * log_smoothing)
        + np.log(np.diag(factor)).sum()
    )

    # Implicit derivatives of the mode contribute to the curvature determinant.
    log_scale_weight = -2.0 * (1.0 - tail) * weights
    log_df_weight = df_offset * (1.0 / amplitude - (1.0 - tail) / df) * weights
    score_derivatives = np.column_stack(
        (
            -penalty * coefficients,
            design.T @ (residual * log_scale_weight),
            design.T @ (residual * log_df_weight),
        )
    )
    residual_derivatives = -design @ (inverse @ score_derivatives)
    dw_dr = -2.0 * weights * residual * fraction * (3.0 - 4.0 * tail)
    dw_ds = -2.0 * weights * (1.0 - tail) * (1.0 - 4.0 * tail)
    dw_dv = df_offset * (curvature / amplitude + 0.5 * dw_ds / df)
    leverage = np.sum((design @ inverse) * design, axis=1)
    trace_grad = leverage @ (dw_dr[:, None] * residual_derivatives)
    trace_grad[0] += np.dot(np.diag(inverse), penalty)
    trace_grad[1] += leverage @ dw_ds
    trace_grad[2] += leverage @ dw_dv
    gradient = 0.5 * trace_grad + np.array(
        [
            0.5 * (quadratic - rank),
            n - amplitude * tail.sum(),
            df_offset
            * (
                n * grad_df_normalizer
                + 0.5 * (log_tail.sum() - amplitude * tail.sum() / df)
            ),
        ]
    )
    return value, gradient, coefficients


def _estimate_parameters(parameters, design, response, start):
    """Modified Newton search on the three-dimensional restricted likelihood."""
    value, gradient, mode = _profile(parameters, design, response, start)
    lower = np.array([-30.0, -17.0, -20.0])
    upper = np.array([30.0, 8.0, 16.0])
    for _ in range(65):
        # Differentiate the implicit score, keeping all perturbations in
        # the same coefficient basin by starting from the current mode.
        hessian = np.empty((3, 3))
        for j in range(3):
            perturbed = parameters.copy()
            perturbed[j] += 1e-4
            try:
                derivative = _profile(perturbed, design, response, mode)[1]
                hessian[:, j] = (derivative - gradient) / 1e-4
            except (ValueError, np.linalg.LinAlgError):
                # The other side of a nearly singular curvature boundary
                # may still admit a well-defined one-sided derivative.
                perturbed[j] -= 2e-4
                try:
                    derivative = _profile(perturbed, design, response, mode)[1]
                    hessian[:, j] = (gradient - derivative) / 1e-4
                except (ValueError, np.linalg.LinAlgError):
                    return mode, parameters, "step_failure"
        hessian = (hessian + hessian.T) * 0.5
        tolerance = 2e-7 * (1.0 + abs(value))
        active = (abs(gradient) > tolerance * 0.1) | (
            abs(hessian.diagonal()) > tolerance * 0.1
        )
        active &= ~(
            ((parameters <= lower) & (gradient > 0))
            | ((parameters >= upper) & (gradient < 0))
        )
        if not active.any():
            return mode, parameters, "converged"
        curv, rotation = np.linalg.eigh(hessian[np.ix_(active, active)])
        if np.max(
            np.abs(gradient[active])
        ) < tolerance and curv.min() >= -1e-8 * max(1.0, curv.max()):
            return mode, parameters, "converged"
        denom = np.maximum(abs(curv), 1e-9 * max(np.max(abs(curv)), 1.0))
        newton = np.zeros(3)
        newton[active] = -rotation @ ((rotation.T @ gradient[active]) / denom)
        newton *= min(1.0, 5.0 / np.max(abs(newton)))
        steepest = -gradient / np.max(abs(gradient))

        def trial(step):
            theta = np.clip(parameters + step, lower, upper)
            step = theta - parameters
            try:
                score, grad, beta = _profile(theta, design, response, mode)
            except (ValueError, np.linalg.LinAlgError):
                return None
            change = score - value
            predicted = gradient @ step + 0.5 * step @ hessian @ step
            error = abs(change - predicted) / (
                max(abs(change), abs(predicted)) + tolerance
            )
            return (score, grad, beta, theta), error

        best = None
        used_gradient = False
        step = newton
        for halving in range(30):
            result = trial(step)
            if (
                result is not None
                and result[0][0] < value
                and (result[1] < 0.8 or halving > 5)
            ):
                best = result[0]
                break
            if halving == 3:
                step = (
                    steepest
                    * min(np.linalg.norm(step), 2.0)
                    / np.linalg.norm(steepest)
                )
                used_gradient = True
            else:
                step = step * 0.5
        if np.any(curv <= 0) and not used_gradient:
            # mgcv compares a steepest-descent step to the modified Newton
            # step when the outer Hessian is indefinite.
            step = steepest
            for _ in range(18):
                result = trial(step)
                if result is not None and result[1] < 0.8:
                    if result[0][0] < value and (
                        best is None or result[0][0] < best[0]
                    ):
                        best = result[0]
                    else:
                        break
                step = step * 0.5
        if best is None:
            if np.max(abs(gradient[active])) < 20 * tolerance:
                return mode, parameters, "converged"
            return mode, parameters, "step_failure"
        # At a near-singular observed-information boundary the REML score
        # can continue moving as the optimum advances by sub-micro steps.
        if np.max(abs(best[3] - parameters)) < 1e-6:
            return best[2], best[3], "step_failure"
        value, gradient, mode, parameters = best
    return mode, parameters, "iteration_limit"


def fit_scaled_t_reml(
    design: np.ndarray,
    response: np.ndarray,
    *,
    initial_smoothing: float,
    diagnostics: dict | None = None,
) -> np.ndarray:
    """Estimate smoothing, residual scale and degrees of freedom, then
    location.
    """
    design = np.asarray(design, dtype=float)
    response = np.asarray(response, dtype=float)
    if (
        response.ndim != 1
        or design.ndim != 2
        or design.shape[0] != response.size
        or design.shape[1] < 3
        or design.shape[0] < design.shape[1]
    ):
        raise ValueError(
            "Scaled-t GAM requires an aligned thin-plate design and response."
        )
    if not np.isfinite(initial_smoothing) or initial_smoothing <= 0:
        raise ValueError(
            "Scaled-t GAM requires a finite positive starting smoothing "
            "parameter."
        )
    if not np.isfinite(response).all() or not np.isfinite(design).all():
        raise ValueError("Scaled-t GAM requires finite training data.")
    if np.ptp(response) == 0:
        if diagnostics is not None:
            diagnostics.update(status="constant")
        coefficients = np.zeros(design.shape[1])
        coefficients[0] = response[0]
        return coefficients
    # Normalize around the fitted intercept to make absolute tolerances
    # comparable across features. Both scale and quadratic penalty transform.
    center = response.mean()
    unit = response.std(ddof=1)
    y = (response - center) / unit
    initial = np.linalg.lstsq(design, y, rcond=None)[0]
    parameters = np.array([np.log(initial_smoothing), np.log(0.8), 1.5])

    coefficients, fitted, status = _estimate_parameters(
        parameters, design, y, initial
    )
    if diagnostics is not None:
        diagnostics.update(
            status=status,
            smoothing=float(np.exp(fitted[0]) / unit**2),
            scale=float(np.exp(fitted[1]) * unit),
            df=float(3.0 + np.exp(fitted[2])),
        )
    coefficients = coefficients * unit
    coefficients[0] += center
    return coefficients
