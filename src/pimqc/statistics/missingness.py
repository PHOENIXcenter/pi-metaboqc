"""Pure Python distribution diagnostics with explicit R-reference contracts.

The rank statistic follows tpepler/nonpar's Cucconi test. The truncated
normal KS statistic and Monte Carlo rules follow truncgof::ks.test/mctest.
These are diagnostics of specified distributions, not MAR/MNAR classifiers.
R is used only in optional reference tests, never imported by this module.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri
from scipy.stats import rankdata


@dataclass
class DistributionTestResult:
    """Diagnostic result, including failure and resampling provenance."""

    statistic: float | None = None
    p_value: float | None = None
    status: str = "ok"
    n_observed: int = 0
    n_reference: int | None = None
    n_removed: int = 0
    requested_replicates: int = 0
    completed_replicates: int = 0
    seed: int | None = None
    resampling_source: str = "generated"
    reason: str | None = None
    details: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        """Return a JSON-compatible record for a stage audit."""
        return asdict(self)


def _finite_vector(values) -> tuple[np.ndarray, int]:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError("A one-dimensional observation vector is required.")
    keep = np.isfinite(array)
    return array[keep], int((~keep).sum())


def cucconi_statistic(x, y) -> float:
    """Compute the original two-sample location/scale rank statistic.

    Finite filtering occurs before ranking in both parity backends. Ties use
    average ranks, matching R's rank default on finite inputs.
    """
    x, _ = _finite_vector(x)
    y, _ = _finite_vector(y)
    m, n = len(x), len(y)
    if min(m, n) < 2:
        raise ValueError("Cucconi needs at least two observations per group.")
    ranks = rankdata(np.concatenate((x, y)), method="average")[m:]
    return float(_cucconi_from_ranks(ranks, m, n))


def _cucconi_from_ranks(ranks, m, n):
    total = m + n
    denom = np.sqrt(
        m * n * (total + 1) * (2 * total + 1) * (8 * total + 11) / 5
    )
    expected = n * (total + 1) * (2 * total + 1)
    u = (6 * np.sum(ranks**2, axis=-1) - expected) / denom
    v = (6 * np.sum((total + 1 - ranks) ** 2, axis=-1) - expected) / denom
    rho = 2 * (total**2 - 4) / ((2 * total + 1) * (8 * total + 11)) - 1
    return (u**2 + v**2 - 2 * rho * u * v) / (2 * (1 - rho**2))


def cucconi_test(
    x,
    y,
    *,
    permutations=None,
    reps=1000,
    seed=123,
    rank_missing_last=False,
    random_stream=None,
):
    """Original Cucconi permutation protocol, with optional shared indices.

    Indices refer to the pooled x then y vectors after the chosen missing
    value handling. The MetabImpute profile retains missing positions
    with base R's order-dependent final ranks. The R
    reference uses mean(C_perm >= C), without the SciPy add-one correction.
    An externally fitted/generated reference is not automatically an
    independent second sample; callers must justify its calibration.
    """
    finite_x, nx = _finite_vector(x)
    finite_y, ny = _finite_vector(y)
    if rank_missing_last:
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        nx = ny = 0
    else:
        x, y = finite_x, finite_y
    pooled = np.concatenate((x, y))
    result = DistributionTestResult(
        n_observed=len(finite_x),
        n_reference=len(y),
        n_removed=nx + ny,
        seed=int(seed),
        resampling_source=(
            "shared_permutations" if permutations is not None else "generated"
        ),
        details={
            "reference": "tpepler/nonpar::cucconi.test",
            "p_formula": "mean(C_perm >= C)",
            "n_ranked_observations": len(x),
            "ties": "average",
            "finite_policy": (
                "rank_missing_last" if rank_missing_last else "omit_before_rank"
            ),
        },
    )
    finite = np.isfinite(pooled)
    if (
        min(len(x), len(y)) < 2
        or not finite.any()
        or (finite.all() and np.ptp(pooled) == 0)
    ):
        result.status = "insufficient_evidence"
        result.reason = "Too few observations or a constant pooled vector."
        return result
    if permutations is None:
        if not isinstance(reps, (int, np.integer)) or reps < 1:
            raise ValueError("reps must be a positive integer.")
        if random_stream is None:
            rng = np.random.default_rng(seed)
            permutations = np.array(
                [rng.permutation(len(pooled)) for _ in range(reps)]
            )
        else:
            permutations = random_stream.permutations(len(pooled), reps)
            result.resampling_source = "R_compatible_stream"
    permutations = np.asarray(permutations)
    total = len(x) + len(y)
    if (
        permutations.ndim != 2
        or permutations.shape[1] != total
        or permutations.shape[0] < 1
        or permutations.dtype.kind not in "iu"
        or not np.all(np.sort(permutations, axis=1) == np.arange(total))
    ):
        raise ValueError("Each shared permutation must contain every index.")
    ranks = np.empty(total, dtype=float)
    ranks[finite] = rankdata(pooled[finite], method="average")
    ranks[~finite] = np.arange(finite.sum() + 1, total + 1)
    observed = float(_cucconi_from_ranks(ranks[len(x) :], len(x), len(y)))
    reference_order = permutations[:, len(x) :]
    sample_ranks = ranks[reference_order]
    if not finite.all():
        # The original test ranks again after shuffling the pooled vector.
        # Number of missing entries in the reference suffix after each entry.
        # Subtract from total to assign only the needed final ranks.
        suffix = ~finite[reference_order]
        final_ranks = total + 1 - np.cumsum(suffix[:, ::-1], axis=1)[:, ::-1]
        sample_ranks = np.where(suffix, final_ranks, sample_ranks)
    null = _cucconi_from_ranks(sample_ranks, len(x), len(y))
    result.statistic = observed
    result.p_value = float(np.mean(null >= observed))
    result.requested_replicates = result.completed_replicates = len(null)
    return result


def truncated_ks_statistic(
    x, *, mean, sd, threshold=-np.inf, alternative="two.sided"
):
    """truncgof's sqrt(n)-scaled statistic for a left-truncated normal."""
    values, _ = _finite_vector(x)
    if len(values) < 2:
        raise ValueError("KS needs at least two finite observations.")
    if not np.isfinite(mean) or not np.isfinite(sd) or sd <= 0:
        raise ValueError("Normal reference mean/sd must be finite; sd > 0.")
    if np.isnan(threshold) or np.isposinf(threshold):
        raise ValueError("threshold must be finite or negative infinity.")
    if values.min() < threshold:
        raise ValueError("Observed values must not fall below threshold.")
    cdf_h = ndtr((threshold - mean) / sd)
    survivor = 1 - cdf_h
    if survivor <= np.finfo(float).eps:
        raise ValueError("Reference tail is numerically indistinguishable.")
    cdf = ndtr((np.sort(values) - mean) / sd)
    count = len(values)
    j = np.arange(1, count + 1)
    # Preserve the original arithmetic ordering for reference comparison.
    plus = (
        np.sqrt(count) / survivor * np.max(cdf_h + j / count * survivor - cdf)
    )
    minus = (
        np.sqrt(count)
        / survivor
        * np.max(cdf - (cdf_h + (j - 1) / count * survivor))
    )
    if alternative not in {"two.sided", "less", "greater"}:
        raise ValueError("Unknown KS alternative.")
    return float(
        {"two.sided": max(plus, minus), "less": minus, "greater": plus}[
            alternative
        ]
    )


def _fit_truncated_normal(values, start, threshold, *, legacy_stopping=False):
    """BFGS refit in mean/sd coordinates, with R's .001 gradient step.

    The independent reference kernel uses SciPy BFGS and reports failure
    explicitly. MetabImpute uses R's relative objective stopping rule with
    unscaled raw intensity parameters and keeps the final finite iterate.
    """
    penalty = -np.log(np.finfo(float).tiny) * len(values)
    observations = values[values > threshold]
    root_two_pi = np.sqrt(2 * np.pi)

    def objective(parameters):
        mean, sd = parameters
        if not np.isfinite(mean) or not np.isfinite(sd) or sd <= 0:
            return penalty
        survivor = 1 - ndtr((threshold - mean) / sd)
        if survivor <= 0:
            return penalty
        z = (observations - mean) / sd
        density = np.exp(-(z * z) / 2) / root_two_pi / sd / survivor
        valid = density[density > 0]
        result = -np.sum(np.log(valid))
        return float(result) if np.isfinite(result) else penalty

    def gradient(parameters):
        mean, sd = parameters
        step = 0.001
        return np.array(
            [
                objective((mean + step, sd)) - objective((mean - step, sd)),
                objective((mean, sd + step)) - objective((mean, sd - step)),
            ]
        ) / (2 * step)

    if legacy_stopping:
        parameters = _bfgs_relative_objective(
            objective, gradient, np.asarray(start)
        )
    else:
        fit = minimize(
            objective,
            np.asarray(start),
            jac=gradient,
            method="BFGS",
            options={"gtol": 1e-5, "maxiter": 1000},
        )
        if not fit.success:
            raise RuntimeError(f"Truncated-normal BFGS failed: {fit.message}")
        parameters = fit.x
    if not np.isfinite(parameters).all() or parameters[1] <= 0:
        raise RuntimeError("Truncated-normal BFGS returned invalid parameters.")
    return float(parameters[0]), float(parameters[1])


def _bfgs_relative_objective(objective, jacobian, start):
    """Solve a small unscaled BFGS problem with optim's default objective
    tolerance.
    """
    relative_tolerance = np.sqrt(np.finfo(float).eps)
    identity = np.eye(len(start))
    metric = identity
    count = 0
    x = start
    loss = objective(x)
    gradient = jacobian(x)
    for _ in range(99):
        direction = -(metric @ gradient)
        slope = float(gradient @ direction)
        alpha = 1.0
        next_x = x
        next_loss = loss
        if slope < 0:
            while True:
                proposal = x + alpha * direction
                if np.array_equal(proposal + 10, x + 10):
                    break
                value = objective(proposal)
                if np.isfinite(value) and value <= loss + 1e-4 * alpha * slope:
                    next_x, next_loss = proposal, value
                    break
                alpha *= 0.2
        if abs(next_loss - loss) <= relative_tolerance * (
            abs(loss) + relative_tolerance
        ):
            x, loss = next_x, next_loss
            if count == 0:
                return x
            metric, count = identity, 0
            continue
        step = alpha * direction
        next_gradient = jacobian(next_x)
        change = next_gradient - gradient
        curvature = float(step @ change)
        count += 1
        if curvature <= 0 or count > 2 * len(start):
            metric, count = identity, 0
        else:
            projected = metric @ change
            multiplier = 1 + float(change @ projected) / curvature
            metric = (
                metric
                + (
                    multiplier * np.outer(step, step)
                    - np.outer(projected, step)
                    - np.outer(step, projected)
                )
                / curvature
            )
        x, loss, gradient = next_x, next_loss, next_gradient
    return x


def _ks_pvalue(observed, simulations, tol):
    """Return original strict exceedance/early-stop p, count and R index."""
    previous, exceedances = 2.0, 0
    for index, value in enumerate(simulations):
        exceedances += int(value > observed)
        probability = exceedances / (index + 1)
        if abs(probability - previous) < tol and 0 < probability < 1:
            return probability, index + 1, index
        previous = probability
    # The reference C counter equals n on ordinary loop exhaustion.
    return probability, index + 1, index + 1


def truncated_ks_test(
    x,
    *,
    mean,
    sd,
    threshold=-np.inf,
    uniforms=None,
    sim=100,
    tol=1e-4,
    seed=123,
    refit=True,
    alternative="two.sided",
    estimator: Callable | None = None,
    random_stream=None,
):
    """Left-truncated normal KS with the original MC protocol.

    ``uniforms`` is a (simulation, observation) plan shared with R tests.
    ``refit=False`` corresponds to a fixed-parameter R ``estfun``. Default
    refitting follows the truncated likelihood; a caller-supplied estimator
    can encode a separately validated fit contract. Failures yield no p.
    The reported completed count is one-based; the original C sim.no index
    is retained separately, including its early-stop off-by-one behavior.
    """
    values, removed = _finite_vector(x)
    result = DistributionTestResult(
        n_observed=len(values),
        n_removed=removed,
        seed=int(seed),
        resampling_source=(
            "shared_uniforms" if uniforms is not None else "generated"
        ),
        details={
            "reference": "truncgof::ks.test",
            "p_formula": "mean(simulated_statistic > observed)",
            "refit": bool(refit),
            "mean": float(mean),
            "sd": float(sd),
            "threshold": (float(threshold) if np.isfinite(threshold) else None),
            "alternative": alternative,
            "optimizer": (
                "SciPy BFGS with truncated likelihood"
                if estimator is None
                else getattr(
                    estimator,
                    "__name__",
                    type(estimator).__name__,
                )
            ),
        },
    )
    if len(values) < 2 or np.ptp(values) == 0:
        result.status = "insufficient_evidence"
        result.reason = "Too few finite values or constant input."
        return result
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("tol must be finite and nonnegative.")
    result.statistic = truncated_ks_statistic(
        values,
        mean=mean,
        sd=sd,
        threshold=threshold,
        alternative=alternative,
    )
    if uniforms is None:
        if not isinstance(sim, (int, np.integer)) or sim < 1:
            raise ValueError("sim must be a positive integer.")
        if random_stream is None:
            uniforms = np.random.default_rng(seed).random((sim, len(values)))
        else:
            uniforms = random_stream.random((sim, len(values)))
            result.resampling_source = "R_compatible_stream"
    uniforms = np.asarray(uniforms, dtype=float)
    if (
        uniforms.ndim != 2
        or uniforms.shape[1] != len(values)
        or uniforms.shape[0] < 1
        or not np.isfinite(uniforms).all()
        or (uniforms <= 0).any()
        or (uniforms >= 1).any()
    ):
        raise ValueError("Uniform plan must have shape (sim, n) inside (0,1).")
    result.requested_replicates = len(uniforms)
    cdf_h = ndtr((threshold - mean) / sd)
    draws = mean + sd * ndtri(uniforms * (1 - cdf_h) + cdf_h)
    if not np.isfinite(draws).all():
        result.status, result.reason = "failed", "Nonfinite simulated sample."
        return result
    statistics = []
    previous, exceedances = 2.0, 0
    for index, draw in enumerate(draws):
        try:
            parameters = (mean, sd)
            if refit:
                parameters = (
                    estimator(draw, parameters, threshold)
                    if estimator is not None
                    else _fit_truncated_normal(draw, parameters, threshold)
                )
            statistic = truncated_ks_statistic(
                draw,
                mean=parameters[0],
                sd=parameters[1],
                threshold=threshold,
                alternative=alternative,
            )
        except Exception as exc:
            result.status = "failed"
            result.reason = f"Simulation {index}: {type(exc).__name__}: {exc}"
            result.completed_replicates = len(statistics)
            result.details["failed_simulation"] = index
            return result
        statistics.append(statistic)
        exceedances += int(statistic > result.statistic)
        probability = exceedances / (index + 1)
        if abs(probability - previous) < tol and 0 < probability < 1:
            break
        previous = probability
    p_value, count, r_index = _ks_pvalue(result.statistic, statistics, tol)
    result.p_value, result.completed_replicates = float(p_value), count
    result.details["r_sim_no"] = r_index
    result.details["early_stopped"] = count < len(uniforms)
    return result
