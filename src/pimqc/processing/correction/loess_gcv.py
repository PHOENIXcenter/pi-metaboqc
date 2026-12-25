"""Ordinary QC-RLSC: direct local-polynomial fits and trace-based GCV.

The statistical contract follows qcrlscR::qc.rlsc /
stats::loess(surface="direct"):
Gaussian fits, floor(n * span) neighbours, tricube weights, equilibrated local
polynomials and an SVD pseudoinverse.  This is deliberately NumPy/SciPy code;
robust residual reweighting belongs to the separate MetaNorm implementation.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

GCV_SPAN_RANGE = (0.05, 0.95)
GCV_TOLERANCE = np.finfo(float).eps ** 0.25


def loess_smoother(x, targets, span=0.75, degree=2):
    """Return linear smoother rows, including diagonal rows for trace(S)."""
    x = np.asarray(x, dtype=float).reshape(-1)
    targets = np.asarray(targets, dtype=float).reshape(-1)
    if degree not in (1, 2) or not 0 < span <= 1:
        raise ValueError("LOESS requires degree 1/2 and 0 < span <= 1.")
    if len(x) < 4 or not np.isfinite(x).all():
        raise ValueError("LOESS requires at least four finite training QCs.")
    neighbours = min(len(x), int(np.floor(len(x) * span + 1e-12)))
    if neighbours < degree + 1:
        raise ValueError("LOESS span gives too few neighbours for its degree.")
    smoother = np.zeros((len(targets), len(x)), dtype=float)
    for row, target in enumerate(targets):
        if not np.isfinite(target):
            smoother[row] = np.nan
            continue
        distance = np.abs(x - target)
        selected = np.argsort(distance, kind="stable")[:neighbours]
        radius = distance[selected[-1]]
        if radius <= 0:
            raise ValueError("LOESS neighbourhood has zero radius.")
        weights = np.sqrt(
            np.maximum(0.0, 1.0 - (distance[selected] / radius) ** 3) ** 3
        )
        design = np.vander(x[selected] - target, degree + 1, increasing=True)
        weighted = design * weights[:, None]
        scale = np.linalg.norm(weighted, axis=0)
        scale[scale == 0] = 1.0
        inverse = np.linalg.pinv(
            weighted / scale, rcond=100 * np.finfo(float).eps
        )
        smoother[row, selected] = inverse[0] / scale[0] * weights
    return smoother


def loess_gcv(x, y, span, degree=2):
    """Return qcrlscR's exact GCV convention, fit and effective degrees of
    freedom.
    """
    y = np.asarray(y, dtype=float)
    smoother = loess_smoother(x, x, span=span, degree=degree)
    fitted = smoother @ y
    trace = float(np.trace(smoother))
    denominator = len(y) - trace
    rss = float(np.sum((y - fitted) ** 2))
    score = (
        len(y) * (rss / (len(y) - 1)) / denominator**2
        if denominator > np.sqrt(np.finfo(float).eps)
        else np.inf
    )
    return score, fitted, trace


def select_loess_span(
    x, y, *, degree=2, span_range=GCV_SPAN_RANGE, tolerance=GCV_TOLERANCE
):
    """Continuously minimize GCV on the same range as qcrlscR."""
    lo, hi = map(float, span_range)
    if not 0 < lo < hi <= 1 or tolerance <= 0:
        raise ValueError("Invalid LOESS span range or optimizer tolerance.")

    def objective(span):
        try:
            score = loess_gcv(x, y, span, degree)[0]
            return score if np.isfinite(score) else 1e100
        except (ValueError, np.linalg.LinAlgError):
            return 1e100

    result = minimize_scalar(
        objective,
        bounds=(lo, hi),
        method="bounded",
        options={"xatol": tolerance},
    )
    if not result.success or result.fun >= 1e100 or not np.isfinite(result.fun):
        raise ValueError("No estimable LOESS span with finite GCV.")
    return float(result.x), float(result.fun)


def fit_loess_gcv_batch(
    data,
    qc_mask,
    injection_orders,
    *,
    degree=2,
    span=0.75,
    span_selection="gcv",
    span_range=GCV_SPAN_RANGE,
    tolerance=GCV_TOLERANCE,
    min_training_qc=4,
):
    """Fit each feature on original finite training QCs; return baseline and
    trace.
    """
    data = np.asarray(data, dtype=float)
    qc = np.asarray(qc_mask, dtype=bool)
    order = np.asarray(injection_orders, dtype=float)
    if (
        data.ndim != 2
        or qc.shape != (data.shape[1],)
        or order.shape != qc.shape
    ):
        raise ValueError(
            "LOESS data, QC mask and injection order do not align."
        )
    if span_selection not in {"fixed", "gcv"}:
        raise ValueError("LOESS span_selection must be fixed or gcv.")
    output = np.full_like(data, np.nan)
    records = []
    for i, values in enumerate(data):
        training = qc & np.isfinite(values) & (values > 0) & np.isfinite(order)
        record = {
            "feature_position": i,
            "training_qc_count": int(training.sum()),
        }
        if (
            training.sum() < min_training_qc
            or np.unique(order[training]).size < min_training_qc
        ):
            records.append(record | {"status": "unsupported"})
            continue
        x, y = order[training], values[training]
        try:
            selected = float(span)
            if span_selection == "gcv":
                selected, _ = select_loess_span(
                    x,
                    y,
                    degree=degree,
                    span_range=span_range,
                    tolerance=tolerance,
                )
            score, _, trace = loess_gcv(x, y, selected, degree)
            output[i] = loess_smoother(x, order, selected, degree) @ y
            record.update(
                status="ok", span=selected, gcv=score, trace_hat=trace
            )
        except (ValueError, np.linalg.LinAlgError) as exc:
            record.update(status="fit_failed", error=str(exc))
        records.append(record)
    return output, {
        "implementation": "numpy_direct_loess",
        "span_selection": span_selection,
        "span_range": list(span_range),
        "degree": degree,
        "features": records,
    }
