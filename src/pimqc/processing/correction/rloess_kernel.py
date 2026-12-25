"""One-dimensional robust quadratic LOESS for the MetaNorm adapter.

The interpolation tree, local column scaling, singular-value threshold and
bisquare rule follow the one-dimensional case of R stats LOESS. NumPy solves
the small weighted systems directly by SVD. No R runtime or fitted spans are
used. The trace is that of the initial (non-robust) smoother.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


SVD_RCOND = 100 * np.finfo(float).eps


def window(n: int, span: float) -> tuple[int, int]:
    """Return the neighbourhood size and interpolation leaf capacity."""
    return min(n, int(n * span + 1e-5)), int(n * (span * 0.2))


def _vertices(x: np.ndarray, capacity: int) -> np.ndarray:
    """Split in breadth-first order, keeping equal coordinates together."""
    xs = np.sort(x)
    lo, hi = xs[0], xs[-1]
    pad = 0.005 * max(hi - lo, 1e-10 * max(abs(lo), abs(hi)) + 1e-30)
    nodes = [lo - pad, hi + pad]
    cells = [(0, len(xs) - 1, nodes[0], nodes[1])]
    for left, right, lower, upper in cells:
        if right - left + 1 <= capacity:
            continue
        if len(cells) + 2 > max(200, len(x)):
            break
        mid = (left + right) // 2
        # R tries the median, then right, left, two right, two left, ...
        offset = 0
        while left <= mid + offset < right:
            split = mid + offset
            if xs[split] != xs[split + 1]:
                mid = split
                break
            offset = 1 - offset if offset <= 0 else -offset
        node = xs[mid]
        if node == lower or node == upper:
            continue
        nodes.append(node)
        cells.extend(((left, mid, lower, node), (mid + 1, right, node, upper)))
    return np.sort(nodes)


def _basis(nodes: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, ...]:
    """Hermite basis for values and derivatives on the enclosing cell."""
    left = np.searchsorted(nodes, x, side="left") - 1
    width = nodes[left + 1] - nodes[left]
    h = (x - nodes[left]) / width
    return (
        left,
        (1 - h) ** 2 * (1 + 2 * h),
        h * h * (3 - 2 * h),
        h * (1 - h) ** 2 * width,
        h * h * (h - 1) * width,
    )


def _interpolate(coef: np.ndarray, basis: tuple[np.ndarray, ...]) -> np.ndarray:
    i, a, b, c, d = basis
    return (
        a * coef[i, 0]
        + b * coef[i + 1, 0]
        + c * coef[i, 1]
        + d * coef[i + 1, 1]
    )


@dataclass
class LocalFit:
    """An interpolated LOESS surface and training diagnostics."""

    nodes: np.ndarray
    coef: np.ndarray
    trace: float
    sse: float
    rank_deficient: bool
    has_support: bool

    def predict(self, targets: np.ndarray) -> np.ndarray:
        """Interpolate the fitted local regressions at the target orders."""
        return _interpolate(self.coef, _basis(self.nodes, targets))


def fit_local(
    x: np.ndarray,
    y: np.ndarray,
    neighbours: int,
    capacity: int,
    iterations: int,
) -> LocalFit:
    """Fit the specified window independently of any other trial or fold."""
    nodes = _vertices(x, capacity)
    basis = _basis(nodes, x)
    delta = x[None, :] - nodes[:, None]
    near = np.argsort(np.abs(delta), axis=1, kind="stable")[:, :neighbours]
    rows = np.arange(len(nodes))[:, None]
    delta = delta[rows, near]
    dist2 = delta**2
    radius2 = dist2[:, -1:]
    if np.any(radius2 <= 0):
        raise ValueError("LOESS neighbourhood has zero order range.")
    tricube = (1 - np.sqrt(dist2 / radius2) ** 3) ** 3
    design = np.stack((np.ones_like(delta), delta, dist2), axis=2)
    robust = np.ones_like(y)
    rank_deficient = False
    for step in range(iterations):
        weights = np.sqrt(robust[near] * tricube)
        weighted = weights[:, :, None] * design
        scale = np.linalg.norm(weighted, axis=1)
        scale[scale == 0] = 1
        # Use the scaled minimum-norm solution also at singular vertices.
        # The last neighbour of each window is at the tricube boundary.
        u, singular, vh = np.linalg.svd(
            weighted / scale[:, None, :], full_matrices=False
        )
        keep = singular > SVD_RCOND * singular[:, :1]
        rank_deficient |= not keep.all()
        inverse = np.divide(
            1.0, singular, out=np.zeros_like(singular), where=keep
        )
        local = vh.swapaxes(1, 2) @ (inverse[:, :, None] * u.swapaxes(1, 2))
        local = local / scale[:, :, None] * weights[:, None, :]
        # Map intercept and slope weights to the original observation order
        # for both the fit and the diagonal of the interpolation operator.
        influence = np.zeros((len(nodes), 2, len(x)))
        influence[rows, :, near] = local[:, :2, :].swapaxes(1, 2)
        coef = influence @ y
        fitted = _interpolate(coef, basis)
        if not np.isfinite(fitted).all():
            raise ValueError("LOESS produced nonfinite fitted values.")
        if step == 0:
            i, a, b, c, d = basis
            j = np.arange(len(x))
            diagonal = (
                a * influence[i, 0, j]
                + b * influence[i + 1, 0, j]
                + c * influence[i, 1, j]
                + d * influence[i + 1, 1, j]
            )
            trace = float(sum(diagonal[::-1]))
        residual = np.abs(y - fitted)
        if step + 1 < iterations:
            cmad = 6 * np.median(residual)
            robust.fill(1)
            if cmad >= np.finfo(float).tiny:
                outlier = residual > 0.999 * cmad
                robust[outlier] = 0
                inside = ~outlier & (residual > 0.001 * cmad)
                robust[inside] = (1 - (residual[inside] / cmad) ** 2) ** 2
    return LocalFit(
        nodes,
        coef,
        trace,
        float(np.sum(residual**2)),
        rank_deficient,
        bool(np.all(np.max(weights, axis=1) > 0)),
    )
