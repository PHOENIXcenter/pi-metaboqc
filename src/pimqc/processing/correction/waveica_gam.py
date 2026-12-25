"""Gaussian GCV scores for WaveICA's injection-order component filter."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit

from .gam_python import _ThinPlateBasis, _model_matrix


class OrderGCV:
    """Share a thin-plate design across bands, fitting each source
    separately.
    """

    def __init__(self, order: np.ndarray) -> None:
        """Build the smoothing kernel from distinct finite injection orders."""
        x = np.asarray(order, dtype=float)
        if x.ndim != 1 or not np.isfinite(x).all() or np.unique(x).size < 10:
            raise ValueError(
                "WaveICA GAM requires at least ten distinct finite orders."
            )
        # Bound the kernel size on long runs. Fit all observations, even when
        # using a subset of order coordinates to construct the radial basis.
        knots = x
        if x.size > 2000:
            knots = np.sort(x)[np.linspace(0, x.size - 1, 2000, dtype=int)]
        design = _model_matrix(x, _ThinPlateBasis.create(knots, 10))
        # The intercept and linear trend have zero penalty. The remaining
        # columns already have unit penalty in _ThinPlateBasis coordinates.
        self.q = np.linalg.qr(design[:, :2], mode="reduced")[0]
        z = design[:, 2:]
        self.u, s, _ = np.linalg.svd(
            z - self.q @ (self.q.T @ z), full_matrices=False
        )
        if not np.all(s > 0):
            raise ValueError("WaveICA GAM has a rank-deficient order basis.")
        self.log_d = 2 * np.log(s)
        self.grid = np.linspace(
            self.log_d.min() - 20, self.log_d.max() + 20, 181
        )
        # 1 - shrinkage, evaluated directly for stability near saturation.
        self.remainder = expit(self.grid[:, None] - self.log_d)
        self.residual_df = x.size - design.shape[1] + self.remainder.sum(axis=1)

    def adjusted_r2(self, sources: np.ndarray) -> np.ndarray:
        """Minimize GCV per component and return adjusted R² using
        effective df.
        """
        y = np.asarray(sources, dtype=float)
        n = len(self.q)
        if y.ndim != 2 or y.shape[0] != n or not np.isfinite(y).all():
            raise ValueError(
                "Expected finite ICA sources aligned with injection orders."
            )
        centered = y - y.mean(axis=0)
        tss = np.sum(centered**2, axis=0)
        residual = centered - self.q @ (self.q.T @ centered)
        b = self.u.T @ residual
        unexplained = np.sum((residual - self.u @ b) ** 2, axis=0)
        # At n = k the design spans the response space exactly.
        if n == self.u.shape[1] + 2:
            unexplained.fill(0.0)
        energy = b**2
        rss = unexplained + self.remainder**2 @ energy
        curves = rss / self.residual_df[:, None] ** 2
        scores = np.zeros(y.shape[1])
        for j in np.flatnonzero((np.ptp(y, axis=0) > 0) & (tss > 0)):
            curve = curves[:, j]
            # GCV can have multiple minima. Refine each bracket, including
            # the two boundary fits among the candidates for the minimum.
            minima = (
                np.flatnonzero(
                    (curve[1:-1] < curve[:-2]) & (curve[1:-1] <= curve[2:])
                )
                + 1
            )

            def loss(log_lambda, index=j):
                rem = expit(log_lambda - self.log_d)
                df = n - 2 - len(rem) + rem.sum()
                return (unexplained[index] + rem**2 @ energy[:, index]) / df**2

            best = self.grid[np.argmin(curve)]
            for i in minima:
                fit = minimize_scalar(
                    loss,
                    bounds=(self.grid[i - 1], self.grid[i + 1]),
                    method="bounded",
                )
                if fit.success and fit.fun < loss(best):
                    best = fit.x
            rem = expit(best - self.log_d)
            df = n - 2 - len(rem) + rem.sum()
            sse = unexplained[j] + rem**2 @ energy[:, j]
            scores[j] = 1.0 - (sse / tss[j]) * (n - 1) / df
        return scores
