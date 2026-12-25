"""Sample-wise QRILC fitting and sampling on the caller's analysis scale.

The one-dimensional Gibbs branch used by imputeLCMD/tmvtnorm treats its
``sigma`` argument as a standard deviation, despite the multivariate API's
covariance terminology. This module follows that actual sampling distribution;
it does not attempt to reproduce R's random-number stream.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from loguru import logger
from scipy import stats

from ..numeric_domain import ImputationFitError


@dataclass(frozen=True)
class QRILCTail:
    """Parameters of the fitted, upper-truncated univariate normal."""

    location: float
    fitted_scale: float
    sampling_sd: float
    upper: float


def fit_qrilc_tail(
    observed: np.ndarray,
    missing_fraction: float,
    tune_sigma: float = 1.0,
) -> QRILCTail:
    """Fit imputeLCMD's normal-score regression without drawing values."""
    if not np.isfinite(tune_sigma) or tune_sigma <= 0:
        raise ValueError("QRILC tune_sigma must be finite and positive.")
    if not 0 < missing_fraction < 0.99:
        raise ValueError("QRILC missing fraction must be between 0 and 0.99.")
    observed = np.asarray(observed, dtype=float)
    if observed.ndim != 1 or len(observed) < 2:
        raise ImputationFitError(
            "QRILC fitting requires at least two observations."
        )
    if not np.isfinite(observed).all():
        raise ValueError("QRILC observations must be finite.")
    probs = np.arange(100, dtype=float) * 0.01 + 0.001
    theoretical = stats.norm.ppf(
        np.linspace(missing_fraction + 0.001, 0.991, len(probs))
    )
    empirical = np.quantile(observed, probs, method="linear")
    slope, intercept = np.polyfit(theoretical, empirical, deg=1)
    if not np.isfinite([slope, intercept]).all() or slope <= 0:
        raise ImputationFitError(
            "QRILC fitted scale must be finite and positive."
        )
    # tmvtnorm's univariate rtnorm.gibbs uses sigma as SD, not variance.
    sampling_sd = float(slope * tune_sigma)
    if not np.isfinite(sampling_sd) or sampling_sd <= 0:
        raise ImputationFitError(
            "QRILC sampling SD must be finite and positive."
        )
    return QRILCTail(
        location=float(intercept),
        fitted_scale=float(slope),
        sampling_sd=sampling_sd,
        upper=float(
            stats.norm.ppf(missing_fraction + 0.001, loc=intercept, scale=slope)
        ),
    )


def prepare_qrilc_columns(frame: pd.DataFrame, *, constant_extension: bool):
    """Select sample columns with an estimable tail for either provider."""
    values = frame.to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError("QRILC observations must be finite or missing.")
    observed = frame.count()
    excessive = (observed >= 3) & (frame.isna().mean() >= 0.99)
    if constant_extension and excessive.any():
        raise ImputationFitError("QRILC missing fraction is at least 0.99.")
    sparse = (observed < 3) | (frame.max() == frame.min())
    supported = ~(sparse | excessive)
    output = frame.astype(float).copy()
    fallback_columns = frame.columns[
        sparse & (observed < len(frame)) & ~excessive
    ]
    if constant_extension and len(fallback_columns):
        fallback = frame.loc[:, fallback_columns]
        output.loc[:, fallback_columns] = fallback.fillna(
            fallback.min().fillna(0.0)
        )
        logger.warning(
            "QRILC {} columns have insufficient variation/observations; "
            "using native constant-fill extension, not an original-R "
            "distribution fit. Column IDs: {}",
            len(fallback_columns),
            list(fallback_columns),
        )
    return output, supported


def impute_qrilc(
    frame: pd.DataFrame,
    *,
    tune_sigma: float,
    seed: int,
    constant_extension: bool = True,
) -> pd.DataFrame:
    """Draw left-tail values on the caller's scale and preserve observations."""
    if not np.isfinite(tune_sigma) or tune_sigma <= 0:
        raise ValueError("QRILC tune_sigma must be finite and positive.")
    output, supported = prepare_qrilc_columns(
        frame, constant_extension=constant_extension
    )
    values = output.to_numpy(copy=True)
    rng = np.random.default_rng(seed)
    for column in np.flatnonzero(supported):
        missing = np.isnan(values[:, column])
        count = int(missing.sum())
        if not count:
            continue
        tail = fit_qrilc_tail(
            values[~missing, column], count / len(values), tune_sigma
        )
        values[missing, column] = stats.truncnorm.rvs(
            a=-np.inf,
            b=(tail.upper - tail.location) / tail.sampling_sd,
            loc=tail.location,
            scale=tail.sampling_sd,
            size=count,
            random_state=rng,
        )
    return pd.DataFrame(values, index=frame.index, columns=frame.columns)
