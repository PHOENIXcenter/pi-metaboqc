"""Scale-stable dispersion ratios for raw feature intensities.

Standard deviations are evaluated after a shared power-of-two rescaling, so
changing measurement units cannot overflow a variance or erase small values.
Missing observations are omitted; infinite observations invalidate a result.
"""

from __future__ import annotations

import numpy as np


def _last_axis(values, axis):
    array = np.asarray(values, dtype=float)
    if array.ndim == 0:
        array = array.reshape(1)
    return np.moveaxis(array, axis, -1)


def _validate_ddof(ddof):
    if (
        isinstance(ddof, (bool, np.bool_))
        or not isinstance(ddof, (int, np.integer))
        or ddof < 0
    ):
        raise ValueError("ddof must be a nonnegative integer.")


def _maximum_absolute(values):
    return np.max(
        np.where(np.isfinite(values), np.abs(values), 0.0),
        axis=-1,
        initial=0.0,
    )


def _scaled_moments(values, exponent, ddof):
    finite = np.isfinite(values)
    counts = finite.sum(axis=-1)
    invalid = np.isinf(values).any(axis=-1) | (counts <= ddof)
    if values.shape[-1] == 0:
        empty = np.zeros(values.shape[:-1], dtype=float)
        return empty, empty, invalid
    # Binary scaling preserves significands, including closely spaced large
    # intensities. Underflow only concerns ratios below float resolution.
    with np.errstate(under="ignore"):
        scaled = np.ldexp(np.where(finite, values, 0.0), -exponent[..., None])
    first = np.argmax(finite, axis=-1)[..., None]
    origin = np.take_along_axis(scaled, first, axis=-1)
    shifted = np.where(finite, scaled - origin, 0.0)
    displacement = shifted.sum(axis=-1) / np.maximum(counts, 1)
    mean = origin[..., 0] + displacement
    centered = np.where(finite, shifted - displacement[..., None], 0.0)
    magnitude = np.max(np.abs(centered), axis=-1, initial=0.0)
    normalized = np.zeros_like(centered)
    with np.errstate(under="ignore"):
        np.divide(
            centered,
            magnitude[..., None],
            out=normalized,
            where=magnitude[..., None] > 0,
        )
        # Normalize the centered values again before squaring. This also
        # protects groups whose dispersion is tiny relative to their mean.
        variance = np.square(normalized).sum(axis=-1) / np.maximum(
            counts - ddof,
            1,
        )
        std = magnitude * np.sqrt(variance)
    return mean, std, invalid


def _scalar_or_array(values):
    return float(values) if values.ndim == 0 else values


def _shifted_group(values):
    """Remove an origin before choosing a scale shared across both groups."""
    _, exponent = np.frexp(_maximum_absolute(values))
    if values.shape[-1] == 0:
        return values, exponent, np.full(exponent.shape, -4096, dtype=int)
    finite = np.isfinite(values)
    with np.errstate(under="ignore"):
        scaled = np.ldexp(np.where(finite, values, 0.0), -exponent[..., None])
    origin = np.take_along_axis(
        scaled,
        np.argmax(finite, axis=-1)[..., None],
        axis=-1,
    )
    shifted = np.where(finite, scaled - origin, values)
    magnitude = _maximum_absolute(shifted)
    _, spread_exponent = np.frexp(magnitude)
    # A constant group's intensity must not determine the common dispersion
    # scale: its mean could dwarf every varying observation in the other group.
    spread_exponent = np.where(magnitude > 0, exponent + spread_exponent, -4096)
    return shifted, exponent, spread_exponent


def stable_cv(values, *, axis=-1, ddof=1):
    """Return SD / positive mean without forming a raw-scale variance.

    Results are proportions, so multiply by 100 for RSD percentages. NaNs
    are ignored. Fewer than ``ddof + 1`` finite observations, any infinity,
    or a nonpositive mean yield NaN. A positive constant group yields zero.
    No absolute tolerance is used to exclude small measurement units.
    """
    _validate_ddof(ddof)
    array = _last_axis(values, axis)
    _, exponent = np.frexp(_maximum_absolute(array))
    mean, std, invalid = _scaled_moments(array, exponent, ddof)
    result = np.full(mean.shape, np.nan, dtype=float)
    with np.errstate(over="ignore", under="ignore"):
        np.divide(std, mean, out=result, where=~invalid & (mean > 0))
    result = np.where(np.isfinite(result), result, np.nan)
    return _scalar_or_array(result)


def stable_d_ratio(qc_values, subject_values, *, axis=-1, ddof=1):
    """Return 100 * SD(QC) / hypot(SD(QC), SD(Subject)) stably.

    QC and Subject arrays must have matching dimensions outside ``axis``.
    Each feature uses one common scale across both groups. NaNs are ignored;
    any infinity or too few observations in either group yields NaN. Two
    constant groups have undefined D, whereas one constant group gives the
    legitimate boundary value 0 or 100. The returned values are percentages.
    """
    _validate_ddof(ddof)
    qc = _last_axis(qc_values, axis)
    subject = _last_axis(subject_values, axis)
    if qc.shape[:-1] != subject.shape[:-1]:
        raise ValueError("QC and Subject feature dimensions must match.")
    qc_shifted, qc_exponent, qc_spread = _shifted_group(qc)
    subject_shifted, subject_exponent, subject_spread = _shifted_group(subject)
    common_exponent = np.maximum(qc_spread, subject_spread)
    common_exponent = np.where(common_exponent == -4096, 0, common_exponent)
    _, qc_std, qc_invalid = _scaled_moments(
        qc_shifted,
        common_exponent - qc_exponent,
        ddof,
    )
    _, subject_std, subject_invalid = _scaled_moments(
        subject_shifted,
        common_exponent - subject_exponent,
        ddof,
    )
    with np.errstate(under="ignore"):
        denominator = np.hypot(qc_std, subject_std)
        result = np.full(denominator.shape, np.nan, dtype=float)
        np.divide(
            qc_std,
            denominator,
            out=result,
            where=~(qc_invalid | subject_invalid) & (denominator > 0),
        )
    return _scalar_or_array(100.0 * result)
