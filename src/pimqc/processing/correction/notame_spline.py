"""Historical imports for the cubic spline correction method."""

from .cubic_spline import (
    DEFAULT_SPAR_RANGE,
    NOTAME_COMMIT,
    CubicSplineCorrector,
)

NOTAME_SPLINE = "notame-spline"


class NotameSplineCorrector(CubicSplineCorrector):
    """Preserve the output key used by earlier direct estimator calls."""

    stage_name = "notame-spline corrected"


__all__ = [
    "NotameSplineCorrector",
    "NOTAME_SPLINE",
    "NOTAME_COMMIT",
    "DEFAULT_SPAR_RANGE",
]
