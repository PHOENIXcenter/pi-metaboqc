"""Signal-correction algorithms and orchestration exports.

The package exposes correction engines required by the public pipeline and by
method-level tests, while low-level QC-RLSC helpers remain available for
reference validation and specialized analysis workflows.
"""

from .algorithms import _numba_loess_robust, _select_loess_span_oof
from .analysis import SignalCorrector, compare_cubic_spline_full
from .cubic_spline import CubicSplineCorrector
from .metanorm import MetanormRLOESSCorrector
from .metanorm_gam import MetanormGAMCorrector
from .notame_spline import NotameSplineCorrector
from .qcrsc import QCRSCCorrector
from .regression import RegressionCorrector
from .rloess import NativeMetaNormRLOESSCorrector
from .ruv import RUVCorrector, QCRUVCorrector
from .ruv_original import OriginalRUVIIICorrector
from .ruv_r import RUVIIIRCorrector
from .serrf import SERRFCorrector
from .serrf_r import SERRFRCorrector, prepare_serrf_source
from .waveica import WaveICA2Corrector
from .waveica_r import WaveICARCorrector

__all__ = [
    "SignalCorrector",
    "compare_cubic_spline_full",
    "MetanormRLOESSCorrector",
    "MetanormGAMCorrector",
    "CubicSplineCorrector",
    "NotameSplineCorrector",
    "QCRSCCorrector",
    "RegressionCorrector",
    "NativeMetaNormRLOESSCorrector",
    "RUVCorrector",
    "QCRUVCorrector",
    "OriginalRUVIIICorrector",
    "RUVIIIRCorrector",
    "SERRFCorrector",
    "SERRFRCorrector",
    "prepare_serrf_source",
    "WaveICA2Corrector",
    "WaveICARCorrector",
    "_numba_loess_robust",
    "_select_loess_span_oof",
]
