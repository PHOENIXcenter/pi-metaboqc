"""QC-RUV and the compatibility alias for the original RUV stage.

QC-RUV is the optimized Python control-residual SVD estimator. It shares the
validated fold, Blank, missing-input, and frozen-prediction contract with the
original RUV-III adapter while retaining a separate method identity for
comparison and future publication. The alias below preserves old serialized
stage keys without changing the candidate registry.
"""

from .ruv_original import OriginalRUVIIICorrector


class QCRUVCorrector(OriginalRUVIIICorrector):
    """Python-only QC/control-residual variant, distinct from original
    RUVIII.
    """

    method_name = "QC-RUV"
    qc_variant = True


class RUVCorrector(QCRUVCorrector):
    """Historical Python alias retaining the old ``RUV-III`` stage key.

    New code must use :class:`QCRUVCorrector` so the optimized estimator is not
    confused with the original R implementation.
    """

    method_name = "RUV-III"
