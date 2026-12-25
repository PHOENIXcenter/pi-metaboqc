"""Declare canonical signal-correction identifiers and aliases.

The registry resolves user-facing names for QC regression, SERRF, RUV-III,
WaveICA, and AUTO selection while retaining handler metadata for orchestration.
Algorithm parameters remain owned by the correction engines.
"""

from ..methods import MethodRegistry, MethodSpec

CORRECTION_METHODS = MethodRegistry(
    [
        MethodSpec("AUTO", "AUTO", aliases=("Auto",)),
        MethodSpec(
            "MetaNorm-rLOESS",
            "MetaNorm-rLOESS",
            handler_name="MetanormRLOESSCorrector",
        ),
        MethodSpec(
            "MetaNorm-rGAM",
            "MetaNorm-rGAM",
            handler_name="MetanormGAMCorrector",
        ),
        MethodSpec(
            "MetaNorm-tGAM",
            "MetaNorm-tGAM",
            handler_name="MetanormGAMCorrector",
        ),
        MethodSpec("TIGER", "TIGER", handler_name="TIGERCorrector"),
        MethodSpec(
            "Cubic spline correction",
            "Cubic spline correction",
            aliases=("notame-spline",),
            handler_name="CubicSplineCorrector",
        ),
        MethodSpec(
            "QC-RLSC",
            "QC-RLSC",
            aliases=("RLSC", "LOESS"),
            handler_name="RegressionCorrector",
        ),
        MethodSpec("QC-RSC", "QC-RSC", handler_name="QCRSCCorrector"),
        MethodSpec(
            "QC-RFSC",
            "QC-RFSC",
            aliases=("RFSC", "RF", "Random Forest"),
            handler_name="RegressionCorrector",
        ),
        MethodSpec(
            "QC-SVR",
            "QC-SVR",
            aliases=("QC-SVRC", "SVR"),
            handler_name="RegressionCorrector",
        ),
        MethodSpec("SERRF", "SERRF", handler_name="SERRFCorrector"),
        MethodSpec(
            "RUV-III",
            "RUV-III",
            aliases=("RUV", "RUV3"),
            handler_name="OriginalRUVIIICorrector",
        ),
        MethodSpec(
            "QC-RUV",
            "QC-RUV",
            aliases=("QCRUV", "RUV-III-Python", "legacy RUV-III"),
            handler_name="QCRUVCorrector",
        ),
        MethodSpec(
            "WaveICA 2.0",
            "WaveICA 2.0",
            aliases=("WaveICA2", "WaveICA20", "WaveICA-2.0"),
            handler_name="WaveICA2Corrector",
        ),
    ]
)
