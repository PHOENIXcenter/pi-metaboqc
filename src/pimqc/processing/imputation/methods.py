"""Declare canonical missing-value imputation identifiers and aliases.

The registry provides consistent dispatch and display labels for R-route methods
without flattening their distinct parameters or benchmark behavior. S-route
continues to be controlled independently by the imputation processor.
"""

from numpy.linalg import LinAlgError

from ..methods import MethodRegistry, MethodSpec
from ..numeric_domain import ImputationFitError
from ..r_backend import RImputationFitError

RECOVERABLE_IMPUTATION_ERRORS = (
    ImputationFitError,
    RImputationFitError,
    LinAlgError,
    FloatingPointError,
)

IMPUTATION_METHODS = MethodRegistry(
    [
        MethodSpec("AUTO", "Auto", aliases=("Best",)),
        MethodSpec(
            "MINPROB",
            "MinProb",
            aliases=("Prob",),
            handler_name="impute_by_minprob",
        ),
        MethodSpec("KNN", "KNN", handler_name="impute_by_knn"),
        MethodSpec("PERSEUS", "Perseus", handler_name="impute_by_perseus"),
        MethodSpec("LLS", "LLS", handler_name="impute_by_lls"),
        MethodSpec("BPCA", "BPCA", handler_name="impute_by_bpca"),
        MethodSpec(
            "QRILC", "QRILC", aliases=("QRLIC",), handler_name="impute_by_qrilc"
        ),
        MethodSpec("MEDIAN", "Median", handler_name="impute_by_median"),
        MethodSpec(
            "RF",
            "RF",
            aliases=("missForest", "Random Forest"),
            handler_name="impute_by_rf",
        ),
    ]
)
