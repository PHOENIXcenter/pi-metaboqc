"""Check the original TIGERr adapter's held-out fitting boundary."""

import numpy as np
import pandas as pd

from pimqc.processing.correction.tiger import TIGERCorrector
from pimqc.processing.correction.tiger_python import (
    _select_predictors,
    _target_mean,
)
from pimqc.processing.r_backend import run_r_function
from .helpers import require_r_package


def test_python_tiger_selection_and_targets_match_original():
    """Compare Python predictors and target means with TIGERr on the same
    data.
    """
    require_r_package("TIGERr")
    rng = np.random.default_rng(71)
    values = rng.lognormal(size=(9, 26))
    values[0, 2] = np.nan
    values[2, 7] = 100
    frame = pd.DataFrame(values)
    qc = np.arange(26) < 14
    reference, _ = run_r_function(
        frame,
        method="TIGER preparation reference",
        package="TIGERr",
        function="TIGERr::select_variable",
        code=r"""function(mat, p) {
            x <- as.data.frame(t(mat))
            names(x) <- paste0("f", seq_len(ncol(x)))
            q <- as.logical(p$qc)
            selected <- TIGERr::select_variable(
                train_num=x[q,,drop=FALSE], test_num=x[!q,,drop=FALSE],
                selectVar_corMethod="pearson",
                    selectVar_corUse="pairwise.complete.obs",
                selectVar_minNum=5L, selectVar_maxNum=10L,
                selectVar_batchWise=FALSE)$wholeDataset
            target <- TIGERr::compute_targetVal(
                QC_num=x[q,,drop=FALSE], sampleType=rep("QC", sum(q)),
                targetVal_method="mean", targetVal_batchWise=FALSE,
                targetVal_removeOutlier=TRUE)$wholeDataset
            out <- matrix(0, nrow(mat), ncol(mat))
            out[,1] <- as.numeric(target[1,])
            for (j in seq_along(selected)) {
                ids <- match(selected[[j]], names(x))
                out[j, seq_along(ids)+1L] <- ids
            }
            out
        }""",
        parameters={"qc": qc.tolist()},
        seed=123,
        allow_missing=True,
        defer_output_domain=True,
    )
    np.testing.assert_allclose(
        [_target_mean(row[qc]) for row in values],
        reference.iloc[:, 0],
        rtol=1e-12,
    )
    selected = _select_predictors(values, qc, ~qc)
    for index, predictors in enumerate(selected):
        encoded = reference.iloc[index, 1:].to_numpy(dtype=int)
        np.testing.assert_array_equal(predictors + 1, encoded[encoded > 0])


def test_tiger_heldout_values_do_not_change_training_or_other_predictions():
    """Keep held-out QC out of target estimation and predictor selection."""
    require_r_package("TIGERr")
    rng = np.random.default_rng(123)
    frame = pd.DataFrame(np.exp(rng.normal(size=(8, 28))))
    types = np.array(["QC"] * 18 + ["Sample"] * 10)
    held = np.zeros(28, dtype=bool)
    held[[2, 7, 13]] = True
    training = (types == "QC") & ~held
    batch = np.repeat("A", 28)
    order = np.arange(28, dtype=float)
    engine = TIGERCorrector(random_state=123, n_jobs=1)
    first = engine._fit_predict(
        frame,
        batch,
        training,
        order,
        types,
        None,
        heldout_mask=held,
    )["TIGER corrected"][0]
    assert engine.provenance["diagnostics"]["training_qc_count"] == 15
    assert engine.provenance["diagnostics"]["biological_selection_count"] == 10
    changed = frame.copy()
    changed.iloc[:, held] *= rng.uniform(10, 100, size=(8, 3))
    second = engine._fit_predict(
        changed,
        batch,
        training,
        order,
        types,
        None,
        heldout_mask=held,
    )["TIGER corrected"][0]
    np.testing.assert_array_equal(first.iloc[:, ~held], second.iloc[:, ~held])
