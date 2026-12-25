"""Numerical equivalence of GAM adapters to unchanged installed workers."""

import numpy as np
import pandas as pd
import pytest

from pimqc.processing.correction.metanorm_gam import MetanormGAMCorrector
from pimqc.processing.r_backend import run_r_function
from .helpers import require_r_package


@pytest.mark.parametrize("model", ["tGAM", "rGAM"])
def test_original_multibatch_gam_worker_matches_adapter(model):
    """Compare corrected multibatch intensities with the original R GAM
    worker.
    """
    require_r_package("metanorm")
    order = np.tile(np.arange(1.0, 25.0), 2)
    batch = np.repeat(["A", "B"], 24)
    qc = (order % 2 == 1) | (order == 24)
    x = np.vstack(
        [
            np.exp2(0.03 * order + 0.03 * np.sin(order)),
            np.exp2(0.02 * order + 0.02 * np.cos(order)),
        ]
    )
    x[:, 24:] *= 1.2
    x[0, 3] = np.nan
    frame = pd.DataFrame(x, index=["A", "B"])
    adapter = MetanormGAMCorrector(model=model, random_state=123, n_jobs=2)
    full, _ = adapter.fit_transform(frame, batch, qc, order)[
        f"MetaNorm-{model} corrected"
    ]
    expected, _ = run_r_function(
        np.log2(frame),
        method=f"reference {model}",
        package="metanorm",
        function="metanorm::metanormWorker",
        code=r"""function(mat,p) {
            do.call(rbind,lapply(seq_len(nrow(mat)),function(i) {
              metanorm::metanormWorker(raw=unname(mat[i,]),order=p$order,
                keepScale=TRUE,QConly=TRUE,QCcheck=FALSE,QCcheckp=.1,
                changepoints=FALSE,type=p$type,batch=factor(p$batch),
                batchwise=TRUE,weights=rep(1,ncol(mat)),model=p$model,
                k=10,cv="GCV",plotdir=NULL,plottype="pdf",i=i)
            }))
        }""",
        parameters={
            "model": model,
            "order": order.tolist(),
            "type": np.where(qc, "QC", "Sample").tolist(),
            "batch": batch.tolist(),
        },
        seed=123,
        allow_missing=True,
        defer_output_domain=True,
    )
    np.testing.assert_allclose(
        full, np.exp2(expected), rtol=1e-12, equal_nan=True
    )
    assert adapter.diagnostics["native_worker"]["workers"] == 2
    if model == "rGAM":
        native = MetanormGAMCorrector(
            model=model, random_state=123, n_jobs=2, implementation="python"
        )
        native_full, _ = native.fit_transform(frame, batch, qc, order)[
            f"MetaNorm-{model} corrected"
        ]
        np.testing.assert_allclose(
            native_full, np.exp2(expected), rtol=1e-3, equal_nan=True
        )
    else:
        native = MetanormGAMCorrector(
            model=model, random_state=123, n_jobs=1, implementation="python"
        )
        native_full, _ = native.fit_transform(frame, batch, qc, order)[
            f"MetaNorm-{model} corrected"
        ]
        np.testing.assert_allclose(
            native_full, np.exp2(expected), rtol=0.1, equal_nan=True
        )
