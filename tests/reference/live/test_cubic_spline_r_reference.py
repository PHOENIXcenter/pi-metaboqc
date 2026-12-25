"""Compare native Full and held-out fits to the pinned notame R worker."""

import numpy as np
import pandas as pd
import pytest
import rpy2.robjects as ro

from pimqc import compare_cubic_spline_full
from pimqc.dataset.builder import MetaboDatasetBuilder
from pimqc.processing.correction import CubicSplineCorrector, SignalCorrector
from tests.correction_fixtures import spline_input

from .helpers import require_r_package


@pytest.mark.parametrize("spar", [None, 0.8])
def test_cubic_spline_matches_notame_for_gapped_global_full_and_oof(spar):
    """Compare native Full and held-out predictions with the notame worker."""
    require_r_package("notame")
    if str(ro.r('as.character(packageVersion("notame"))')[0]) != "1.4.0":
        pytest.skip("The reference is pinned to notame 1.4.0.")
    frame, batch, qc, order, blank = spline_input()
    folds = np.where(qc, np.cumsum(qc) % 3, -1)
    full, oof = CubicSplineCorrector(spar=spar).fit_transform(
        frame,
        batch,
        qc,
        order,
        blank_mask=blank,
        fold_ids=folds,
    )["Cubic spline corrected"]

    run_worker = ro.r("""
        function(values, order, training, spar) {
            values[values <= 0] <- NA
            meta <- data.frame(Injection_order=order,
                QC=ifelse(training, "QC", "Sample"))
            fit <- getFromNamespace(".calc_cubic_spline", "notame")
            exp(fit(log(values), meta, TRUE, spar, .5, 1.5))
        }
    """)

    def expected(training, targets):
        return np.array(
            [
                np.asarray(
                    run_worker(
                        ro.FloatVector(row),
                        ro.FloatVector(order),
                        ro.BoolVector(training),
                        ro.NULL if spar is None else ro.FloatVector([spar]),
                    )
                )[targets]
                for row in frame.to_numpy()
            ]
        )

    tolerance = 2e-5 if spar is None else 1e-8
    np.testing.assert_allclose(
        full.loc[:, ~blank], expected(qc, ~blank), rtol=tolerance
    )
    for fold in np.unique(folds[qc]):
        held = folds == fold
        np.testing.assert_allclose(
            oof.loc[:, held], expected(qc & ~held, held), rtol=tolerance
        )


@pytest.mark.parametrize(("scope", "spar"), [("global", None), ("batch", 0.8)])
def test_explicit_r_notame_in_public_correction(scope, spar):
    """Check scope, smoothing options and provenance through the public R
    API.
    """
    require_r_package("notame")
    frame, batch, qc, order, blank = spline_input()
    frame.loc["all_missing"] = np.nan
    metadata = pd.DataFrame(
        {
            "Sample Name": frame.columns,
            "Batch": batch,
            "Sample Type": np.where(
                blank, "Blank", np.where(qc, "QC", "Sample")
            ),
            "Inject Order": order,
        }
    )
    data = MetaboDatasetBuilder(metadata, frame).run_build().data
    options = dict(
        spline_scope=scope,
        spline_spar=spar,
        spline_spar_range=[0.55, 1.45],
        cv_folds=3,
    )
    fits = compare_cubic_spline_full(data, **options)
    r_full, py_full = fits["r"], fits["python"]
    assert r_full.seconds > 0 and py_full.seconds > 0
    assert r_full.audit["timing_scope"] == py_full.audit["timing_scope"]
    assert r_full.audit["provenance"]["package"] == "notame"
    assert r_full.audit["provenance"]["implementation"] == "r"
    tolerance = 2e-5 if spar is None else 1e-8
    np.testing.assert_allclose(
        r_full.frame, py_full.frame, rtol=tolerance, equal_nan=True
    )
    r_engine = SignalCorrector(
        data, base_est="Cubic spline correction", implementation="r", **options
    )
    stage = r_engine.run_signal_correction()
    assert (
        stage.audit.metrics["selection"]["implementation_provenance"][0][
            "implementation"
        ]
        == "r"
    )
    np.testing.assert_allclose(
        stage.data["Cubic spline corrected"].intensity, py_full.frame, rtol=2e-5
    )
    folds = np.where(qc, np.cumsum(qc) % 3, -1)
    args = dict(scope=scope, spar=spar, spar_range=(0.55, 1.45))
    inputs = dict(blank_mask=blank, fold_ids=folds)
    stages = [
        CubicSplineCorrector(implementation=b, **args).fit_transform(
            frame, batch, qc, order, **inputs
        )["Cubic spline corrected"]
        for b in ("python", "r")
    ]
    np.testing.assert_allclose(
        stages[0][1], stages[1][1], rtol=2e-5, equal_nan=True
    )
    np.testing.assert_equal(
        stages[1][0].loc[:, blank].to_numpy(), frame.loc[:, blank].to_numpy()
    )
