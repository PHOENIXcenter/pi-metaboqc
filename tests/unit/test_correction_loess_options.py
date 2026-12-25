"""Check optional QC-RLSC polynomial and span-selection settings."""

import numpy as np
import pandas as pd

from pimqc.constants import DEFAULT_RANDOM_SEED
from pimqc.processing.correction import (
    RegressionCorrector,
    _numba_loess_robust,
    _select_loess_span_oof,
)


def test_quadratic_numba_loess_recovers_a_quadratic_signal() -> None:
    """Degree two should preserve an exactly quadratic local trend."""
    x = np.arange(1.0, 16.0)
    y = 12.0 + 1.5 * x + 0.25 * x * x

    predicted = _numba_loess_robust(x, y, x, 0.7, max_iter=0, degree=2)

    np.testing.assert_allclose(predicted, y, rtol=1e-10, atol=1e-10)


def test_default_numba_loess_is_explicit_degree_one() -> None:
    """The new degree option must preserve the existing default path."""
    x = np.arange(1.0, 16.0)
    y = 20.0 + 4.0 * x + 8.0 * np.sin(x / 3.0)
    default = _numba_loess_robust(x, y, x, 0.5, max_iter=3)
    explicit = _numba_loess_robust(x, y, x, 0.5, max_iter=3, degree=1)

    np.testing.assert_allclose(default, explicit, rtol=0.0, atol=0.0)


def test_span_selection_uses_continuous_gcv_and_requires_four_qcs() -> None:
    """Legacy grid/seed arguments no longer alter trace-based GCV selection."""
    x = np.arange(1.0, 10.0)
    y = 10.0 + x + 0.1 * x * x
    grid = (0.3, 0.5, 0.7)

    selected = _select_loess_span_oof(
        x,
        y,
        grid,
        max_iter=0,
        degree=2,
        cv_folds=3,
        fallback_span=0.5,
        min_qc=7,
        random_state=DEFAULT_RANDOM_SEED,
    )
    fallback = _select_loess_span_oof(
        x[:3],
        y[:3],
        grid,
        max_iter=0,
        degree=2,
        cv_folds=3,
        fallback_span=0.5,
        min_qc=7,
        random_state=DEFAULT_RANDOM_SEED,
    )

    assert 0.05 <= selected <= 0.95
    assert fallback == 0.5


def test_nonrobust_qc_rlsc_retains_legacy_degree_and_span_options() -> None:
    """Keep the preexisting ordinary QC-RLSC prediction/OOF contract."""
    orders = np.arange(1.0, 19.0)
    qc_mask = np.zeros(len(orders), dtype=bool)
    qc_mask[::2] = True
    baseline = 100.0 + 2.0 * orders + 0.15 * orders * orders
    data = pd.DataFrame(
        [baseline, 1.5 * baseline + 5.0],
        index=["feature_1", "feature_2"],
    )
    common_params = {
        "loess_degree": 2,
        "rlsc_span_selection": "gcv",
        "rlsc_span_grid": [0.3, 0.5, 0.7],
        "rlsc_min_qc": 7,
        "cv_folds": 3,
    }

    for robust in (False,):
        stages = RegressionCorrector(
            "QC-RLSC", robust=robust, **common_params
        ).fit_transform(
            intensity_df=data,
            batch_array=np.repeat("batch_1", len(orders)),
            qc_mask=qc_mask,
            order_array=orders,
            fold_ids=np.where(qc_mask, np.arange(len(orders)) % 3, -1),
        )
        full, oof = stages["Intra-batch corrected"]
        assert full.shape == data.shape == oof.shape
        assert np.isfinite(full.to_numpy(dtype=float)).all()
        assert np.isfinite(oof.to_numpy(dtype=float)).all()
