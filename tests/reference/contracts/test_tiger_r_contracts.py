"""Check support masks passed to the original TIGERr adapter."""

import numpy as np
import pandas as pd

from pimqc.processing.correction.tiger import TIGERCorrector


def test_tiger_preserves_blanks_missing_cells_and_unsupported_blocks(
    monkeypatch,
):
    """Check which cells receive predictions from the simulated TIGERr
    worker.
    """
    frame = pd.DataFrame(
        [[0.0, 2.0, np.nan, 4.0, 5.0, 6.0], [0.0, 3.0, 4.0, 5.0, 6.0, 7.0]],
        index=["a", "b"],
    )
    batch = np.array(["A", "A", "A", "B", "B", "B"])
    types = np.array(["Blank", "QC", "Sample", "QC", "QC", "Sample"])
    held = np.array([False, False, False, False, True, False])
    training = (types == "QC") & ~held
    support = pd.DataFrame(
        {"A": [True, False], "B": [False, True]}, index=frame.index
    )

    def original_package(data, **kwargs):
        assert data.shape == (2, 5)
        assert kwargs["package"] == "TIGERr"
        assert sum(kwargs["parameters"]["qc"]) == 2
        assert sum(kwargs["parameters"]["biological"]) == 2
        return data * 2, {"implementation": "r"}

    monkeypatch.setattr(
        "pimqc.processing.correction.tiger.run_r_function", original_package
    )
    engine = TIGERCorrector(random_state=123, n_jobs=1)
    corrected = engine._fit_predict(
        frame,
        batch,
        training,
        np.arange(6),
        types,
        {"full_eligible": support},
        heldout_mask=held,
    )["TIGER corrected"][0]
    expected = frame.copy()
    expected.iloc[0, 1:3] *= 2
    expected.iloc[1, 3:] *= 2
    pd.testing.assert_frame_equal(corrected, expected)
