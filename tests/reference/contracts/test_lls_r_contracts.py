"""Compare complete-reference LLS with previously computed R values."""

import numpy as np

from pimqc.processing.imputation.analysis import MissingValueImputer
from tests.datasets import lls_matrix


def test_complete_reference_lls_matches_pinned_r_reference():
    """Check the two R predictions and preserve every observed entry."""
    frame = lls_matrix()
    result = MissingValueImputer.impute_by_lls(frame, n_neighbors=2)
    np.testing.assert_allclose(result.to_numpy()[frame.isna()], [9, 4.92385057])
    np.testing.assert_array_equal(
        result.to_numpy()[frame.notna()], frame.to_numpy()[frame.notna()]
    )
    assert result.attrs["lls"]["mode"] == "complete_references"
