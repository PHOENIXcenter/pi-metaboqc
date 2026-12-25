"""Cover complete-reference and low-reference LLS on known input."""

import numpy as np
import pandas as pd
import pytest

from pimqc.processing.imputation import lls
from pimqc.processing.imputation.lls import impute_lls
from tests.datasets import lls_matrix as _matrix


@pytest.mark.parametrize("complete", [0, 1])
def test_iterative_lls_is_invariant_to_feature_order(complete):
    """Reorder features and compare iterative predictions by feature
    identity.
    """
    frame = _matrix()
    frame.loc["f2", 5] = np.nan
    if not complete:
        frame.loc["f1", 0] = np.nan
    result = impute_lls(frame, n_neighbors=2)
    reordered = impute_lls(frame.loc[["f3", "f1", "f4", "f2"]], n_neighbors=2)
    np.testing.assert_array_equal(result, reordered.reindex(frame.index))
    np.testing.assert_array_equal(
        result.to_numpy()[frame.notna()], frame.to_numpy()[frame.notna()]
    )
    assert result.attrs["lls"]["mode"] == "all_features_iterative"
    assert result.attrs["lls"]["converged"]
    assert result.attrs["lls"]["complete_references"] == complete
    assert result.attrs["lls"]["iteration_steps"] > 1
    assert np.isfinite(result).to_numpy().all()


def test_structurally_unsupported_lls_leaves_cells_for_pipeline_fallback():
    """Leave unsupported axes unresolved for the pipeline delivery policy."""
    frame = _matrix()
    frame["empty-sample"] = np.nan
    frame.loc["sparse"] = [np.nan, np.nan, 1, np.nan, 2, np.nan, np.nan]
    frame.loc["empty-feature"] = np.nan
    result = impute_lls(frame, n_neighbors=2)
    pd.testing.assert_series_equal(
        result["empty-sample"], frame["empty-sample"]
    )
    pd.testing.assert_series_equal(result.loc["sparse"], frame.loc["sparse"])
    pd.testing.assert_series_equal(
        result.loc["empty-feature"], frame.loc["empty-feature"]
    )
    assert (
        result.attrs["lls"]["unresolved_cells"]
        == int(frame.isna().sum().sum()) - 2
    )


def test_constant_target_has_no_correlation_based_neighbourhood():
    """Exclude a constant response without changing other estimates."""
    frame = _matrix()
    frame.loc["f3"] = [4, 4, 4, np.nan, 4, 4]
    result = impute_lls(frame, n_neighbors=2)
    assert np.isnan(result.loc["f3", 3])
    expected = impute_lls(frame.drop(index="f3"), n_neighbors=2)
    assert result.loc["f4", 1] == pytest.approx(expected.loc["f4", 1])


def test_near_collinear_complete_references_use_pseudoinverse_cutoff():
    """Check the singular value threshold against a NumPy pseudoinverse."""
    frame = pd.DataFrame(
        [
            [1.0, 2.0, 3.0, 4.0, 5.0],
            [1.0 + 1e-10, 2.0 - 1e-10, 3.0 + 1e-10, 4.0 - 1e-10, 6.0],
            [1.0, 3.0, 2.0, 5.0, np.nan],
        ],
    )
    reference = frame.iloc[:2].to_numpy()
    design = reference[:, :-1].T
    observed = frame.iloc[-1, :-1]
    inverse = np.linalg.pinv(design, rcond=np.sqrt(np.finfo(float).eps))
    expected = reference[:, -1] @ inverse @ observed
    result = impute_lls(frame, n_neighbors=2)
    assert result.iat[-1, -1] == pytest.approx(expected)


def test_nonconverged_iteration_preserves_observed_and_leaves_missing(
    monkeypatch,
):
    """Keep the input unchanged when the iteration limit prevents
    convergence.
    """
    frame = _matrix()
    frame.loc["f2", 5] = np.nan
    monkeypatch.setattr(lls, "_MAX_STEPS", 1)
    result = impute_lls(frame, n_neighbors=2)
    np.testing.assert_array_equal(result, frame)
    assert result.attrs["lls"]["iteration_steps"] == 1
    assert not result.attrs["lls"]["converged"]
