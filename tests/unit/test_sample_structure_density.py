"""Inspect the study-sample evidence retained for all three dashboards."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import squareform

from pimqc.plotting.sample_structure import plot_sample_structure_change_map
from pimqc.statistics import sample_structure as structure


def test_pair_bins_and_neighbor_counts_preserve_observed_geometry():
    """Every unordered pair contributes once, and overlap is not
    trustworthiness.
    """
    rng = np.random.default_rng(585)
    before = pd.DataFrame(rng.lognormal(size=(42, 13)))
    after = pd.DataFrame(rng.lognormal(size=before.shape))
    geometry = structure.calc_sample_structure_arrays(before, after)["geometry"]
    diagnostic = structure.calc_sample_structure_diagnostics(before, after)
    density = diagnostic["pair_density"]
    assert density["counts"].sum() == 13 * 12 // 2
    assert density["n_neighbors"] == 5
    expected, _, _ = np.histogram2d(
        geometry["raw_dist"], geometry["norm_dist"], bins=[density["edges"]] * 2
    )
    np.testing.assert_array_equal(expected, density["counts"])
    original, processed = [
        squareform(geometry[key]) for key in ("raw_dist", "norm_dist")
    ]
    overlap = [
        len(set(a.argsort()[1:6]) & set(b.argsort()[1:6]))
        for a, b in zip(original, processed)
    ]
    np.testing.assert_array_equal(diagnostic["retained_neighbors"], overlap)
    assert density["neighbor_retention"] == pytest.approx(np.mean(overlap) / 5)
    assert diagnostic["metrics"] == pytest.approx(
        structure.calc_sample_structure_preservation(before, after)
    )


@pytest.mark.parametrize(
    "stage, baseline, processed",
    [
        ("correction", "before correction", "after correction"),
        ("imputation", "before masking", "after imputation"),
        ("normalization", r"with robust $\log_2$", "after normalization"),
    ],
)
def test_saved_density_uses_stage_axes_and_signed_correlation(
    stage, baseline, processed, monkeypatch
):
    """Draw observations on common limits, even for negative rank
    correlations.
    """
    diagnostics = {
        "pair_density": {
            "edges": np.array([0, 1, 2]),
            "counts": np.array([[0, 1], [2, 0]]),
            "n_neighbors": 1,
            "neighbor_retention": 1 / 3,
        },
        "metrics": {
            "robust_distance_rank_loss": 1.8,
            "robust_distance_relative_delta": 0.42,
            "sample_structure_rank_preservation": 0,
        },
    }
    monkeypatch.setattr(structure, "calc_sample_structure_arrays", None)
    fig, ax = plt.subplots()
    try:
        plot_sample_structure_change_map(ax, diagnostics, stage=stage)
        assert baseline in ax.get_xlabel()
        assert processed in ax.get_ylabel()
        assert ax.get_xlim() == ax.get_ylim() == (0, 2)
        np.testing.assert_array_equal(ax.collections[0].get_array(), [1, 2])
        labels = " ".join(text.get_text() for text in ax.texts)
        assert "Spearman ρ = -0.800" in labels
        assert "42.00%" in labels
        assert "33.3%" in labels
    finally:
        plt.close(fig)


def test_no_pairs_if_too_few_study_samples():
    """Retain an empty diagnostic when fewer than three samples are eligible."""
    small = pd.DataFrame([[1, 3], [2, 4]])
    diagnostic = structure.calc_sample_structure_diagnostics(small, small)
    assert diagnostic["pair_density"] == {}
    assert diagnostic["retained_neighbors"].empty
