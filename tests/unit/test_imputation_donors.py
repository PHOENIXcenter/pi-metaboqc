"""Verify cross-batch analytical donors, pooled support and validation masks."""

import numpy as np
import pytest

from pimqc import MissingValueImputer
from tests.imputation_fixtures import donor_dataset as _data


def test_median_uses_cross_batch_donors_within_each_role_and_qc_pool():
    """Pool donors across batches while respecting role and QC material."""
    engine = MissingValueImputer(
        _data(),
        r_route_method="Median",
        completion_policy="retain",
        completion_qc_pool_column="Pool",
    )
    fit = engine.fit_full()
    frame = fit.frame.droplevel(
        [name for name in fit.frame.columns.names if name != "Sample Name"],
        axis=1,
    )
    assert frame.loc["target", "q2"] == pytest.approx(
        7
    )  # log-scale midpoint of 1 and 31
    assert frame.loc["target", "s4"] == pytest.approx(100)
    np.testing.assert_allclose(frame.loc["unsupported QC", ["q1", "q2"]], 8)
    assert frame.loc["target", "blank"] == 1e8
    replay = fit.audit["stage_audit"].metrics["selection"]["replay_config"]
    assert "imputation_fit_scope" not in replay
    assert "median_donor_scope" not in replay


def test_mask_preserves_analytical_coordinates_and_pooled_support():
    """Retain enough observed donors when forming the validation mask."""
    data = _data()
    engine = MissingValueImputer(
        data, r_route_method="Median", sim_mask_ratio=0.25, mask_seed=123
    )
    result = engine.transform_imputation()
    held = result.audit.mask_entries.query("status == 'held_out'")
    assert not held.empty
    for row in held.itertuples(index=False):
        assert np.isfinite(data.intensity.loc[row.feature, row.sample])
        assert row.batch == data.sample_metadata.at[row.sample, "Batch"]
        assert row.role in {"QC", "Subject"}
    assert "unsupported QC" in result.data.intensity.index


def test_fallback_counts_only_training_donors_in_the_same_role_and_pool(
    monkeypatch,
):
    """Count only unmasked donors from the matching role and QC pool."""
    engine = MissingValueImputer(
        _data(),
        r_route_method="LLS",
        completion_policy="complete",
        completion_qc_pool_column="Pool",
        completion_min_observed=2,
    )
    monkeypatch.setattr(
        engine, "_run_mar_method", lambda frame, method, seed: frame.copy()
    )
    fitted = engine.fit_full()
    entries = fitted.audit["stage_audit"].route_entries.set_index(
        ["feature", "sample"]
    )
    assert entries.at[("target", "q2"), "delivery_action"] == "fallback"
    assert entries.at[("target", "q2"), "fallback_donor_count"] == 2
    assert entries.at[("target", "s4"), "fallback_donor_count"] == 3
    frame = fitted.frame.droplevel(
        [name for name in fitted.frame.columns.names if name != "Sample Name"],
        axis=1,
    )
    assert frame.at["target", "q2"] == 16  # raw-intensity median of 1 and 31
    assert frame.at["target", "s4"] == 100
