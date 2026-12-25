"""Check native MetaNorm GAM support, holdout isolation and configuration."""

import numpy as np
import pandas as pd
import pytest

from pimqc.processing.correction import SignalCorrector
from pimqc.processing.correction.metanorm_gam import MetanormGAMCorrector
from tests.correction_fixtures import mixed_qc_dataset as _mixed_qc_dataset


def test_native_rgam_heldout_response_does_not_change_other_predictions():
    """Keep held-out QCs out of both fitting and the restoring mean."""
    rng = np.random.default_rng(5)
    order = np.tile(np.arange(1.0, 25.0), 2)
    batch = np.repeat(["A", "B"], 24)
    types = np.where(order % 2 == 1, "QC", "Sample")
    heldout = order == 9
    training = (types == "QC") & ~heldout
    frame = pd.DataFrame(
        np.exp2(8 + 0.02 * order + rng.normal(0, 0.05, (2, 48)))
    )
    engine = MetanormGAMCorrector(
        model="rGAM", random_state=123, n_jobs=1, implementation="python"
    )
    original = engine._fit_predict(
        frame, batch, training, order, types, None, heldout_mask=heldout
    )["MetaNorm-rGAM corrected"][0]
    changed = frame.copy()
    changed.iloc[:, heldout] *= 5
    revised = engine._fit_predict(
        changed, batch, training, order, types, None, heldout_mask=heldout
    )["MetaNorm-rGAM corrected"][0]
    np.testing.assert_allclose(
        original.iloc[:, ~heldout], revised.iloc[:, ~heldout]
    )


def test_native_rgam_public_full_uses_same_correction_as_stage():
    """The Full-only entry point and the scored stage use the same
    coordinates.
    """
    from tests.datasets import correction_dataset as _supported_dataset

    dataset = _supported_dataset(10)
    options = dict(base_est="MetaNorm-rGAM", implementation="python", n_jobs=1)
    full = SignalCorrector(dataset.copy(), **options).fit_full().frame
    result = SignalCorrector(dataset.copy(), **options).run_signal_correction()
    stage = result.audit.candidate_results["MetaNorm-rGAM"]["stage_dfs"]
    np.testing.assert_allclose(full, list(stage.values())[-1], equal_nan=True)


def test_native_tgam_sparse_profile_respects_metanorm_basis_floor():
    """Leave batches below the native tGAM basis requirement unchanged."""

    engine = SignalCorrector(
        _mixed_qc_dataset(),
        base_est="MetaNorm-tGAM",
        implementation="python",
        min_qc_for_correction=3,
        min_qc_for_oof=4,
        min_distinct_orders=3,
        n_jobs=1,
    )
    full = engine.fit_full()
    sparse = full.frame.columns.get_level_values("Batch") == "B1"
    assert (
        full.audit["effective_config"]["min_qc_for_correction"]
        == full.audit["support"]["min_qc_for_correction"]
        == 4
    )
    assert not full.audit["support"]["full_eligible"]["B1"].any()
    np.testing.assert_equal(
        full.frame.loc[:, sparse].to_numpy(),
        engine.frame.loc[:, sparse].to_numpy(),
    )


@pytest.mark.parametrize("model", ["tGAM", "rGAM"])
def test_gam_schema_accepts_python_implementation(model):
    """Validate the native GAM provider through the public schema."""
    from pimqc.config.schema import PipelineConfig

    implementation = "python"
    cfg = PipelineConfig.model_validate(
        {
            "SignalCorrector": {
                "base_est": f"MetaNorm-{model}",
                "implementation": implementation,
            }
        }
    )
    assert cfg.SignalCorrector.base_est == f"MetaNorm-{model}"
    engine = MetanormGAMCorrector(
        model=model, random_state=123, implementation=implementation
    )
    assert engine.implementation == implementation
