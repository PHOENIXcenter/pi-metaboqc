"""Verify GAM adapter calls, shared folds and fixed mgcv predictions."""

import numpy as np
import pandas as pd
import pytest

from pimqc.processing.correction import SignalCorrector
from pimqc.processing.correction.metanorm_gam import MetanormGAMCorrector


@pytest.mark.parametrize("model", ["tGAM", "rGAM"])
def test_gam_preserves_support_missingness_and_raw_space(monkeypatch, model):
    """Check the GAM adapter's support masks, missing cells, and returned
    scale.
    """
    frame = pd.DataFrame(
        [
            [
                0.0,
                2.0,
                3.0,
                4.0,
                np.nan,
                6.0,
                7.0,
                0.0,
                8.0,
                9.0,
                10.0,
                11.0,
                12.0,
                13.0,
            ],
            [
                0.0,
                3.0,
                4.0,
                5.0,
                6.0,
                7.0,
                8.0,
                0.0,
                9.0,
                10.0,
                11.0,
                12.0,
                13.0,
                14.0,
            ],
        ],
        index=["eligible", "unsupported"],
    )
    batch = np.repeat(["A", "B"], 7)
    types = np.tile(["Blank", "QC", "Sample", "QC", "QC", "Sample", "QC"], 2)
    eligibility = pd.DataFrame(
        {"A": [True, False], "B": [False, False]}, index=frame.index
    )
    seen = {}

    def fake(data, **kwargs):
        seen.update(kwargs)
        assert set(kwargs["parameters"]["batch"]) == {"A", "B"}
        assert np.isnan(data.iloc[:, 6:]).all().all()
        assert kwargs["parameters"]["model"] == model
        assert kwargs["parameters"]["QConly"] is True
        assert kwargs["parameters"]["QCcheck"] is False
        # Emulate the original worker centering its eligible observations.
        raw_log = np.log2(frame.loc["eligible", types != "Blank"].to_numpy())
        difference = np.nanmean(raw_log) - np.nanmean(data.to_numpy())
        result = data - difference + 1  # double the eligible raw values
        return result, {
            "implementation": "r",
            "diagnostics": {},
            "warnings": [],
        }

    monkeypatch.setattr(
        "pimqc.processing.correction.metanorm_gam.run_r_function", fake
    )
    engine = MetanormGAMCorrector(model=model, random_state=123, n_jobs=1)
    result, oof = engine.fit_transform(
        frame,
        batch,
        types == "QC",
        np.tile(np.arange(7), 2),
        types,
        {"full_eligible": eligibility},
    )[f"MetaNorm-{model} corrected"]
    expected = frame.copy()
    expected.iloc[0, 1:7] *= 2
    pd.testing.assert_frame_equal(result, expected)
    assert oof is None
    assert engine.diagnostics["execution"]["oof_status"] == "unavailable"
    assert seen["function"] == "metanorm::metanormWorker"


@pytest.mark.parametrize("model", ["tGAM", "rGAM"])
def test_gam_public_r_route_uses_shared_fold_contract(monkeypatch, model):
    """Verify that the public R route forwards the stage's shared OOF
    assignments.
    """
    from tests.datasets import correction_dataset as _supported_dataset

    seen = {}
    fit_seen = {}

    class Provider:
        def __init__(self, **kwargs):
            seen.update(kwargs)
            self.provenance = {"implementation": "r", "parameters": {}}
            self.diagnostics = {}

        def fit_transform(self, intensity_df, **kwargs):
            fit_seen.update(kwargs)
            return {f"MetaNorm-{model} corrected": (intensity_df.copy(), None)}

    monkeypatch.setattr(
        "pimqc.processing.correction.analysis.MetanormGAMCorrector", Provider
    )
    result = SignalCorrector(
        _supported_dataset(8),
        base_est=f"MetaNorm-{model}",
        implementation="r",
        n_jobs=2,
    ).run_signal_correction()
    assert seen["model"] == model
    assert seen["n_jobs"] == 2
    payload = result.audit.candidate_results[f"MetaNorm-{model}"]
    assert not payload["stage_oof_dfs"]
    assert "no usable held-out QC" in payload["validation"]["reason"]
    assert "fold_ids" in fit_seen
    assert "plan" in fit_seen


@pytest.mark.parametrize("model", ["tGAM", "rGAM"])
def test_gam_schema_accepts_r_implementation(model):
    """Validate the original R GAM provider through the public schema."""
    from pimqc.config.schema import PipelineConfig

    implementation = "r"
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


def test_native_tgam_matches_mgcv_inside_and_beyond_training_qcs():
    """Reference predictions from mgcv::gam(y ~ s(x,k=5), family=scat(),
    method="REML").
    """
    from pimqc.processing.correction.gam_python import _fit_batch_tgam, _predict

    x = np.arange(1.0, 21.0)
    y = (
        8
        + 0.03 * x
        + np.sin(x / 5)
        + np.random.default_rng(42).standard_t(5, len(x)) * 0.08
    )
    coefficients, basis = _fit_batch_tgam(x, y, basis_dimension=5)
    predicted = _predict(coefficients, basis, [-3, 0.825, 10.5, 19.95, 24])
    np.testing.assert_allclose(
        predicted,
        [7.59116934, 8.28435356, 9.19417720, 7.76084492, 7.11356917],
        rtol=0.0,
        atol=0.002,
    )


def test_native_tgam_matches_mgcv_with_two_outlying_endpoint_qcs():
    """A real short batch whose mgcv REML optimum has df close to three."""
    from pimqc.processing.correction.gam_python import _fit_batch_tgam, _predict

    x = np.array(
        [5, 12, 21, 32, 43, 50, 59, 67, 74, 84, 93, 100, 111, 125, 141, 157]
    )
    y = np.array(
        [
            16.119195,
            16.096415,
            16.156298,
            16.150367,
            16.184481,
            16.221109,
            16.261316,
            16.349815,
            16.352984,
            16.155766,
            16.222763,
            16.233425,
            16.287739,
            16.245665,
            18.325262,
            18.340330,
        ]
    )
    audit = {}
    coefficients, basis = _fit_batch_tgam(
        x, y, basis_dimension=4, diagnostics=audit
    )
    np.testing.assert_allclose(
        _predict(coefficients, basis, [5, 84, 157]),
        [16.132444, 16.242665, 16.342845],
        rtol=0,
        atol=0.002,
    )
    assert audit["df"] < 3.01
    assert audit["scale"] == pytest.approx(0.08502, abs=0.002)
