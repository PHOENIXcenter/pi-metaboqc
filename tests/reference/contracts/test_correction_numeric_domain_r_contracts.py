"""Verify restored missingness and numerical policies for R outputs."""

import numpy as np
import pytest

from pimqc.processing.correction import SignalCorrector
from pimqc.processing.r_backend import RBackendError, _validate_output
from tests.correction_fixtures import (
    numeric_domain_dataset as _supported_dataset,
)
from tests.reference.contracts.serrf_fixtures import mock_source as _mock_source


def test_r_serrf_restored_na_reaches_imputation_and_observed_scoring(
    monkeypatch,
):
    """Stage scoring ignores original gaps without consuming later
    imputation.
    """
    from pimqc.processing.correction import serrf_r, serrf_r_validation
    from pimqc.processing.imputation import MissingValueImputer

    _mock_source(monkeypatch)
    source = _supported_dataset(missing=True, with_oof=True)

    def run(frame, **kwargs):
        return (frame * 2).fillna(999.0), {
            "implementation": "r",
            "parameters": {},
        }

    monkeypatch.setattr(serrf_r, "run_r_function", run)
    monkeypatch.setattr(serrf_r_validation, "run_r_function", run)
    result = SignalCorrector(
        source,
        base_est="SERRF",
        implementation="r",
        serrf_r_source="app.R",
        serrf_corr_features=4,
        cv_folds=5,
    ).run_signal_correction()
    corrected = list(result.data.values())[-1]
    assert np.isnan(corrected.intensity.loc["F0", "S0"])
    selection = result.audit.metrics["selection"]
    provenance = selection["implementation_provenance"][0]
    assert provenance["restored_missing_count"] == 1
    assert selection["validation"]["score_sample_observed_coverage"] == 1.0
    assert selection["validation"]["score_qc_observed_coverage"] == 1.0
    domain = selection["numeric_domain"]["SERRF corrected"]
    assert domain["full"]["new_missing_count"] == 0
    assert domain["oof"]["new_missing_count"] == 0

    imputer = MissingValueImputer(corrected, mar_method="Median")
    monkeypatch.setattr(
        imputer,
        "_evaluate_imputation_candidate",
        lambda *args, **kwargs: ({}, np.array([]), np.array([])),
    )
    imputed = imputer.transform_imputation()
    assert not imputed.audit.skipped
    assert imputed.data.intensity.loc["F0", "S0"] > 0
    observed = corrected.intensity.notna().to_numpy()
    np.testing.assert_array_equal(
        imputed.data.intensity.to_numpy()[observed],
        corrected.intensity.to_numpy()[observed],
    )


def test_r_domain_deferral_keeps_shape_and_observation_contracts():
    """Defer numeric-domain decisions without weakening structural
    validation.
    """
    original = np.ones((2, 2))
    values = np.array([[np.inf, np.nan], [-1, 0]])
    options = {"preserve_observed": False, "allow_missing": False}
    with pytest.raises(RBackendError, match="nonfinite"):
        _validate_output(original, values, **options)
    _validate_output(original, values, defer_output_domain=True, **options)
    with pytest.raises(RBackendError, match="shape"):
        _validate_output(
            original, values[:1], defer_output_domain=True, **options
        )
    with pytest.raises(RBackendError, match="changed observations"):
        _validate_output(
            original,
            values,
            defer_output_domain=True,
            preserve_observed=True,
            allow_missing=False,
        )
