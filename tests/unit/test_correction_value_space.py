"""Raw correction scoring must never silently consume transformed values."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from pimqc.processing.correction import SignalCorrector
from pimqc.processing.numeric_domain import apply_correction_domain
from tests.correction_fixtures import (
    numeric_domain_dataset as _supported_dataset,
)


@pytest.mark.parametrize(
    "scale", ["log2", "log2p1", "vsn_glog", "centered_scaled"]
)
def test_correction_rejects_declared_nonraw_input_before_fitting(
    scale, monkeypatch
):
    """Reject unsupported input scales before dispatching the correction
    method.
    """
    data = _supported_dataset()
    data = replace(
        data,
        context=replace(
            data.context,
            extra_attrs={**data.context.extra_attrs, "value_scale": scale},
        ),
    )

    def fail(*args, **kwargs):
        raise AssertionError("Fitting must not start for transformed inputs")

    monkeypatch.setattr(
        "pimqc.processing.correction.analysis.RegressionCorrector", fail
    )
    with pytest.raises(ValueError, match="requires raw_positive"):
        SignalCorrector(data, base_est="QC-SVR").run_signal_correction()


@pytest.mark.parametrize("which", ["before", "after"])
def test_direct_correction_metrics_reject_positive_log_values(which):
    """Check scale metadata even when every log-transformed value is
    positive.
    """
    source = _supported_dataset().annotated_frame()
    logged = np.log2(source)
    logged.attrs["value_scale"] = "log2"
    # All numbers are positive, so a positivity check alone is insufficient.
    assert (logged.to_numpy() > 0).all()
    with pytest.raises(ValueError, match="requires raw_positive"):
        SignalCorrector.calculate_median_qc_rsd(logged)
    with pytest.raises(ValueError, match="requires raw_positive"):
        SignalCorrector.calculate_featurewise_d_ratio(
            logged if which == "before" else source,
            logged if which == "after" else source,
        )


def test_declared_log_output_is_not_relabelled_raw_or_double_inverted():
    """Respect the declared output scale when preparing intensities for
    evaluation.
    """
    reference = pd.DataFrame([[100.0, 200.0, 400.0]])
    output = np.log2(reference)
    output.attrs["value_scale"] = "log2"
    with pytest.raises(
        ValueError, match="Correction output requires raw_positive"
    ):
        apply_correction_domain(output, reference)


def test_blank_passthrough_preserves_zero_na_and_excludes_metric_domain():
    """Preserve Blank zeros and missing values outside the positive metric
    domain.
    """
    reference = pd.DataFrame([[0.0, np.nan, 0.5, 10.0]])
    corrected = pd.DataFrame([[99.0, 99.0, 0.25, -1.0]])
    result, report = apply_correction_domain(
        corrected,
        reference,
        blank_mask=np.array([True, True, False, False]),
    )
    np.testing.assert_allclose(
        result, [[0.0, np.nan, 0.25, np.nan]], equal_nan=True
    )
    assert report["observed_reference_count"] == 2
    assert report["new_missing_count"] == 1
    assert report["blank_passthrough_count"] == 2
    assert report["evaluation_scale"] == "raw_positive"


def test_public_stage_retains_zero_blank_after_numeric_domain(monkeypatch):
    """Check that the public correction stage returns the original zero
    Blank.
    """
    source = _supported_dataset()
    metadata = source.sample_metadata.copy()
    sample = metadata.index[metadata["Sample Type"] == "Sample"][0]
    metadata.loc[sample, "Sample Type"] = "Blank"
    values = source.intensity.copy()
    values[sample] = 0.0
    source = type(source).from_tables(
        values,
        metadata,
        source.feature_metadata,
        schema=source.schema,
        context=source.context,
    )

    class Provider:
        def __init__(self, **kwargs):
            pass

        def fit_transform(self, intensity_df, **kwargs):
            return {"Changed": (intensity_df + 1.0, None)}

    monkeypatch.setattr(
        "pimqc.processing.correction.analysis.RegressionCorrector", Provider
    )
    result = SignalCorrector(source, base_est="QC-SVR").run_signal_correction()
    np.testing.assert_array_equal(result.data["Changed"].intensity[sample], 0.0)
