"""Numerical contracts for dispersion across raw-intensity measurement units."""

import numpy as np
import pandas as pd
import pytest

from pimqc.processing.correction.ruv import QCRUVCorrector
from pimqc.processing.correction.ruv_original import OriginalRUVIIICorrector
from pimqc.statistics.dispersion import stable_cv, stable_d_ratio


@pytest.mark.parametrize("scale", [1.0, 1e294, 1e-200, 1e-300])
def test_dispersion_ratios_are_invariant_to_measurement_units(scale):
    """Both huge and tiny finite units retain the same QC precision and D."""
    qc = np.array([9.0, 10.0, 11.0])
    subject = np.array([10.0, 20.0, 30.0])
    with np.errstate(all="raise"):
        cv = stable_cv(qc * scale)
        d_ratio = stable_d_ratio(qc * scale, subject * scale)
    assert cv == pytest.approx(0.1)
    assert d_ratio == pytest.approx(100.0 / np.hypot(1.0, 10.0))


def test_common_scale_keeps_different_group_dispersion():
    """Independent group normalization would incorrectly return sqrt(0.5)."""
    qc = np.array([1.0, 2.0, 3.0]) * 1e294
    subject = np.array([1.0, 2.0, 3.0]) * 1e296
    with np.errstate(all="raise"):
        value = stable_d_ratio(qc, subject)
    assert value == pytest.approx(100.0 / np.hypot(1.0, 100.0))


@pytest.mark.parametrize("scale", [1.0, 1e294, 1e-200])
def test_zero_variance_boundaries_are_defined_without_an_epsilon(scale):
    """One zero SD is valid, while two zero SDs leave D undefined."""
    constant = np.full(3, 7.0 * scale)
    variable = np.array([6.0, 7.0, 8.0]) * scale
    with np.errstate(all="raise"):
        assert stable_d_ratio(constant, variable) == 0.0
        assert stable_d_ratio(variable, constant) == 100.0
        assert np.isnan(stable_d_ratio(constant, constant))
        assert stable_cv(constant) == 0.0


def test_adjacent_large_floats_retain_their_dispersion():
    """Binary scaling and shifted centering preserve representable variation."""
    base = 1e294
    next_value = np.nextafter(base, np.inf)
    next_twice = np.nextafter(next_value, np.inf)
    values = np.array([base, next_value, next_twice])
    with np.errstate(all="raise"):
        assert stable_cv(values) == pytest.approx(
            (next_value - base) / next_value,
            rel=1e-14,
        )
        assert stable_d_ratio(values, values) == pytest.approx(
            100.0 / np.sqrt(2.0),
        )


def test_subnormal_units_and_extreme_group_scales_remain_valid():
    """Subnormal observations must not be mistaken for constant intensities."""
    unit = np.nextafter(0.0, 1.0)
    tiny = np.array([1.0, 2.0, 3.0]) * unit
    with np.errstate(all="raise"):
        assert stable_cv(tiny) == pytest.approx(0.5)
        assert stable_d_ratio(tiny, tiny) == pytest.approx(100 / np.sqrt(2))
        assert stable_d_ratio(tiny, np.array([1.0, 2.0, 3.0]) * 1e294) == 0.0


def test_large_constant_mean_does_not_erase_tiny_group_dispersion():
    """The common scale must follow dispersion rather than a constant mean."""
    variable = np.array([1.0, 2.0, 3.0]) * 1e-200
    constant = np.full(3, 1e294)
    with np.errstate(all="raise"):
        assert stable_d_ratio(variable, constant) == 100.0
        assert stable_d_ratio(constant, variable) == 0.0


def test_missing_and_invalid_observations_have_explicit_contracts():
    """Missing values are omitted, but infinity cannot silently improve D."""
    with np.errstate(all="raise"):
        assert stable_cv([1.0, np.nan, 3.0]) == pytest.approx(np.sqrt(2) / 2)
        assert stable_d_ratio([1.0, np.nan, 3.0], [1.0, 3.0]) == pytest.approx(
            100 / np.sqrt(2),
        )
        for values in ([], [np.nan, np.nan], [1.0], [1.0, np.inf], [0.0, 0.0]):
            assert np.isnan(stable_cv(values))
        for values in ([], [np.nan, np.nan], [1.0], [1.0, np.inf]):
            assert np.isnan(stable_d_ratio(values, [1.0, 2.0, 3.0]))
        assert np.isnan(stable_cv([-1.0, 1.0]))
        assert np.isnan(stable_cv([-2.0, -1.0]))


def test_dispersion_reductions_keep_feature_axis_and_ddof():
    """Feature batches reduce along the declared sample axis without mixing."""
    values = np.array([[1.0, 2.0, 3.0], [2.0, 2.0, 2.0]])
    expected = np.array([0.5, 0.0])
    with np.errstate(all="raise"):
        np.testing.assert_allclose(stable_cv(values), expected)
        np.testing.assert_allclose(stable_cv(values.T, axis=0), expected)
        np.testing.assert_allclose(
            stable_d_ratio(values, values[:1].repeat(2, axis=0)),
            [100 / np.sqrt(2), 0.0],
        )
        assert stable_cv([2.0], ddof=0) == 0.0
        assert np.isnan(stable_d_ratio([2.0], [3.0], ddof=0))
    with pytest.raises(ValueError, match="feature dimensions"):
        stable_d_ratio(values, values[:1])
    with pytest.raises(ValueError, match="ddof"):
        stable_cv(values, ddof=-1)


def _ruv_input():
    rng = np.random.default_rng(41)
    frame = pd.DataFrame(
        rng.lognormal(mean=3.0, sigma=0.4, size=(4, 9)),
        index=["control_a", "control_b", "feature_c", "feature_d"],
        columns=[f"sample_{i}" for i in range(9)],
    )
    qc = np.array([True] * 6 + [False] * 3)
    return frame, qc, ["control_a", "control_b"]


@pytest.mark.parametrize("corrector", [OriginalRUVIIICorrector, QCRUVCorrector])
def test_ruv_saturated_projection_marks_roundoff_as_degenerate(corrector):
    """Full and held-out controls have algebraically constant projections."""
    frame, qc, controls = _ruv_input()
    engine = corrector(k=2)
    full, oof = engine.fit_transform(
        frame,
        qc,
        controls,
        fold_ids=np.array([0, 0, 1, 1, 2, 2, -1, -1, -1]),
    )[engine.method_name]
    for output in (full, oof, engine.transform(frame)):
        metadata = output.attrs["degenerate_projection"]
        assert metadata["feature_ids"] == controls
        assert metadata["reason"] == "saturated_control_projection"
        assert metadata["effective_k"] == metadata["control_count"] == 2
    # These numerical residues must not become a finite D-ratio comparison.
    control_range = np.ptp(full.loc[controls].to_numpy(), axis=1)
    assert np.all(control_range < 1e-10)
    assert engine.diagnostics["requested_k"] == 2
    assert engine.diagnostics["effective_k"] == 2
    assert "degenerate_projection" not in frame.attrs


@pytest.mark.parametrize("corrector", [OriginalRUVIIICorrector, QCRUVCorrector])
def test_ruv_nonsaturated_projection_does_not_flag_all_controls(corrector):
    """A lower-rank correction may retain meaningful control dispersion."""
    frame, qc, controls = _ruv_input()
    engine = corrector(k=1)
    full, _ = engine.fit_transform(frame, qc, controls)[engine.method_name]
    assert full.attrs["degenerate_projection"]["feature_ids"] == []
    assert np.any(np.ptp(full.loc[controls].to_numpy(), axis=1) > 1e-6)
