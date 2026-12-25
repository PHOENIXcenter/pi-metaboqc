"""Check Python WaveICA's temporary input and restored missing positions."""

import numpy as np
import pandas as pd
import pytest

from pimqc.processing.correction.waveica import WaveICA2Corrector


def test_waveica_missing_median_excludes_blank_proxy(monkeypatch):
    """A Blank interpolation must not change the non-Blank median."""
    frame = pd.DataFrame(
        [
            [1, np.nan, 9, 9000, 11, 13, 10, 10, 10, 10, 10],
            [2, 4, 6, np.nan, 8, 10, 10, 10, 10, 10, 10],
        ],
        columns=list("abcdefghijk"),
        dtype=float,
    )
    original = frame.copy(deep=True)
    order = np.array([6, 2, 5, 1, 4, 3, 7, 8, 9, 10, 11], dtype=float)
    blanks = np.zeros(11, dtype=bool)
    blanks[3] = True
    engine = WaveICA2Corrector(n_levels=1, cutoff=1)
    captured = {}
    decompose = engine._decompose

    def capture(values):
        captured["values"] = values.copy()
        return decompose(values)

    monkeypatch.setattr(engine, "_decompose", capture)
    result, _ = engine.fit_transform(frame, order, blank_mask=blanks)[
        "WaveICA 2.0"
    ]
    sorted_positions = np.argsort(order, kind="stable")
    # WaveICA fits the joint sequence after removing Blank columns.  Locate
    # the missing non-Blank observation in that retained coordinate system.
    retained_sorted = sorted_positions[~blanks[sorted_positions]]
    missing_position = int(np.flatnonzero(retained_sorted == 1)[0])
    assert captured["values"][missing_position, 0] == 10
    assert np.isfinite(captured["values"]).all()
    np.testing.assert_array_equal(result.isna(), frame.isna())
    pd.testing.assert_frame_equal(frame, original)
    assert "missing_input_adapter" in engine.diagnostics


@pytest.mark.parametrize("value", [np.inf, -np.inf, np.nan])
def test_waveica_rejects_unsupported_feature_before_decomposition(value):
    """No zero fallback is permitted for a feature with no fit reference."""
    frame = pd.DataFrame([[value] * 12, list(range(12))], dtype=float)
    with pytest.raises(ValueError):
        WaveICA2Corrector().fit_transform(frame, np.arange(12))


def test_waveica_keeps_oof_failure_timing_with_completed_full(monkeypatch):
    """Restoring Full diagnostics must not discard the final OOF status."""
    frame = pd.DataFrame([[1.0, 2.0, 3.0, 4.0]])
    engine = WaveICA2Corrector()
    monkeypatch.setattr(engine, "_fit_full", lambda *args: frame.copy())

    def unavailable(*args):
        raise ValueError("fold setup failed")

    monkeypatch.setattr(
        "pimqc.processing.correction.waveica_validation.waveica_oof",
        unavailable,
    )
    full, oof = engine.fit_transform(
        frame, np.arange(4), fold_ids=np.array([0, 1, 0, 1])
    )["WaveICA 2.0"]
    pd.testing.assert_frame_equal(full, frame)
    assert oof is None
    execution = engine.diagnostics["execution"]
    assert execution["full_status"] == "ok"
    assert execution["oof_status"] == "failed"
    assert execution["oof_seconds"] >= 0
    assert "fold setup failed" in execution["oof_error"]


@pytest.mark.parametrize("retained", [4, 9])
def test_waveica_rejects_small_training_domain(retained):
    """Require at least ten training injections before fitting WaveICA."""

    frame = pd.DataFrame(np.arange(24).reshape(2, 12) + 1.0)
    blank = np.arange(12) >= retained
    with pytest.raises(ValueError, match="at least ten"):
        WaveICA2Corrector().fit_transform(
            frame, np.arange(12), blank_mask=blank
        )
