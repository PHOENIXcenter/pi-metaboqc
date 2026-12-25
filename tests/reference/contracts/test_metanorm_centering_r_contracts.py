"""Preserve MetaNorm's global center when support requires per-batch calls."""

import numpy as np
import pandas as pd

from pimqc.processing.correction.metanorm import MetanormRLOESSCorrector


def _two_batches():
    """Make different batch offsets, unequal sizes, missing cells and Blanks."""
    first = np.arange(8.0)
    second = np.arange(10.0)
    order = np.concatenate([first, second])
    batch = np.repeat(["B1", "B2"], [len(first), len(second)])
    qc = np.isin(order, [1.0, 2.0, 4.0, 6.0])
    qc[8:] = np.isin(second, [1.0, 2.0, 4.0, 6.0, 8.0])
    blank = (order == 0) | np.concatenate([first == 7, second == 9])
    types = np.where(qc, "QC", np.where(blank, "Blank", "Sample"))
    baseline = np.where(batch == "B1", -3.0, 5.0) + 0.08 * order
    feature_offsets = np.array([0.0, 2.0, -1.0])
    residual = np.where(qc, 0.0, 0.3)
    logged = baseline + feature_offsets[:, None] + residual
    values = np.exp2(logged)
    values[:, blank] = [0.0, np.inf, -10.0, 1e200]
    # A missing Sample does not contribute to the feature's global center.
    values[0, 3] = np.nan
    # B2 is unsupported for this feature; valid observed Samples still belong
    # to the global input center, just as they do in the native implementation.
    values[1, (batch == "B2") & qc] = np.nan
    # An entirely missing feature must stay unsupported without a mean warning.
    values[2, ~blank] = np.nan
    frame = pd.DataFrame(
        values,
        index=["both", "B1_only", "unsupported"],
        columns=[f"S{i}" for i in range(len(order))],
    )
    support = {
        "full_eligible": pd.DataFrame(
            {"B1": [True, True, False], "B2": [True, False, False]},
            index=frame.index,
        )
    }
    return frame, batch, qc, order, types, support, baseline, feature_offsets


def _fake_worker(
    monkeypatch, frame, baseline, feature_offsets, fail_batch=None
):
    """Model upstream y - per-batch prediction + mean(worker input)."""
    calls = []

    def run(data, **kwargs):
        calls.append(kwargs)
        assert "Blank" not in kwargs["parameters"]["input_type"]
        columns = frame.columns.get_indexer(data.columns)
        rows = frame.index.get_indexer(data.index)
        prediction = baseline[columns] + feature_offsets[rows, None]
        local_mean = np.nanmean(data.to_numpy(), axis=1)
        result = data - prediction + local_mean[:, None]
        if kwargs["parameters"]["batch"][0] == fail_batch:
            result.loc[:, :] = np.nan
        return result, {"implementation": "r", "warnings": []}

    monkeypatch.setattr(
        "pimqc.processing.correction.metanorm.run_r_function", run
    )
    return calls


def test_supported_batches_use_one_observation_weighted_global_log_center(
    monkeypatch,
):
    """Separate fits must not retain separate centers or average batch means."""
    frame, batch, qc, order, types, support, baseline, offsets = _two_batches()
    calls = _fake_worker(monkeypatch, frame, baseline, offsets)
    engine = MetanormRLOESSCorrector(random_state=123)
    output, oof = engine.fit_transform(frame, batch, qc, order, types, support)[
        "MetaNorm-rLOESS corrected"
    ]

    nonblank = types != "Blank"
    global_center = np.nanmean(np.log2(frame.loc["both", nonblank]))
    baseline_full = baseline + offsets[0]
    expected = np.exp2(
        np.log2(frame.loc["both", nonblank])
        - baseline_full[nonblank]
        + global_center
    )
    np.testing.assert_allclose(
        output.loc["both", nonblank], expected, equal_nan=True
    )
    np.testing.assert_allclose(output.loc["both", qc], np.exp2(global_center))

    # Partial support must not change the native all-observed-nonBlank center.
    one_center = np.nanmean(np.log2(frame.loc["B1_only", nonblank]))
    corrected = (batch == "B1") & nonblank
    expected_one = np.exp2(
        np.log2(frame.loc["B1_only", corrected])
        - baseline[corrected]
        - offsets[1]
        + one_center
    )
    np.testing.assert_allclose(output.loc["B1_only", corrected], expected_one)
    pd.testing.assert_series_equal(
        output.loc["B1_only", batch == "B2"],
        frame.loc["B1_only", batch == "B2"],
    )
    pd.testing.assert_series_equal(
        output.loc["unsupported"], frame.loc["unsupported"]
    )
    pd.testing.assert_frame_equal(
        output.loc[:, ~nonblank], frame.loc[:, ~nonblank]
    )
    np.testing.assert_array_equal(output.isna(), frame.isna())
    assert len(calls) == 2
    assert oof is None
    assert "global observed non-Blank" in engine.provenance["centering_policy"]


def test_global_center_does_not_repair_failed_eligible_batch(monkeypatch):
    """Replacing the worker center preserves failures and unsupported raw
    cells.
    """
    frame, batch, qc, order, types, support, baseline, offsets = _two_batches()
    _fake_worker(monkeypatch, frame, baseline, offsets, fail_batch="B2")
    engine = MetanormRLOESSCorrector(random_state=123)
    output, _ = engine.fit_transform(frame, batch, qc, order, types, support)[
        "MetaNorm-rLOESS corrected"
    ]
    failed = (batch == "B2") & (types != "Blank")
    assert output.loc["both", failed].isna().all()
    pd.testing.assert_series_equal(
        output.loc["B1_only", batch == "B2"],
        frame.loc["B1_only", batch == "B2"],
    )
    pd.testing.assert_frame_equal(
        output.loc[:, types == "Blank"], frame.loc[:, types == "Blank"]
    )
    assert any(
        record["status"] == "fit_failed" and record["batch"] == "B2"
        for record in engine.diagnostics["feature_batch_fits"]
    )
