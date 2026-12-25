"""Check equivalent correction behavior across independent backends."""

import numpy as np
import pandas as pd
import pytest

from pimqc.processing.correction import SignalCorrector
from pimqc.processing.correction.regression import RegressionCorrector
from tests.correction_fixtures import global_rfsc_frame
from tests.datasets import correction_dataset as _supported_dataset


def check_metanorm_route(monkeypatch, backend, provider, *, with_oof):
    """Exercise the declared provider and reject accidental routing to
    QC-RLSC.
    """
    from pimqc.processing.correction import analysis

    calls = []

    class Provider:
        def __init__(self, **kwargs):
            calls.append(kwargs)
            self.provenance = {"implementation": backend, "parameters": {}}
            self.diagnostics = {}

        def fit_transform(self, intensity_df, *args, **kwargs):
            oof = intensity_df.copy() if with_oof else None
            return {"MetaNorm-rLOESS corrected": (intensity_df.copy(), oof)}

    def wrong_provider(*args, **kwargs):
        raise AssertionError("MetaNorm reached the QC-RLSC provider")

    monkeypatch.setattr(analysis, provider, Provider)
    monkeypatch.setattr(analysis, "RegressionCorrector", wrong_provider)
    result = SignalCorrector(
        _supported_dataset(8),
        base_est="MetaNorm-rLOESS",
        implementation=backend,
    ).run_signal_correction()
    assert len(calls) == 1
    selection = result.audit.metrics["selection"]
    assert selection["selected_label"] == "MetaNorm-rLOESS"
    assert selection["implementation"] == backend
    outputs = result.audit.candidate_results["MetaNorm-rLOESS"]["stage_oof_dfs"]
    assert bool(outputs) == with_oof


def check_rfsc_boundary_blanks(implementation):
    """Verify restoration and return the expected input for adapter checks."""
    frame, batches, qc, order, blank = global_rfsc_frame()
    frame.columns = [f"S{i}" for i in range(frame.shape[1])]
    options = dict(
        implementation=implementation,
        rfsc_mode="statTarget-global",
        rf_n_tree=10,
        global_seed=7,
    )
    baseline = RegressionCorrector("QC-RFSC", **options).fit_transform(
        frame,
        batches,
        qc,
        order,
        blank_mask=blank,
    )["Global corrected"][0]
    expanded = pd.concat(
        [
            pd.DataFrame({"Leading blank": [0.0, np.nan]}, index=frame.index),
            frame,
            pd.DataFrame({"Trailing blank": [3.0, 4.0]}, index=frame.index),
        ],
        axis=1,
    )
    expanded_qc = np.r_[False, qc, False]
    expanded_blank = np.r_[True, blank, True]
    engine = RegressionCorrector("QC-RFSC", **options)
    with pytest.warns(UserWarning, match="boundary Blanks"):
        corrected, oof = engine.fit_transform(
            expanded,
            np.concatenate((["B1"], batches, ["B2"])),
            expanded_qc,
            np.r_[0.0, order, 7.0],
            blank_mask=expanded_blank,
        )["Global corrected"]
    pd.testing.assert_frame_equal(corrected.loc[:, frame.columns], baseline)
    pd.testing.assert_frame_equal(
        corrected.loc[:, expanded_blank], expanded.loc[:, expanded_blank]
    )
    assert oof is None
    assert engine.provenance["boundary_blank_policy"]["trimmed_count"] == 2
    return frame, blank


def check_invalid_fold_plan(monkeypatch, implementation):
    """Retain the completed regression fit and timing after fold setup fails."""
    frame, batches, qc, order = _invalid_fold_input()
    calls = []
    engine = RegressionCorrector("QC-SVR", implementation=implementation)

    def baseline(data, training_qc, *args):
        calls.append("full")
        np.testing.assert_array_equal(training_qc, qc)
        return np.full(data.shape, 100.0), {}

    monkeypatch.setattr(engine, "_fit_batch_baseline", baseline)
    invalid_folds = np.zeros(frame.shape[1], dtype=int)
    invalid_folds[0] = 0  # a non-QC column may not be held out
    full, oof = engine.fit_transform(
        frame, batches, qc, order, fold_ids=invalid_folds
    )["Intra-batch corrected"]

    assert calls == ["full"]
    assert np.isfinite(full.to_numpy()).all()
    assert oof is None
    execution = engine.diagnostics["execution"]
    assert execution["full_status"] == "ok"
    assert execution["oof_status"] == "failed"
    assert "Only non-Blank QC" in execution["oof_error"]
    assert execution["full_seconds"] >= 0
    assert execution["oof_seconds"] >= 0


def _invalid_fold_input():
    """Provide a single regression response with alternating QCs."""
    frame = pd.DataFrame([np.arange(12.0) + 100.0])
    qc = np.arange(12) % 2 == 1
    return frame, np.repeat("B1", 12), qc, np.arange(12.0)
