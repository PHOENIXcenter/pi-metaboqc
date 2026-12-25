"""Validate the production Metanorm adapter against the installed R package."""

import numpy as np
import pandas as pd

from pimqc import MetaboDatasetBuilder
from pimqc.processing.correction import SignalCorrector
from pimqc.processing.correction.metanorm import MetanormRLOESSCorrector

from .helpers import require_r_package
from .metanorm_reference import _run_metanorm_rloess


def test_production_metanorm_adapter_uses_original_worker() -> None:
    """Compare the production path with independently called original R code."""
    require_r_package("metanorm")
    samples = 20
    values = np.vstack(
        [
            np.linspace(10.0, 20.0, samples),
            np.linspace(20.0, 10.0, samples),
        ]
    )
    frame = pd.DataFrame(
        values,
        index=["F1", "F2"],
        columns=[f"S{i}" for i in range(samples)],
    )
    engine = MetanormRLOESSCorrector(random_state=123)
    corrected = engine.fit_transform(
        frame,
        batch_array=np.array(["B1"] * samples),
        qc_mask=np.ones(samples, dtype=bool),
        order_array=np.arange(samples, dtype=float),
    )
    output, oof = corrected["MetaNorm-rLOESS corrected"]
    assert oof is None
    assert output.shape == frame.shape
    assert np.isfinite(output.to_numpy(dtype=float)).all()
    expected_log = _run_metanorm_rloess(
        np.log2(frame),
        np.arange(samples, dtype=float),
        np.array(["B1"] * samples),
        np.array(["QC"] * samples),
        qc_only=True,
    )
    np.testing.assert_allclose(output, np.exp2(expected_log), rtol=1e-12)
    assert output.index.equals(frame.index)
    assert output.columns.equals(frame.columns)
    assert engine.provenance["package"] == "metanorm"
    assert engine.provenance["package_version"]
    assert engine.provenance["function"] == "metanorm::metanormWorker"


def test_metanorm_accepts_nonpositive_logs_of_positive_raw_intensities():
    """Raw intensities below one and exactly one must reach the log-space
    fit.
    """
    require_r_package("metanorm")
    order = np.arange(24.0, dtype=float)
    values = np.exp2(-1.2 + 0.04 * order + 0.02 * np.sin(order))
    values[10] = 1.0
    frame = pd.DataFrame([values], index=["subunit"])
    batch = np.repeat("B", len(order))
    engine = MetanormRLOESSCorrector(random_state=123)
    full, _ = engine.fit_transform(
        frame, batch, np.ones(len(order), bool), order
    )["MetaNorm-rLOESS corrected"]
    expected = np.exp2(
        _run_metanorm_rloess(
            np.log2(frame),
            order,
            batch,
            np.repeat("QC", len(order)),
            qc_only=True,
        )
    )
    assert np.isfinite(full.to_numpy()).all()
    np.testing.assert_allclose(full, expected, rtol=1e-12)


def _mixed_batch_data():
    """Create two runs bracketed by QC samples, with biologicals and a Blank."""
    rng = np.random.default_rng(89)
    count = 40
    order = np.tile(np.arange(1.0, count + 1), 2)
    batch = np.repeat(["Run B", "Run A"], count)
    qc = (order % 2 == 1) | (order == count)
    sample_type = np.where(qc, "Pooled QC", "Biological")
    sample_type[3] = "Blank"
    values = (
        np.arange(100.0, 900.0, 100.0)[:, None]
        * (1.0 + 0.003 * order + 0.03 * np.sin(order / 7))
        * np.where(batch == "Run A", 1.12, 1.0)
        * rng.lognormal(0, 0.015, (8, count * 2))
    )
    values[0, 5] = np.nan
    values[2, 8] = np.nan
    values[3, 47] = np.nan
    frame = pd.DataFrame(
        values,
        index=[f"Compound {i}" for i in range(8)],
        columns=[f"Injection {i}" for i in range(count * 2)],
    )
    return frame, order, batch, qc, sample_type


def test_mixed_batch_adapter_matches_original_and_preserves_missingness():
    """Preserve orientation, labels and existing NAs on a mixed study design."""
    require_r_package("metanorm")
    frame, order, batch, qc, sample_type = _mixed_batch_data()
    engine = MetanormRLOESSCorrector(random_state=123)
    corrected = engine.fit_transform(
        frame, batch, qc, order, sample_type_array=sample_type
    )["MetaNorm-rLOESS corrected"][0]
    expected_log = _run_metanorm_rloess(
        np.log2(frame),
        order,
        batch,
        np.where(qc, "QC", sample_type),
        qc_only=True,
    )
    expected = np.exp2(expected_log)
    # The framework's output-only Blank contract is deliberately applied
    # after the direct worker comparison, including interior Blanks.
    expected.loc[:, sample_type == "Blank"] = frame.loc[
        :, sample_type == "Blank"
    ]
    np.testing.assert_allclose(corrected, expected, rtol=1e-12, equal_nan=True)
    assert corrected.index.equals(frame.index)
    assert corrected.columns.equals(frame.columns)
    np.testing.assert_array_equal(corrected.isna(), frame.isna())
    assert "Blank" in engine.provenance["parameters"]["type"]
    assert "Pooled QC" in engine.provenance["parameters"]["input_type"]


def test_full_signal_corrector_r_stage_records_shared_oof(tmp_path):
    """Export the R route and record adapter-level shared-fold evidence."""
    require_r_package("metanorm")
    frame, order, batch, qc, sample_type = _mixed_batch_data()
    metadata = pd.DataFrame(
        {
            "Sample Name": frame.columns,
            "Sample Type": np.where(qc, "QC", sample_type),
            "Batch": batch,
            "Inject Order": order,
        }
    )
    metadata["Sample Type"] = metadata["Sample Type"].replace(
        {"Biological": "Sample"}
    )
    dataset = MetaboDatasetBuilder(metadata, frame).run_build().data
    result = SignalCorrector(
        dataset,
        base_est="MetaNorm-rLOESS",
        implementation="r",
    ).run_signal_correction(output_dir=str(tmp_path / "correction"))
    selection = result.audit.metrics["selection"]
    assert selection["implementation"] == "r"
    assert not selection["is_auto"]
    assert selection["selected_score"] is None
    assert selection["validation"]["status"] in {"available", "partial"}
    assert selection["validation"]["evaluation_basis"] == "full_model"
    assert selection["validation"]["qc_value_coverage"] > 0.0
    candidate = result.audit.candidate_results["MetaNorm-rLOESS"]
    assert candidate["stage_oof_dfs"]
    assert candidate["final_rsd_oof"] is not None
    assert np.isfinite(candidate["auto_score"])
    final = result.data["MetaNorm-rLOESS corrected"]
    assert final.intensity.index.equals(dataset.intensity.index)
    assert final.intensity.columns.equals(dataset.intensity.columns)
    assert list((tmp_path / "correction").glob("Correction_Dashboard*.svg"))


def test_original_worker_retains_predictions_with_missing_boundary_qc():
    """A missing edge QC excludes targets, not every prediction in that
    batch.
    """
    require_r_package("metanorm")
    order = np.arange(1.0, 42.0)
    qc = (order % 2) == 1
    raw = np.exp2(4 + 0.006 * order + 0.012 * np.sin(order / 3))
    raw[~qc] *= 1.05
    raw[0] = np.nan
    frame = pd.DataFrame(
        [raw], index=["F"], columns=[f"S{i}" for i in range(len(raw))]
    )
    batch = np.repeat("B", len(raw))
    support = {"full_eligible": pd.DataFrame({"B": [True]}, index=frame.index)}
    output = MetanormRLOESSCorrector(random_state=123).fit_transform(
        frame, batch, qc, order, support_manifest=support
    )["MetaNorm-rLOESS corrected"][0]
    in_range = (order >= 3) & np.isfinite(raw)
    expected_log = _run_metanorm_rloess(
        np.log2(frame.loc[:, in_range]),
        order[in_range],
        batch[in_range],
        np.where(qc[in_range], "QC", "Sample"),
        qc_only=True,
    )
    shift = float(
        np.nanmean(np.log2(raw))
        - np.log2(frame.loc[:, in_range]).to_numpy().mean()
    )
    expected = np.exp2(expected_log + shift)
    assert output.iloc[0, :2].isna().all()
    assert output.loc[:, in_range].notna().all().all()
    np.testing.assert_allclose(
        output.loc[:, in_range], expected, rtol=1e-12, atol=1e-12
    )


def test_original_worker_oof_query_does_not_leak_heldout_values_into_center():
    """Independently call the original worker with the same training QC
    labels.
    """
    require_r_package("metanorm")
    order = np.arange(1.0, 42.0)
    qc = (order % 2) == 1
    heldout = qc & np.isin(order, [1, 9, 17, 25, 33, 41])
    raw = np.exp2(4 + 0.006 * order + 0.012 * np.sin(order / 3))
    frame = pd.DataFrame(
        [raw], index=["F"], columns=[f"S{i}" for i in range(len(raw))]
    )
    batch = np.repeat("B", len(raw))
    support = {"full_eligible": pd.DataFrame({"B": [True]}, index=frame.index)}
    train = qc & ~heldout
    inside = (order >= order[train].min()) & (order <= order[train].max())
    engine = MetanormRLOESSCorrector(random_state=123)
    output = engine._fit_predict(
        frame,
        batch,
        train,
        order,
        np.where(qc, "QC", "Sample"),
        support,
        heldout_mask=heldout,
    )["MetaNorm-rLOESS corrected"][0]
    expected_log = _run_metanorm_rloess(
        np.log2(frame.loc[:, inside]),
        order[inside],
        batch[inside],
        np.where(train[inside], "QC", "Sample"),
        qc_only=True,
    )
    shift = float(np.log2(raw[~heldout]).mean() - np.log2(raw[inside]).mean())
    np.testing.assert_allclose(
        output.loc[:, inside], np.exp2(expected_log + shift), rtol=1e-12
    )
    assert output.loc[:, ~inside].isna().all().all()
    changed = frame.copy()
    changed.loc[:, heldout] *= 1e5
    other = engine._fit_predict(
        changed,
        batch,
        train,
        order,
        np.where(qc, "QC", "Sample"),
        support,
        heldout_mask=heldout,
    )["MetaNorm-rLOESS corrected"][0]
    np.testing.assert_allclose(
        output.loc[:, ~heldout],
        other.loc[:, ~heldout],
        rtol=1e-12,
        equal_nan=True,
    )


def test_original_metanorm_shared_folds_keep_each_interior_prediction():
    """Boundary holdouts must no longer erase two complete OOF folds."""
    require_r_package("metanorm")
    order = np.arange(1.0, 62.0)
    qc = (order % 2) == 1
    folds = np.full(len(order), -1, dtype=int)
    folds[qc] = np.arange(qc.sum()) % 3
    raw = np.exp2(4 + 0.006 * order + 0.012 * np.sin(order / 3))
    frame = pd.DataFrame(
        [raw], index=["F"], columns=[f"S{i}" for i in range(len(raw))]
    )
    support = {
        key: pd.DataFrame({"B": [True]}, index=frame.index)
        for key in ("full_eligible", "oof_eligible")
    }
    engine = MetanormRLOESSCorrector(random_state=123)
    full, oof = engine.fit_transform(
        frame,
        np.repeat("B", len(raw)),
        qc,
        order,
        support_manifest=support,
        fold_ids=folds,
    )["MetaNorm-rLOESS corrected"]
    assert full.notna().all().all()
    for fold in range(3):
        train = qc & (folds != fold)
        held = folds == fold
        within = (order >= order[train].min()) & (order <= order[train].max())
        assert (held & within).any()
        assert oof.loc[:, held & within].notna().all().all()
        assert oof.loc[:, held & ~within].isna().all().all()
        records = engine.diagnostics["fit_records"][f"fold_{fold}"][
            "feature_batch_fits"
        ]
        assert records[0]["status"] in {"ok", "partial"}
