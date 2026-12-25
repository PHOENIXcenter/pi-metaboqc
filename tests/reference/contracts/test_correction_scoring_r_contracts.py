"""Check AUTO support, replay and eligibility with simulated R providers."""

import json

import numpy as np
import pandas as pd
import pytest

from pimqc.dataset import MetaboDatasetBuilder
from pimqc.processing.correction import SignalCorrector
from pimqc.statistics import reweight_scorecard
from tests.datasets import correction_dataset as _supported_dataset
from tests.reference.contracts.auto_providers import _auto_providers


def test_zero_full_support_is_explicit_passthrough_and_auto_is_ineligible(
    monkeypatch,
):
    """Preserve unsupported Full blocks and exclude them from AUTO selection."""
    _auto_providers(monkeypatch)
    data = _supported_dataset(4)
    raw = data.intensity.copy()
    raw.loc[:, raw.columns[2]] = np.nan
    dataset = type(data).from_tables(
        raw,
        data.sample_metadata,
        data.feature_metadata,
        schema=data.schema,
        context=data.context,
    )
    options = dict(
        implementation="r",
        serrf_r_source="author.R",
        ruv_control_features=["F0", "F1"],
    )
    result = SignalCorrector(
        dataset, base_est="SERRF", **options
    ).transform_correction()
    summary = result.audit.metrics["selection"]["full_blocks"]
    assert summary["applied_blocks"] == 0
    assert summary["by_batch"][0]["unsupported_passthrough_blocks"] == len(raw)
    pd.testing.assert_frame_equal(
        next(iter(result.data.values())).intensity, raw
    )
    with pytest.warns(UserWarning, match="lacks original QC support"):
        with pytest.raises(ValueError, match="No supported Full block"):
            SignalCorrector(
                dataset, base_est="Auto", **options
            ).transform_correction()


def test_auto_fallback_uses_original_feature_support(monkeypatch):
    """Use the two-component Full fallback when input observations cannot
    support OOF.
    """
    _auto_providers(monkeypatch)
    # Eight QC labels suffice, but only five measurements remain per feature.
    data = _supported_dataset(8)
    values = data.intensity.copy()
    qc_names = data.sample_metadata.index[
        data.sample_metadata["Sample Type"] == "QC"
    ]
    values.loc[:, qc_names[2:5]] = np.nan
    data = data.with_intensity(values)
    engine = SignalCorrector(
        data,
        implementation="r",
        base_est="Auto",
        cv_folds=5,
        serrf_r_source="author.R",
        ruv_control_features=["F0", "F1"],
    )
    with pytest.warns(UserWarning, match="lacks original QC support"):
        result = engine.run_signal_correction()
    support = engine.config["oof_support"]
    assert support["qc_counts_by_batch"] == [8]
    assert support["evaluable_feature_counts_by_batch"] == [0]
    assert support["common_evidence"] is False
    assert all(row["fold_id"] == -1 for row in engine.config["fold_manifest"])
    selection = result.audit.metrics["selection"]
    assert selection["selection_mode"] == "full_fallback"
    for candidate in selection["candidate_results"]:
        assert candidate["validation"]["effective_folds_by_batch"] == [0]
        assert set(candidate["score_weights"]) == {
            "qc_performance",
            "sample_structure",
        }


def test_five_qcs_use_full_fallback_when_holdout_rsd_cannot_be_estimated(
    monkeypatch,
):
    """Require enough QC in each fold to calculate the new held-out RSD gain."""
    _auto_providers(monkeypatch)
    engine = SignalCorrector(
        _supported_dataset(5),
        implementation="r",
        base_est="Auto",
        cv_folds=2,
        serrf_r_source="author.R",
        ruv_control_features=["F0", "F1"],
    )
    with pytest.warns(UserWarning, match="lacks original QC support"):
        selection = engine.run_signal_correction().audit.metrics["selection"]
    assert selection["selection_mode"] == "full_fallback"
    assert engine.config["oof_support"]["common_evidence"] is False
    assert engine.config["oof_support"]["heldout_qc_gain_units_by_batch"] == {
        "B1": 0
    }
    assert all(row["fold_id"] == -1 for row in engine.config["fold_manifest"])


def test_partly_unsupported_features_do_not_disable_shared_oof(monkeypatch):
    """Keep shared OOF available for features that meet the batch support
    rules.
    """
    _auto_providers(monkeypatch, serrf_oof="unchanged")
    data = _supported_dataset(8)
    values = data.intensity.copy()
    qc_names = data.sample_metadata.index[
        data.sample_metadata["Sample Type"] == "QC"
    ]
    values.loc["F0", qc_names[2:6]] = np.nan
    data = type(data).from_tables(
        values,
        data.sample_metadata,
        data.feature_metadata,
        schema=data.schema,
        context=data.context,
    )
    engine = SignalCorrector(
        data,
        implementation="r",
        base_est="Auto",
        cv_folds=5,
        serrf_r_source="author.R",
        ruv_control_features=["F0", "F1"],
    )
    result = engine.run_signal_correction()
    assert engine.config["oof_support"][
        "evaluable_feature_counts_by_batch"
    ] == [19]
    assert result.audit.metrics["selection"]["selection_mode"] == "oof_scored"


def test_finite_oof_rsd_without_paired_d_is_not_an_auto_candidate(monkeypatch):
    """Require paired D-ratio evidence for a candidate scored on held-out
    QCs.
    """
    from pimqc.processing.correction import analysis

    _auto_providers(monkeypatch)

    class PartialProvider:
        def __init__(self, **kwargs):
            pass

        def fit_transform(self, intensity_df, *args, **kwargs):
            oof = intensity_df.copy()
            sample = oof.columns.get_level_values("Sample Type") == "Sample"
            oof.loc[:, sample] = np.nan
            return {"SERRF": (intensity_df.copy(), oof)}

    monkeypatch.setattr(analysis, "SERRFRCorrector", PartialProvider)
    result = SignalCorrector(
        _supported_dataset(8),
        implementation="r",
        base_est="Auto",
        cv_folds=3,
        serrf_r_source="author.R",
        ruv_control_features=["F0", "F1"],
    ).run_signal_correction()
    selection = result.audit.metrics["selection"]
    candidate = next(
        row
        for row in selection["candidate_results"]
        if row["method"] == "SERRF"
    )
    assert np.isfinite(candidate["final_rsd_oof"])
    assert candidate["status"] == "ineligible"
    assert candidate["auto_score"] is None
    assert (
        candidate["score_weight_provenance"]["active_profile"]
        == "full_descriptive"
    )
    assert selection["selection_mode"] == "oof_scored"
    assert selection["selected_method"] != "SERRF"
    frozen = next(
        row
        for row in selection["scorecard"]["candidates"]
        if row["method"] == "SERRF"
    )
    assert not frozen["eligible"]
    assert frozen["ineligibility_reason"] == candidate["validation"]["reason"]


@pytest.mark.parametrize("qc_count", [4, 8])
def test_correction_default_scorecard_replays_production(monkeypatch, qc_count):
    """Reproduce the Correction winner and all candidate scores from the
    scorecard.
    """
    _auto_providers(monkeypatch)
    result = SignalCorrector(
        _supported_dataset(qc_count),
        implementation="r",
        base_est="Auto",
        cv_folds=3,
        serrf_r_source="author.R",
        ruv_control_features=["F0", "F1"],
    ).run_signal_correction()
    selection = result.audit.metrics["selection"]
    card = json.loads(json.dumps(selection["scorecard"], allow_nan=False))
    replay = reweight_scorecard(card)
    assert replay["winner"] == selection["selected_label"]
    expected = {
        row["method"]: row["auto_score"]
        for row in selection["candidate_results"]
    }
    for candidate in replay["candidates"]:
        if candidate["eligible"]:
            assert candidate["score"] == expected[candidate["method"]]


@pytest.mark.parametrize("second_qcs", [8, 5], ids=["8+8", "8+5"])
def test_shared_holdouts_require_support_in_both_batches(
    monkeypatch, second_qcs
):
    """Keep seven subjects per batch and vary only the second QC panel."""
    _auto_providers(monkeypatch, serrf_oof="unchanged")
    records = []
    for batch in ("B1", "B2"):
        for index in range(15):
            qc = index % 2 == 0
            if batch == "B2" and second_qcs == 5 and index in (2, 6, 10):
                continue
            order = index + (1 if batch == "B1" else 16)
            records.append(
                (f"S{order}", "QC" if qc else "Sample", batch, order)
            )
    metadata = pd.DataFrame(
        records, columns=["Sample Name", "Sample Type", "Batch", "Inject Order"]
    )
    values = pd.DataFrame(
        np.random.default_rng(23).lognormal(5, 0.15, (12, 30)),
        index=[f"F{i}" for i in range(12)],
        columns=[f"S{i}" for i in range(1, 31)],
    )
    data = (
        MetaboDatasetBuilder(metadata, values[metadata["Sample Name"]])
        .run_build()
        .data
    )
    engine = SignalCorrector(
        data,
        implementation="r",
        base_est="Auto",
        cv_folds=2,
        auto_methods=["SERRF", "QC-SVR"],
        serrf_r_source="author.R",
    )
    supported = second_qcs == 8
    if supported:
        result = engine.run_signal_correction()
    else:
        with pytest.warns(UserWarning, match="lacks original QC support"):
            result = engine.run_signal_correction()
    support = engine.config["oof_support"]
    assert support["common_evidence"] is supported
    assert support["qc_counts_by_batch"] == [8, second_qcs]
    units = len(values) * 2
    assert support["heldout_qc_gain_units_by_batch"] == {
        "B1": units,
        "B2": units if supported else 0,
    }
    manifest = pd.DataFrame(engine.config["fold_manifest"])
    assert manifest.loc[~manifest.is_qc, "fold_id"].eq(-1).all()
    for batch in ("B1", "B2"):
        panel = manifest.loc[manifest.is_qc & manifest.batch.eq(batch)]
        assert panel.sample_id.is_unique
        if supported:
            assert panel.fold_id.value_counts().to_dict() == {0: 4, 1: 4}
        else:
            assert panel.fold_id.eq(-1).all()
    selection = result.audit.metrics["selection"]
    assert selection["selection_mode"] == (
        "oof_scored" if supported else "full_fallback"
    )
    candidates = selection["candidate_results"]
    assert {item["method"] for item in candidates} == {"SERRF", "QC-SVR"}
    for item in candidates:
        validation = item["validation"]
        assert validation["effective_folds_by_batch"] == (
            [2, 2] if supported else [0, 0]
        )
        gain = item["heldout_qc_gain"]
        weights = item["score_weights"]
        assert sum(weights.values()) == pytest.approx(1)
        if supported:
            assert validation["status"] == "available"
            assert (
                gain["scored_unit_count"]
                == gain["expected_unit_count"]
                == 2 * units
            )
            assert weights["heldout_qc_gain"] > 0
            assert weights["oof_consistency"] > 0
        else:
            assert validation["status"] == "downgraded"
            assert "Full fallback" in validation["reason"]
            assert gain["status"] == "unsupported"
            assert gain["score"] is None
            assert set(weights) == {"qc_performance", "sample_structure"}
