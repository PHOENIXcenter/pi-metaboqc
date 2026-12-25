"""Guard signed normalization and fair missing-metric AUTO evaluation."""

import numpy as np
import pandas as pd
import pytest

from pimqc.processing.normalization import DataNormalizer
from pimqc.statistics.metrics import fixed_weighted_mean_score
from tests.datasets import normalization_dataset as _dataset


@pytest.mark.parametrize("method", ["ROBUST_LOG_ONLY", "AUTO"])
def test_python_refuses_transformed_inputs_before_candidate_fit(method):
    """Reject an already logged or scaled dataset at the public entry."""
    data = _dataset()
    normalized = (
        DataNormalizer(data, norm_method="ROBUST_LOG_ONLY")
        .run_normalization()
        .data
    )
    with pytest.raises(ValueError, match="already log-transformed"):
        DataNormalizer(normalized, norm_method=method).run_normalization()
    scaled = data.with_intensity(
        data.intensity, context_updates={"is_scaled": True}
    )
    with pytest.raises(ValueError, match="already scaled"):
        DataNormalizer(scaled, norm_method=method).run_normalization()


@pytest.mark.parametrize("method", ["TIC", "QUANTILE"])
def test_empty_injection_cannot_change_reference_or_other_injections(method):
    """Preserve the fitted reference and pre-existing partial gaps."""
    data = _dataset()
    partial = data.intensity.copy()
    partial.iloc[::2, 0] = np.nan
    partial.iloc[:, 4] = np.nan
    empty_sample = partial.columns[4]
    complete_set = data.with_intensity(partial)
    supported_set = data.with_intensity(partial.drop(columns=empty_sample))
    full = (
        DataNormalizer(complete_set, norm_method=method)
        .run_normalization()
        .data.intensity
    )
    subset = (
        DataNormalizer(supported_set, norm_method=method)
        .run_normalization()
        .data.intensity
    )
    pd.testing.assert_frame_equal(
        full.drop(columns=empty_sample), subset, check_exact=True
    )
    assert full[empty_sample].isna().all()
    assert full.iloc[::2, 0].isna().all()
    data = data.with_intensity(data.intensity * np.nan)
    with pytest.raises(
        ValueError, match="no finite positive|no valid support|no observations"
    ):
        DataNormalizer(data, norm_method=method).run_normalization()


@pytest.mark.parametrize("method", ["PQN", "MDFC"])
def test_reference_records_global_median_only_when_no_qc_is_declared(method):
    """Distinguish an absent QC pool from a declared, unmeasured pool."""
    data = _dataset()
    qc_ids = data.sample_metadata.index[
        data.sample_metadata["Sample Type"].eq("QC")
    ]
    no_qc = data.with_intensity(data.intensity.drop(columns=qc_ids))
    fitted = DataNormalizer(
        no_qc, norm_method=method, n_jobs=1
    ).run_normalization()
    support = fitted.audit.selection["reference_support"]
    assert support["reference_source"] == "all_analytical_samples"
    assert support["reference_observed_samples"] == 6
    missing = data.intensity.copy()
    missing.loc[:, qc_ids] = np.nan
    with pytest.raises(ValueError, match="pooled_qc reference has no"):
        DataNormalizer(
            data.with_intensity(missing), norm_method=method
        ).run_normalization()


def test_mdfc_records_kde_median_and_insufficient_overlap_by_sample():
    """Attribute each injection to its effective scale fit or passthrough."""
    data = _dataset()
    values = data.intensity.copy()
    values.iloc[:, :3] = values.iloc[:, [0]].to_numpy()
    values.iloc[4:, 4] = np.nan
    result = DataNormalizer(
        data.with_intensity(values), norm_method="MDFC", n_jobs=1
    ).run_normalization()
    support = result.audit.selection["reference_support"]
    actions = {row["sample"]: row for row in support["sample_actions"]}
    assert support["reference_source"] == "pooled_qc"
    assert support["scaled_samples"] == 8
    assert actions[values.columns[0]]["action"] == "median_shift"
    assert actions[values.columns[3]]["action"] == "kde"
    assert actions[values.columns[4]]["action"] == "passthrough"
    assert actions[values.columns[4]]["overlapping_features"] == 4


def test_mdfc_zero_support_is_degraded_and_ineligible_for_auto(monkeypatch):
    """Retain a diagnostic explicit output and exclude unfitted AUTO MDFC."""
    data = _dataset()
    sparse = data.with_intensity(data.intensity.iloc[:9])
    explicit = DataNormalizer(
        sparse, norm_method="MDFC", n_jobs=1
    ).run_normalization()
    assert explicit.audit.selection["status"] == "degraded"
    assert not explicit.audit.metrics["strategies"]["normalization_applied"]
    monkeypatch.setattr(
        DataNormalizer, "_AUTO_CANDIDATES", ("ROBUST_LOG_ONLY", "MDFC")
    )
    auto = DataNormalizer(
        sparse, norm_method="AUTO", n_jobs=1
    ).run_normalization()
    row = next(
        rec for rec in auto.audit.candidate_results if rec["method"] == "MDFC"
    )
    assert not row["selected"] and not row["normalization_applied"]
    assert row["reference_support"]["scaled_samples"] == 0
    assert "insufficient feature overlap" in row["error"]


def test_signed_glog_is_valid_but_new_missing_output_is_not():
    """Accept signed VSN values while detecting lost observed-value coverage."""
    raw = pd.DataFrame([[10, 20, 30]])
    metadata = {"value_scale": "vsn_glog"}
    result = pd.DataFrame([[-2.0, 0, 1]])
    report = DataNormalizer._validate_candidate_domain(result, raw, metadata)
    assert report["negative_count"] == 1
    assert report["zero_count"] == 1
    assert report["observed_coverage"] == 1
    with pytest.raises(ValueError, match="nonpositive"):
        DataNormalizer._validate_candidate_domain(
            result, raw, {"value_scale": "raw_positive"}
        )
    result.iloc[0, 1] = np.nan
    with pytest.raises(ValueError, match="lost observed"):
        DataNormalizer._validate_candidate_domain(result, raw, metadata)
    assert metadata["numerical_domain"]["new_missing_count"] == 1


def test_existing_missing_values_are_not_presented_as_fitted_zeros():
    """Restore pre-existing missingness after a normalization provider call."""
    raw = pd.DataFrame([[10, np.nan, 30]])
    result = pd.DataFrame([[2, 0, 4]], dtype=float)
    DataNormalizer._validate_candidate_domain(
        result, raw, {"value_scale": "log2"}
    )
    assert np.isnan(result.iloc[0, 1])


def test_linear_failure_cannot_be_hidden_by_robust_log_floor(monkeypatch):
    """Expose invalid linear normalization before applying a log display
    floor.
    """

    def invalid_tic(df):
        output = df.copy()
        output.iloc[0, 0] = -1
        return output

    monkeypatch.setattr(
        DataNormalizer, "calc_tic_normalization", staticmethod(invalid_tic)
    )
    with pytest.raises(ValueError, match="nonpositive"):
        DataNormalizer(_dataset(), norm_method="TIC").run_normalization()


def test_missing_score_component_does_not_increase_remaining_weights():
    """Keep planned weights fixed when a normalization score is unavailable."""
    weights = DataNormalizer._AUTO_SCORE_COMPONENT_WEIGHTS
    baseline = {"method": "ROBUST_LOG_ONLY", "status": "ok"}
    baseline.update({key: 0.0 for key in weights})
    complete = {"method": "TIC", "status": "ok"}
    complete.update({key: 1.0 for key in weights})
    incomplete = {**complete, "method": "PQN"}
    incomplete["qc_structure_change_score"] = np.nan
    scored = DataNormalizer._score_normalization_candidates(
        [baseline, complete, incomplete]
    ).set_index("method")
    assert scored.loc["TIC", "auto_score"] > scored.loc["PQN", "auto_score"]
    assert scored.loc["PQN", "planned_metric_weight"] == 1
    assert scored.loc["PQN", "available_metric_weight"] == pytest.approx(0.8)


def test_technical_scores_are_invariant_to_competing_candidates():
    """Keep a method's technical scores independent of the other candidates."""

    def record(method, improvement, structure=0.90):
        return {
            "method": method,
            "status": "ok",
            "sample_structure_score": structure,
            **{
                key: improvement
                for key in DataNormalizer._AUTO_CENTERED_CHANGE_COMPONENTS
            },
        }

    baseline = record("ROBUST_LOG_ONLY", 0, 1)
    pqn = record("PQN", 0.20)
    tic = record("TIC", 0.85)
    for candidates in ([baseline, pqn], [baseline, tic, pqn]):
        results = DataNormalizer._score_normalization_candidates(
            candidates
        ).set_index("method")
        assert results.at["PQN", "rle_alignment_change_score"] == pytest.approx(
            0.6
        )
        assert results.at["ROBUST_LOG_ONLY", "auto_score"] == pytest.approx(
            0.60
        )
        assert results.at["PQN", "sample_structure_score"] == pytest.approx(
            0.90
        )
        assert results.at["PQN", "auto_score"] == pytest.approx(0.66)
        assert results.at["PQN", "sample_structure_penalty"] == pytest.approx(
            0.02
        )


def test_heldout_qc_reference_excludes_the_query_and_other_materials():
    """Exclude the query and unrelated QC materials from the reference set."""
    frame = pd.DataFrame(
        [[10, 13, 31, 1010, 1013, 1031, 9999]],
        columns=["a", "b", "c", "d", "e", "f", "subject"],
    )
    pools = [frame.columns[:3], frame.columns[3:6]]
    rle = DataNormalizer._heldout_qc_residuals(frame, pools)
    assert rle.loc[0].to_dict() == {
        "a": -12.0,
        "b": -7.5,
        "c": 19.5,
        "d": -12.0,
        "e": -7.5,
        "f": 19.5,
    }
    assert DataNormalizer._heldout_qc_residuals(
        frame, [frame.columns[:1]]
    ).empty


def test_qc_distances_share_the_input_scale_and_rms_units():
    """Measure input and output QC distances on a shared RMS scale."""
    frame = pd.DataFrame([[-1.0, 0.0, 1.0]] * 4, columns=["q1", "q2", "q3"])
    qc = frame.columns
    original = DataNormalizer._calc_qc_structure_values(
        frame, qc, reference_frame=frame
    )
    half = DataNormalizer._calc_qc_structure_values(
        frame * 0.5, qc, reference_frame=frame
    )
    for metric in (
        "qc_pairwise_distance_median",
        "qc_centroid_distance_median",
    ):
        assert original[metric] == pytest.approx(1 / 1.4826)
        assert half[metric] == pytest.approx(original[metric] * 0.5)


def test_nested_auto_component_keeps_planned_denominator():
    """A missing submetric contributes zero instead of reweighting siblings."""
    assert fixed_weighted_mean_score([(1.0, 1.0), (np.nan, 1.0)]) == 0.5
    assert np.isnan(fixed_weighted_mean_score([(np.nan, 1.0)]))


def test_lost_signed_submetric_cannot_become_neutral_improvement():
    """Do not convert a lost baseline-supported score into neutral
    improvement.
    """
    score = DataNormalizer._supported_change_score
    assert np.isnan(score([(-1, 1), (np.nan, 1)], [1, 1]))
    assert score([(-1, 1), (np.nan, 1)], [1, np.nan]) == -1


def test_auto_excludes_nonconverged_vsn_but_explicit_marks_degraded(
    monkeypatch,
):
    """Exclude unconverged VSN from selection and audit explicit degraded
    use.
    """

    def fake_vsn(df, **kwargs):
        return np.log2(df), {"vsn_converged": False}

    monkeypatch.setattr(
        DataNormalizer, "calc_vsn_normalization", staticmethod(fake_vsn)
    )
    monkeypatch.setattr(
        DataNormalizer, "_AUTO_CANDIDATES", ("ROBUST_LOG_ONLY", "VSN")
    )
    data = _dataset()
    auto = DataNormalizer(data, norm_method="Auto").run_normalization()
    candidate = next(
        row for row in auto.audit.candidate_results if row["method"] == "VSN"
    )
    assert candidate["status"] == "failed"
    assert "converge" in candidate["error"]
    assert auto.audit.selection["selected_method"] == "ROBUST_LOG_ONLY"
    explicit = DataNormalizer(data, norm_method="VSN").run_normalization()
    assert explicit.audit.selection["status"] == "degraded"
    assert explicit.data.context.extra_attrs["value_scale"] == "vsn_glog"


def test_auto_distinguishes_fit_failure_from_evaluation_failure(monkeypatch):
    """Report which operation failed without admitting unscored candidates."""

    real_evaluate = DataNormalizer.calc_auto_norm_candidate_results

    def fail_tic_evaluation(self, candidate):
        if candidate.attrs.get("norm_method") == "TIC":
            raise RuntimeError("metric-only failure")
        return real_evaluate(self, candidate)

    def fail_median_fit(df):
        raise RuntimeError("model-only failure")

    monkeypatch.setattr(
        DataNormalizer, "calc_auto_norm_candidate_results", fail_tic_evaluation
    )
    monkeypatch.setattr(
        DataNormalizer,
        "calc_median_normalization",
        staticmethod(fail_median_fit),
    )
    monkeypatch.setattr(
        DataNormalizer, "_AUTO_CANDIDATES", ("ROBUST_LOG_ONLY", "TIC", "MEDIAN")
    )
    result = DataNormalizer(_dataset(), norm_method="Auto").run_normalization()
    records = {row["method"]: row for row in result.audit.candidate_results}
    assert records["TIC"]["fit_status"] == "ok"
    assert records["TIC"]["evaluation_status"] == "failed"
    assert records["MEDIAN"]["fit_status"] == "failed"
    assert records["MEDIAN"]["evaluation_status"] == "not_run"
    assert result.audit.selection["selected_method"] == "ROBUST_LOG_ONLY"


def test_auto_excludes_complete_study_collapse_and_explicit_marks_degraded(
    monkeypatch,
):
    """Keep zero study variation from winning a technical precision score."""

    def collapse_study_samples(frame):
        result = frame.copy()
        study = frame.columns.get_level_values("Sample Type") == "Sample"
        medians = result.loc[:, study].median(axis=1).to_numpy()[:, None]
        result.loc[:, study] = np.repeat(medians, int(study.sum()), axis=1)
        return result

    monkeypatch.setattr(
        DataNormalizer,
        "calc_quantile_normalization",
        staticmethod(collapse_study_samples),
    )
    dataset = _dataset()
    auto = DataNormalizer(
        dataset,
        norm_method="Auto",
        n_jobs=1,
        auto_methods=["ROBUST_LOG_ONLY", "Quantile"],
    ).run_normalization()
    record = next(
        row
        for row in auto.audit.candidate_results
        if row["method"] == "QUANTILE"
    )
    assert record["status"] == "failed"
    assert "collapsed study-sample MAD to zero" in record["error"]
    assert auto.audit.selection["selected_method"] == "ROBUST_LOG_ONLY"
    explicit = DataNormalizer(
        dataset, norm_method="Quantile", n_jobs=1
    ).run_normalization()
    assert explicit.audit.selection["status"] == "degraded"
    dispersion = explicit.audit.selection["numerical_domain"][
        "study_dispersion"
    ]
    assert dispersion == {
        "input_variable_features": 50,
        "collapsed_features": 50,
        "complete_collapse": True,
    }


def test_study_collapse_guard_ignores_constant_inputs_and_small_support():
    """Judge supported biological variation independently of QC variation."""
    dataset = _dataset()
    engine = DataNormalizer(dataset, norm_method="Quantile", n_jobs=1)
    reference = engine._extract_ordered_target_matrix().iloc[:3].copy()
    study = reference.columns.get_level_values("Sample Type") == "Sample"
    reference.iloc[1, study] = 10.0
    reference.iloc[2, study] = np.nan
    reference.iloc[2, np.flatnonzero(study)[:2]] = [10.0, 20.0]
    output = reference.copy()
    output.iloc[0, study] = 10.0
    delivery = engine._study_dispersion_delivery(output, reference)
    assert delivery == {
        "input_variable_features": 1,
        "collapsed_features": 1,
        "complete_collapse": True,
    }
    constant = engine._study_dispersion_delivery(
        reference.iloc[1:], reference.iloc[1:]
    )
    assert constant == {
        "input_variable_features": 0,
        "collapsed_features": 0,
        "complete_collapse": False,
    }
