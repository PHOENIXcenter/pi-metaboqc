"""Cell-level QC/Subject routing uses pre-imputation support and provenance."""

import numpy as np
import pandas as pd
import pytest

from pimqc.core import MetaboDataset
from pimqc.processing.imputation import MissingValueImputer
from pimqc.processing.imputation.masking import plan_reconstruction_mask
from pimqc.serialization import read_audit_payload, write_audit_payload
from tests.imputation_fixtures import role_aware_design as _design


def test_routes_match_role_batch_and_original_provenance(tmp_path):
    """Resolved cells obey local coverage, independent evidence and correction
    origin.
    """
    raw, meta, features = _design()
    raw.loc["F", ["aa", "ab", "ba", "qa"]] = np.nan
    # F has no A samples in batch one, but an observed A in batch two.
    raw.loc["G", ["ba", "bb", "bb2"]] = np.nan  # whole biological group
    raw.loc["H", ["qa", "qb"]] = np.nan  # whole QC stratum
    raw.loc["I", "qa"] = 0
    raw.loc["J", "aa2"] = np.nan  # different batch than the evidence
    data = MetaboDataset.from_tables(raw, meta, features)
    evidence = [
        {
            "feature": feat,
            "role": role,
            "batch": "one",
            "source": "dilution_series",
        }
        for feat, role in [
            ("F", "Subject"),
            ("H", "QC"),
            ("I", "QC"),
            ("J", "Subject"),
        ]
    ]
    result = MissingValueImputer(
        data,
        r_route_method="Median",
        s_route_method="Row-wise",
        censoring_evidence=evidence,
        completion_policy="retain",
    ).transform_imputation()
    audit = result.audit
    actions = audit.route_entries.set_index(["feature", "sample"])

    def take(feature, sample):
        return actions.loc[(feature, sample)]

    assert take("F", "aa").action == "left_censored"
    assert (
        take("F", "ab").action == "reconstruction"
        and take("F", "ab").origin == "correction"
    )
    assert (
        take("F", "qa").action == "reconstruction"
        and take("F", "qa").quality_route == "S-route"
    )
    assert take("F", "qa").subject_evidence == "discordant"
    assert take("F", "aa").training_count == 3
    assert result.data.intensity.loc["F", "aa"] == pytest.approx(
        raw.loc["F", "bb"] / 2
    )
    assert result.data.intensity.loc["F", "ab"] == pytest.approx(
        raw.loc["F", ["bb", "aa2", "bb2"]].median()
    )
    qc_donors = raw.loc["F", ["qb", "q2"]]
    assert result.data.intensity.loc["F", "qa"] == pytest.approx(
        np.exp2(np.log2(qc_donors + 1).median()) - 1
    )
    assert take("I", "qa").action == "left_censored"
    assert take("J", "aa2").action == "reconstruction"
    assert actions.loc["G", "reason"].eq("no_subject_group_observations").all()
    assert (
        actions.loc["H", "reason"].eq("no_batch_censoring_observations").all()
    )
    assert result.data.intensity.loc["G", ["ba", "bb", "bb2"]].isna().all()
    assert result.data.intensity.loc["H", ["qa", "qb"]].isna().all()
    pd.testing.assert_series_equal(raw["blank"], result.data.intensity["blank"])
    metrics = audit.metrics["missingness_routing"]
    assert metrics["by_role"] == {
        "QC": {"reconstruction": 1, "left_censored": 1, "retained_na": 2},
        "Subject": {"reconstruction": 2, "left_censored": 2, "retained_na": 3},
    }
    assert metrics["retained_target_na_count"] == 5
    assert (
        metrics["reconstruction_feature_count"]
        == audit.r_route_feature_count
        == 2
    )
    assert metrics["fit_feature_count"] == len(raw.index)
    held_out = audit.mask_entries.loc[audit.mask_entries.status.eq("held_out")]
    assert metrics["masked_feature_count"] == held_out.feature.nunique()
    assert audit.metrics["selection"]["route"] == "reconstruction"
    assert audit.metrics["feature_distribution"]["s_route_count"] == 3
    assert audit.metrics["imputation_status"] == "Partial"
    restored = read_audit_payload(
        write_audit_payload(audit, tmp_path / "audit")
    )
    pd.testing.assert_frame_equal(restored.route_entries, audit.route_entries)


def test_complete_and_entirely_unobservable_have_action_tables():
    """Complete data skip filling and unsupported gaps retain an audited NA."""
    raw, meta, features = _design()
    data = MetaboDataset.from_tables(raw, meta, features)
    skipped = MissingValueImputer(data).transform_imputation()
    assert skipped.audit.route_entries.empty
    assert skipped.audit.metrics["feature_distribution"]["r_route_count"] == 3
    assert skipped.audit.metrics["feature_distribution"]["s_route_count"] == 3
    assert (
        skipped.audit.metrics["missingness_routing"]["fit_feature_count"] == 0
    )
    assert (
        skipped.audit.metrics["missingness_routing"]["masked_feature_count"]
        == 0
    )
    assert "action" in skipped.audit.route_entries.columns
    assert skipped.audit.metrics["missingness_routing"][
        "counts"
    ] == dict.fromkeys(("reconstruction", "left_censored", "retained_na"), 0)
    pd.testing.assert_series_equal(
        skipped.data.feature_metadata.quality_route, features.quality_route
    )
    raw.loc["F", ["qa", "qb", "q2"]] = np.nan
    partial = MissingValueImputer(
        MetaboDataset.from_tables(raw, meta, features),
        completion_policy="retain",
    ).transform_imputation()
    assert partial.audit.selected_method == "Not required"
    assert partial.audit.metric_values["imputation_status"] == "Partial"
    assert partial.audit.route_entries.action.eq("retained_na").all()
    assert partial.audit.mar_feature_count == 0


def test_role_aware_auto_ranks_all_configured_candidates():
    """Low-tail estimates compete on the same held-out cells as other
    methods.
    """
    raw, meta, features = _design()
    raw.loc["G", "ab"] = np.nan
    data = MetaboDataset.from_tables(raw, meta, features)
    assert "RF" not in MissingValueImputer(data).config["auto_methods"]
    assert (
        "RF"
        in MissingValueImputer(data, auto_methods=["RF"]).config["auto_methods"]
    )
    result = MissingValueImputer(
        data,
        sim_mask_ratio=0.25,
        auto_methods=["KNN", "Median", "LLS", "BPCA", "MinProb", "QRILC"],
    ).transform_imputation()
    assert set(result.audit.candidate_results) == {
        "KNN",
        "LLS",
        "BPCA",
        "Median",
        "MinProb",
        "QRILC",
    }
    for method in ("MinProb", "QRILC"):
        row = result.audit.metrics["selection"]["candidate_results"]
        record = next(item for item in row if item["method"] == method)
        assert record["status"] in {"ok", "unsupported_holdout"}
        assert record["benchmark_role"] == "production"
        assert record["eligible_for_auto"]
        common = record["numerical_domain"]
        assert common["target_count"] > 0
        assert common["target_count"] == sum(
            common[k]
            for k in ("native_count", "fallback_count", "unresolved_count")
        )


@pytest.mark.parametrize("method", ["MinProb", "QRILC"])
def test_role_aware_can_deliver_a_lower_tail_winner_and_replay_it(method):
    """Replay the selected lower-tail method on the original missing cells."""
    raw, meta, features = _design()
    # Keep the simulated left tail inside the positive measurement domain.
    raw.loc[:, raw.columns != "blank"] += 10000
    raw.loc["G", "ab"] = np.nan
    data = MetaboDataset.from_tables(raw, meta, features)
    result = MissingValueImputer(
        data, auto_methods=[method], sim_mask_ratio=0.25
    ).transform_imputation()
    assert result.audit.selected_method == method
    assert np.isfinite(result.data.intensity.loc["G", "ab"])
    fixed = MissingValueImputer(
        data, r_route_method=method, sim_mask_ratio=0.25
    ).transform_imputation()
    pd.testing.assert_frame_equal(result.data.intensity, fixed.data.intensity)


def test_entirely_unobserved_feature_cannot_contribute_training_rows():
    """Count only observed model inputs when another feature needs
    reconstruction.
    """
    raw, meta, features = _design()
    raw.loc["F", raw.columns != "blank"] = np.nan
    raw.loc["G", "ab"] = np.nan
    result = MissingValueImputer(
        MetaboDataset.from_tables(raw, meta, features),
        r_route_method="Median",
        completion_policy="retain",
    ).transform_imputation()
    counts = result.audit.metrics["missingness_routing"]
    assert counts["reconstruction_feature_count"] == 1
    assert counts["fit_feature_count"] == 5
    assert counts["retained_target_na_count"] == 9


@pytest.mark.parametrize(
    ("method", "expected"),
    [("Row-wise", 40.0), ("Column-wise", 10.0), ("Global", 1.0)],
)
def test_configured_censoring_methods_use_distinct_minima(method, expected):
    """Use feature, sample and block minima for the three configured LOD
    methods.
    """
    raw = pd.DataFrame([[np.nan, 80.0, 100.0], [20.0, 2.0, 70.0]])
    predicted = MissingValueImputer.impute_by_constant(
        np.log2(1 + raw), fraction=0.5, imp_mode=method
    )
    assert np.exp2(predicted.iloc[0, 0]) - 1 == pytest.approx(expected)


@pytest.mark.parametrize("method", ["QRILC", "Column-wise"])
def test_samplewise_censoring_retains_target_without_sample_observations(
    method,
):
    """Censoring evidence alone cannot estimate an unsupported sample
    distribution.
    """
    raw, meta, features = _design()
    raw.loc[:, "qa"] = np.nan
    data = MetaboDataset.from_tables(raw, meta, features)
    evidence = [
        {
            "feature": "G",
            "role": "QC",
            "batch": "one",
            "source": "dilution series",
        }
    ]
    result = MissingValueImputer(
        data,
        r_route_method="Median",
        s_route_method=method,
        censoring_evidence=evidence,
        completion_policy="retain",
    ).transform_imputation()
    entries = result.audit.route_entries.set_index(["feature", "sample"])
    assert (
        entries.at[("G", "qa"), "reason"] == "no_observations_in_target_sample"
    )
    assert pd.isna(result.data.intensity.at["G", "qa"])
    assert (
        result.audit.metrics["missingness_routing"]["counts"]["left_censored"]
        == 0
    )


@pytest.mark.parametrize("strategy", ["random", "gmm_low_abundance"])
def test_mask_reserves_training_within_subject_group(strategy):
    """Both mask strategies preserve observations for every populated Subject
    group.
    """
    values, meta, _ = _design()
    mask, audit = plan_reconstruction_mask(
        values,
        meta.Batch,
        meta["Sample Type"].replace({"Sample": "Subject"}),
        0.9,
        4,
        strategy,
        subject_groups=meta["Bio Group"],
    )
    for _, samples in meta.loc[meta["Sample Type"].eq("Sample")].groupby(
        ["Batch", "Bio Group"]
    ):
        assert (~mask[samples.index]).any(axis=1).all()
    assert audit["masked"] and not mask.blank.any()


def test_legacy_routes_share_role_median_across_scoring_policies():
    """A QC gap uses corrected QC donors across batches under each delivery
    policy.
    """
    values, meta, _ = _design()
    values.loc["F", ["qa", "qb", "q2"]] = [np.nan, 10.0, 1000.0]
    labels = pd.DataFrame({"imputation_route": "R-route"}, index=values.index)
    data = MetaboDataset.from_tables(values, meta, labels)
    for evaluation in ("complete", "retain"):
        for delivery in ("auto", "retain"):
            result = MissingValueImputer(
                data,
                imputation_policy="legacy_routes",
                mar_method="Median",
                completion_policy=delivery,
                candidate_completion_policy=evaluation,
            ).transform_imputation()
            assert result.data.intensity.at["F", "qa"] == pytest.approx(
                np.sqrt(11.0 * 1001.0) - 1.0
            )
            selection = result.audit.metrics["selection"]
            assert selection["candidate_completion_policy"] == evaluation
            assert selection["delivery_policy"] == "retain"
