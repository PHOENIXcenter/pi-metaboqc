"""Complete the analytical deliverable using observed-only evidence."""

import numpy as np
import pandas as pd

from .routing import donor_blocks


def eligible_predictions(predicted, training, targets):
    """Return the targeted predictions that remain finite and positive in raw
    units.
    """
    if not predicted.index.equals(
        training.index
    ) or not predicted.columns.equals(training.columns):
        raise ValueError(
            "Imputation candidate returned different feature or sample labels."
        )
    predicted = predicted.to_numpy(dtype=float)
    observed = training.notna().to_numpy()
    if not np.array_equal(predicted[observed], training.to_numpy()[observed]):
        raise ValueError("Imputation candidate changed observations.")
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        raw = np.expm1(predicted * np.log(2.0))
    return targets & np.isfinite(raw) & (raw > 0)


def role_median(training, schema, minimum, qc_pool_column):
    """Fill from the same feature and analytical role across batches."""
    output = training.copy()
    for _, _, positions in donor_blocks(
        training.columns, schema, qc_pool_column
    ):
        original = training.iloc[:, positions]
        medians = original.median(axis=1).where(
            original.notna().sum(axis=1).ge(minimum)
        )
        output.iloc[:, positions] = original.T.fillna(medians).T
    return output


def _donor_fallback(raw, output, entries, schema, minimum, qc_pool_column):
    """Fill unresolved reconstruction gaps using a median of raw
    observations.
    """
    samples = raw.columns.get_level_values(schema.sample_id)
    for _, _, positions in donor_blocks(raw.columns, schema, qc_pool_column):
        block = raw.iloc[:, positions]
        counts = block.notna().sum(axis=1)
        medians = block.median(axis=1).where(counts.ge(minimum))
        eligible = (
            entries["sample"].isin(samples[positions])
            & entries["delivery_action"].eq("unresolved")
            & ~entries["reason"].isin(
                ["no_subject_group_observations", "no_role_observations"]
            )
            & entries["evidence_source"].eq("")
        )
        items = entries.loc[eligible]
        rows = raw.index.get_indexer(items["feature"])
        donors = medians.to_numpy()[rows]
        entries.loc[eligible, "fallback_donor_count"] = counts.to_numpy()[rows]
        valid = np.isfinite(donors) & (donors > 0)
        resolved = items.index[valid]
        cols = samples.get_indexer(items.loc[resolved, "sample"])
        # Construct the updated numeric block explicitly for pandas
        # copy-on-write.
        block_output = output.iloc[:, positions].to_numpy(copy=True)
        block_output[rows[valid], pd.Index(positions).get_indexer(cols)] = (
            donors[valid]
        )
        output.iloc[:, positions] = block_output
        entries.loc[resolved, "delivery_action"] = "fallback"
        entries.loc[resolved, "delivery_method"] = "Observed median"
        entries.loc[resolved, "delivery_reason"] = "role_observed_median"


def complete_delivery(
    raw,
    output,
    routing,
    schema,
    minimum,
    qc_pool_column,
    methods,
    primary_method,
    censoring_method,
    *,
    allow_empty=False,
):
    """Resolve every original gap as a delivered value or an audited
    exclusion.
    """
    raw = raw.astype(float)
    output = output.loc[raw.index, raw.columns].copy()
    entries = routing.entries
    samples = raw.columns.get_level_values(schema.sample_id)
    rows = raw.index.get_indexer(entries["feature"])
    cols = samples.get_indexer(entries["sample"])
    values = output.to_numpy()[rows, cols]
    filled = np.isfinite(values) & (values > 0)
    assigned = methods.to_numpy()[rows, cols]
    entries["delivery_action"] = np.where(filled, "primary", "unresolved")
    entries["delivery_method"] = np.where(filled, assigned, "")
    entries["delivery_reason"] = np.where(
        filled, entries["reason"], "no_valid_prediction"
    )
    alternate = (
        filled
        & entries["action"].eq("reconstruction")
        & (assigned != primary_method)
    )
    entries.loc[alternate, "delivery_action"] = "fallback"
    entries.loc[alternate, "delivery_reason"] = "ranked_reconstruction_backup"
    entries["fallback_donor_count"] = 0

    # A completely unsupported injection provides neither a fit target nor
    # comparable sample information. Do not remove a feature on its account.
    excluded_samples = raw.columns[raw.isna().all(axis=0)]
    dropped_ids = excluded_samples.get_level_values(schema.sample_id)
    drop_samples = entries["sample"].isin(dropped_ids)
    entries.loc[drop_samples, "delivery_action"] = "excluded_sample"
    entries.loc[drop_samples, "delivery_method"] = ""
    entries.loc[drop_samples, "delivery_reason"] = (
        "no_observed_analytical_intensities"
    )

    # Only an independently calibrated concentration bound can authorize a
    # fill when there is no comparable observation (including an absent group).
    bounds = {
        (record["feature"], record["role"], record["batch"]): record[
            "upper_bound"
        ]
        for record in routing.summary["censoring_evidence"]
        if record.get("upper_bound") is not None
    }
    unresolved_original = entries["delivery_action"].eq("unresolved") & entries[
        "origin"
    ].eq("original")
    for item in entries.loc[unresolved_original].itertuples() if bounds else ():
        bound = bounds.get((str(item.feature), item.role, str(item.batch)))
        if bound is not None and bound / 2.0 > 0:
            output.at[
                item.feature, raw.columns[samples.get_loc(item.sample)]
            ] = bound / 2.0
            entries.at[item.Index, "delivery_action"] = "fallback"
            entries.at[item.Index, "delivery_method"] = (
                "Half documented upper bound"
            )
            entries.at[item.Index, "delivery_reason"] = (
                "independent_censoring_upper_bound"
            )

    _donor_fallback(raw, output, entries, schema, minimum, qc_pool_column)

    failed = entries.loc[entries["delivery_action"].eq("unresolved")]
    excluded_features = raw.index[raw.index.isin(failed["feature"])]
    if not allow_empty and (
        len(excluded_features) == len(raw.index)
        or len(excluded_samples) == len(raw.columns)
    ):
        raise ValueError(
            "Complete imputation has no supported analytical matrix "
            f"({len(excluded_features)} of {len(raw.index)} features and "
            f"{len(excluded_samples)} of {len(raw.columns)} samples excluded)."
        )
    drop_features = entries["feature"].isin(excluded_features) & ~drop_samples
    entries.loc[drop_features, "delivery_action"] = "excluded_feature"
    entries.loc[drop_features, "delivery_method"] = ""
    entries.loc[drop_features, "delivery_reason"] = (
        "feature_has_unsupported_target"
    )
    entries["retained_in_output"] = ~(drop_features | drop_samples)
    entries["imputed_intensity"] = np.where(
        entries["retained_in_output"],
        output.to_numpy()[rows, cols],
        np.nan,
    )
    retained_rows = output.index.difference(excluded_features, sort=False)
    retained_cols = output.columns.difference(excluded_samples, sort=False)
    completed = output.loc[retained_rows, retained_cols]
    if (
        not np.isfinite(completed.to_numpy()).all()
        or completed.le(0).any().any()
    ):
        raise ValueError(
            "Complete imputation produced an invalid analytical intensity."
        )

    failed = failed.assign(
        exclusion_source=failed["reason"].where(
            ~failed["action"].eq("reconstruction"),
            "no_valid_method_or_enough_observed_donors",
        ),
    )
    reasons = failed.groupby("feature", sort=False)["exclusion_source"].agg(
        lambda values: ", ".join(pd.unique(values)),
    )
    pending_counts = failed.groupby("feature", sort=False).size()
    nonblank_types = raw.columns.get_level_values(schema.sample_type)
    subject_counts = (
        raw.loc[:, nonblank_types == schema.roles.actual].notna().sum(axis=1)
    )
    qc_counts = (
        raw.loc[:, nonblank_types == schema.roles.qc].notna().sum(axis=1)
    )
    completion = {
        "policy": "complete",
        "censoring_method": censoring_method,
        "minimum_fallback_observations": minimum,
        "excluded_features": [
            {
                "feature": feature,
                "reason": reasons.at[feature],
                "original_subject_observations": int(
                    subject_counts.at[feature]
                ),
                "original_qc_observations": int(qc_counts.at[feature]),
                "unresolved_analytical_cells": int(pending_counts.at[feature]),
            }
            for feature in excluded_features
        ],
        "excluded_samples": [
            {
                "sample": sample,
                "reason": "no_observed_analytical_intensities",
                "batch": str(column[raw.columns.names.index(schema.batch)]),
                "role": (
                    "QC"
                    if column[raw.columns.names.index(schema.sample_type)]
                    == schema.roles.qc
                    else "Subject"
                ),
            }
            for sample, column in zip(dropped_ids, excluded_samples)
        ],
        "original_gap_count": len(entries),
        "delivery_counts": {
            action: int(entries["delivery_action"].eq(action).sum())
            for action in (
                "primary",
                "fallback",
                "excluded_feature",
                "excluded_sample",
            )
        },
        "delivery_by_role": {
            role: block["delivery_action"].value_counts().to_dict()
            for role, block in entries.groupby("role", sort=False)
        },
    }
    routing.summary["completion"] = completion
    routing.summary["retained_target_na_count"] = 0
    return completed
