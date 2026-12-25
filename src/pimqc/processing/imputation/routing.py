"""Resolve cell-level imputation actions from original analytical observations.

Keep independent batch- and role-specific censoring evidence, biological-group
coverage, and correction provenance alongside the feature's quality route.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ...core.routes import S_ROUTE


ACTIONS = ("reconstruction", "left_censored", "retained_na")


@dataclass
class CellRouting:
    """Disjoint target masks, per-cell decisions and role-level totals."""

    reconstruction: pd.DataFrame
    left_censored: pd.DataFrame
    retained_na: pd.DataFrame
    entries: pd.DataFrame
    summary: dict


def analytical_blocks(columns, schema):
    """Group target columns for batch-specific detection and censoring
    evidence.
    """
    types = columns.get_level_values(schema.sample_type)
    roles = np.select(
        [types == schema.roles.qc, types == schema.roles.actual],
        ["QC", "Subject"],
        default="excluded",
    )
    layout = pd.DataFrame(
        {"batch": columns.get_level_values(schema.batch), "role": roles}
    )
    layout = layout[layout.role != "excluded"]
    return {
        key: np.asarray(positions)
        for key, positions in layout.groupby(
            ["batch", "role"], sort=False, observed=True
        ).groups.items()
    }


def donor_blocks(columns, schema, qc_pool_column=None):
    """Yield same-role reconstruction donors across all analytical batches."""
    types = columns.get_level_values(schema.sample_type)
    subject = np.flatnonzero(types == schema.roles.actual)
    if subject.size:
        yield "Subject", None, subject
    qc = np.flatnonzero(types == schema.roles.qc)
    if qc.size:
        if qc_pool_column is None:
            yield "QC", None, qc
        else:
            pools = columns.get_level_values(qc_pool_column)[qc]
            for pool in pools.dropna().unique():
                yield "QC", pool, qc[pools == pool]


def _subject_test_groups(metadata, evidence):
    """Read current groups and recover details from older paired-test tables."""
    groups = (
        evidence.map(
            {
                "dual_reference_rejection": "dual_rejection",
                "dual_reference_not_rejected": "dual_nonrejection",
                "no_missing_subject": "subject_complete",
                "discordant": "discordant",
            }
        )
        .astype(object)
        .fillna("undetermined")
    )
    if {"Subject_KS_q_bh", "Subject_Cucconi_q_bh"} <= set(metadata):
        ks = pd.to_numeric(metadata["Subject_KS_q_bh"], errors="coerce")
        cucconi = pd.to_numeric(
            metadata["Subject_Cucconi_q_bh"], errors="coerce"
        )
        discordant = evidence.eq("discordant")
        groups.loc[discordant & ks.le(0.05) & cucconi.gt(0.05)] = "ks_only"
        groups.loc[discordant & ks.gt(0.05) & cucconi.le(0.05)] = "cucconi_only"
    if "subject_test_group" in metadata:
        current = metadata["subject_test_group"].astype(object)
        # A canonical category is authoritative when present. Preserve the
        # diagnostic evidence fallback only for missing cells.
        return current.combine_first(groups)
    return groups


def _joint_subject_action(pattern):
    """Decide an original, supported Subject gap lacking external evidence."""
    if pattern == "dual_rejection":
        return "reconstruction", "joint_tests_dual_rejection"
    if pattern in {
        "dual_nonrejection",
        "ks_only",
        "cucconi_only",
        "discordant",
    }:
        return "retained_na", f"joint_tests_{pattern}"
    return "retained_na", "joint_tests_undetermined"


def plan_cell_routing(
    frame,
    schema,
    metadata,
    quality_routes,
    legacy_routes,
    correction,
    policy,
    evidence,
    censoring_method,
    qc_pool_column=None,
):
    """Assign one auditable action to each original or correction-induced
    gap.
    """
    if policy not in {"role_aware", "legacy_routes", "joint_tests"}:
        raise ValueError(f"Unknown imputation policy: {policy}")
    sources = {
        (record["feature"], record["role"], record["batch"]): record["source"]
        for record in evidence
    }

    observed = frame.notna().to_numpy()
    donor_counts = {}
    unsupported = np.zeros(len(frame), dtype=int)
    for _, _, positions in donor_blocks(frame.columns, schema, qc_pool_column):
        counts = observed[:, positions].sum(axis=1)
        for position in positions:
            donor_counts[position] = counts
    sample_observed = observed.any(axis=0)
    needs_sample_distribution = censoring_method.lower() in {
        "qrilc",
        "column-wise",
    }
    correction = correction.to_numpy()
    columns, features = frame.columns, frame.index
    samples = columns.get_level_values(schema.sample_id)
    is_subject = np.asarray(
        columns.get_level_values(schema.sample_type) == schema.roles.actual
    )
    group_field = schema.biological_group
    has_groups = group_field is not None and group_field in columns.names
    groups = (
        columns.get_level_values(group_field).to_numpy()
        if has_groups
        else np.full(len(columns), None)
    )
    group_support = {
        group: observed[:, is_subject & (groups == group)].sum(axis=1)
        for group in pd.unique(groups[is_subject])
        if pd.notna(group)
    }
    subject_evidence = metadata.get(
        "Subject_Missingness_Evidence",
        pd.Series("not_evaluated", index=features),
    ).fillna("not_evaluated")
    subject_groups = _subject_test_groups(metadata, subject_evidence)
    patterns = subject_groups.reindex(features).to_numpy()
    evidence_labels = subject_evidence.reindex(features).to_numpy()
    quality_labels = quality_routes.reindex(features).to_numpy()
    legacy_labels = legacy_routes.reindex(features).to_numpy()
    fields = [
        "feature",
        "sample",
        "batch",
        "role",
        "bio_group",
        "quality_route",
        "subject_evidence",
        "subject_test_group",
        "origin",
        "action",
        "reason",
        "training_count",
        "evidence_source",
        "method",
    ]
    masks = {action: np.zeros(frame.shape, dtype=bool) for action in ACTIONS}
    rows = []
    by_role = {role: dict.fromkeys(ACTIONS, 0) for role in ("QC", "Subject")}
    for (batch, role), positions in analytical_blocks(columns, schema).items():
        local = observed[:, positions]
        for row, local_col in zip(*np.where(~local)):
            col = positions[local_col]
            support = int(donor_counts.get(col, unsupported)[row])
            feature = features[row]
            pattern = patterns[row]
            group = groups[col] if role == "Subject" else None
            origin = "correction" if correction[row, col] else "original"
            source = sources.get((str(feature), role, str(batch)), "")
            action = "reconstruction"
            if policy == "legacy_routes":
                if origin == "original" and legacy_labels[row] == S_ROUTE:
                    action = "left_censored"
                reason = (
                    "legacy_feature_route"
                    if origin == "original"
                    else "correction_gap"
                )
            elif support == 0:
                action, reason = "retained_na", "no_role_observations"
            elif pd.notna(group) and group_support[group][row] == 0:
                action, reason = "retained_na", "no_subject_group_observations"
            elif origin == "correction":
                reason = "correction_gap"
            elif source and not local[row].any():
                action, reason = (
                    "retained_na",
                    "no_batch_censoring_observations",
                )
            elif (
                source
                and needs_sample_distribution
                and not sample_observed[col]
            ):
                action, reason = (
                    "retained_na",
                    "no_observations_in_target_sample",
                )
            elif source:
                action, reason = "left_censored", "documented_censoring"
            elif policy == "joint_tests" and role == "Subject":
                action, reason = _joint_subject_action(pattern)
            else:
                reason = "supported_reconstruction"
            masks[action][row, col] = True
            by_role[role][action] += 1
            rows.append(
                (
                    feature,
                    samples[col],
                    batch,
                    role,
                    group,
                    quality_labels[row],
                    evidence_labels[row],
                    pattern,
                    origin,
                    action,
                    reason,
                    support,
                    source,
                    "",
                )
            )
    entries = pd.DataFrame.from_records(rows, columns=fields)
    counts = {action: int(mask.sum()) for action, mask in masks.items()}
    summary = {
        "policy": policy,
        "counts": counts,
        "by_role": by_role,
        "quality_route_counts": quality_routes.value_counts().to_dict(),
        "reconstruction_feature_count": int(
            masks["reconstruction"].any(axis=1).sum()
        ),
        "fit_feature_count": 0,
        "masked_feature_count": 0,
        "censoring_evidence": [dict(record) for record in evidence],
        "retained_target_na_count": counts["retained_na"],
        "correction_reconstruction_count": int(
            (masks["reconstruction"] & correction).sum()
        ),
    }
    if policy == "joint_tests":
        subject_original = entries.loc[
            entries["role"].eq("Subject") & entries["origin"].eq("original")
        ]
        summary["reason_counts"] = entries["reason"].value_counts().to_dict()
        summary["subject_original_by_pattern"] = {
            pattern: block["action"].value_counts().to_dict()
            for pattern, block in subject_original.groupby("subject_test_group")
        }
    return CellRouting(
        **{
            k: pd.DataFrame(v, index=features, columns=columns)
            for k, v in masks.items()
        },
        entries=entries,
        summary=summary,
    )
