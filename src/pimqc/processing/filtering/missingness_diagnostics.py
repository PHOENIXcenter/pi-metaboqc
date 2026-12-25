"""Compute the paired Subject test groups and per-reference diagnostics."""

from __future__ import annotations

import zlib

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from ...statistics._r_random import RRandom
from ...statistics.missingness import (
    _fit_truncated_normal,
    cucconi_test,
    truncated_ks_test,
)


SUBJECT_TEST_GROUPS = (
    "subject_complete",
    "dual_rejection",
    "dual_nonrejection",
    "ks_only",
    "cucconi_only",
    "undetermined",
)


def _adjust_bh(values):
    p = np.asarray(values, dtype=float)
    order = np.argsort(p)
    corrected = np.minimum.accumulate(
        (p[order] * len(p) / np.arange(1, len(p) + 1))[::-1]
    )[::-1]
    result = np.empty(len(p))
    result[order] = np.minimum(corrected, 1)
    return result


def _legacy_subject_diagnostics(frame, config, routes):
    """Reproduce the exploratory MetabImpute missingness workflow.

    MetabImpute receives a subject-by-feature matrix and has no QC, Blank or
    Batch layer.  ``frame`` is feature-by-sample in pi-metaboqc, so this
    profile selects Actual samples, transposes conceptually, and constructs
    the same two input-derived references: a matrix-wide normal reference for
    truncated KS and a moment/grid reference for Cucconi. Package labels
    are annotations. The separately enabled joint policy consumes paired
    test outcomes after quality checks.
    """
    sample_type = config.get("sample_type", "Sample Type")
    roles = config.get("sample_dict", {})
    actual_label = roles.get("Actual sample", "Sample")
    metadata = frame.columns.to_frame(index=False)
    if sample_type not in metadata:
        raise ValueError(
            "MetabImpute legacy diagnostics require Sample Type metadata."
        )
    subject_mask = metadata[sample_type].eq(actual_label).to_numpy()
    subject = frame.loc[:, subject_mask]
    minimum = int(config.get("missingness_diagnostic_min_observed", 8))
    sim = int(config.get("missingness_diagnostic_ks_sim", 100))
    reps = int(config.get("missingness_diagnostic_permutations", 1000))
    seed = int(config.get("global_seed", 123))
    ks_stream, cu_stream = RRandom(seed), RRandom(seed)
    # R's sd() uses sample standard deviation (ddof=1).
    subject_values = subject.to_numpy(dtype=float)
    all_values = subject_values.ravel()
    all_values = all_values[np.isfinite(all_values)]
    global_mean = float(np.mean(all_values)) if len(all_values) else np.nan
    global_sd = (
        float(np.std(all_values, ddof=1)) if len(all_values) > 1 else np.nan
    )
    sample_count = int(subject.shape[1])
    rows = []

    # MetabImpute first correlates observed feature values with missingness
    # indicators and sends only the resulting MAR/MNAR candidates to the
    # goodness-of-fit step. Reproduce that pre-screen with Pearson
    # correlations and BH-adjusted t-test p-values. This is an exploratory
    # compatibility calculation. A prescreen exclusion has no paired result.
    missing_fraction_by_feature = (
        np.mean(~np.isfinite(subject_values), axis=1)
        if sample_count
        else np.full(len(subject), np.nan)
    )
    rounded_missing = np.round(missing_fraction_by_feature, 2)
    missing_var = np.flatnonzero(rounded_missing < 0.80)
    excluded_80 = np.flatnonzero(rounded_missing >= 0.80)
    indicator = (~np.isfinite(subject_values)).astype(float)
    indicator_cols = [i for i in missing_var if np.ptp(indicator[i, :]) > 0]
    p_values = []
    pair_keys = []
    indicators = indicator[indicator_cols]
    df = max(sample_count - 2, 1)
    for feature_index in missing_var:
        x = subject_values[feature_index, :]
        observed = np.isfinite(x)
        values = x[observed]
        if len(values) < 3 or np.ptp(values) == 0 or not len(indicators):
            continue
        centered = values - values.mean()
        present = indicators[:, observed]
        sums = present.sum(axis=1)
        valid = (sums > 0) & (sums < len(values))
        # Binary indicators have centered sum of squares s*(1-s/n).
        # Compute all correlations against this feature's finite values.
        r = (present[valid] * centered).sum(axis=1) / np.sqrt(
            np.sum(centered**2) * sums[valid] * (1 - sums[valid] / len(values))
        )
        # psych::corr.p uses nrow(data) for the t reference even though
        # cor() uses pairwise-complete observations.
        with np.errstate(divide="ignore"):
            ts = np.abs(r) * np.sqrt(df / np.maximum(1.0 - r**2, 0))
        ps = 2 * student_t.sf(ts, df)
        for indicator_index, p in zip(np.asarray(indicator_cols)[valid], ps):
            if np.isfinite(p):
                p_values.append(p)
                pair_keys.append((feature_index, indicator_index))
    significant_features = set()
    if p_values:
        q_values = _adjust_bh(p_values)
        for (feature_index, indicator_index), q_value in zip(
            pair_keys, q_values
        ):
            if q_value <= 0.05:
                significant_features.update((feature_index, indicator_index))
    candidate_set = significant_features.intersection(indicator_cols)
    excluded_set = set(int(i) for i in excluded_80)

    def base(feature, test, observed, missing_fraction):
        return {
            "feature": feature,
            "batch": "all_subjects",
            "sample_type": actual_label,
            "group": None,
            "route": routes.get(feature, "unassigned"),
            "profile": "metabimpute_legacy",
            "scale": "raw",
            "n_observed": int(len(observed)),
            "n_missing": int(
                (~np.isfinite(subject.loc[feature].to_numpy(dtype=float))).sum()
            ),
            "n_nonfinite": int(
                (~np.isfinite(subject.loc[feature].to_numpy(dtype=float))).sum()
            ),
            "n_nonpositive": 0,
            "seed": None,
            "reference_source": "MetabImpute input subject matrix",
            "reference_model": None,
            "reference_mean": None,
            "reference_sd": None,
            "threshold": None,
            "reference_n": None,
            "legacy_scope": "Actual sample/Subject only; QC and Blank excluded",
            "subject_sample_count": sample_count,
            "missing_fraction": float(missing_fraction),
            "legacy_candidate": bool(
                subject.index.get_loc(feature) in candidate_set
            ),
            "legacy_pretest": (
                "no_subject_samples"
                if not sample_count
                else "MAR_MNAR_candidate"
                if subject.index.get_loc(feature) in candidate_set
                else "no_missing_subject"
                if not missing_fraction
                else "excluded_ge_0.80"
                if subject.index.get_loc(feature) in excluded_set
                else "not_selected_by_missingness_correlation"
            ),
            "legacy_correlation_method": "pearson",
            "test": test,
            "route_changed": False,
        }

    for feature_index, (feature, values) in enumerate(
        zip(subject.index, subject_values)
    ):
        observed = values[np.isfinite(values)]
        missing_fraction = missing_fraction_by_feature[feature_index]
        rounded_fraction = rounded_missing[feature_index]
        for test in ("truncated_KS", "Cucconi"):
            row = base(feature, test, observed, missing_fraction)
            row["seed"] = seed
            row["rounded_missing_fraction"] = rounded_fraction
            row["requested_replicates"] = (
                sim if test == "truncated_KS" else reps
            )
            if feature_index not in candidate_set:
                reason = {
                    "no_subject_samples": (
                        "No actual samples available for this test."
                    ),
                    "no_missing_subject": "All subject values observed.",
                    "excluded_ge_0.80": (
                        "Subject missingness reaches the legacy 80% exclusion."
                    ),
                    "not_selected_by_missingness_correlation": (
                        "No missingness-indicator correlation passed the "
                        "pre-screen."
                    ),
                }[row["legacy_pretest"]]
                row.update(
                    status="not_applicable",
                    statistic=None,
                    p_value=None,
                    q_bh=None,
                    reason=reason,
                )
                rows.append(row)
                continue
            if rounded_fraction >= 0.60:
                row.update(
                    status="insufficient_evidence",
                    statistic=None,
                    p_value=None,
                    q_bh=None,
                    reason=(
                        "MetabImpute rule: rounded missing fraction >= 0.60."
                    ),
                )
                rows.append(row)
                continue
            if len(observed) < minimum or np.ptp(observed) == 0:
                row.update(
                    status="insufficient_evidence",
                    statistic=None,
                    p_value=None,
                    q_bh=None,
                    reason="Observation count or domain unsupported.",
                )
                rows.append(row)
                continue
            try:
                if test == "truncated_KS":
                    row.update(
                        reference_model="global_input_normal",
                        reference_mean=global_mean,
                        reference_sd=global_sd,
                        threshold=float(np.min(observed)),
                    )
                    result = truncated_ks_test(
                        observed,
                        mean=global_mean,
                        sd=global_sd,
                        threshold=float(np.min(observed)),
                        seed=seed,
                        sim=sim,
                        tol=1e-4,
                        refit=True,
                        random_stream=ks_stream,
                        estimator=_fit_metabimpute_normal,
                    )
                else:
                    feat_mean = float(np.mean(observed))
                    feat_sd = float(np.std(observed, ddof=1))
                    threshold = float(np.min(observed))
                    row.update(
                        reference_model="synthetic_moment_grid",
                        reference_mean=feat_mean,
                        reference_sd=feat_sd,
                        threshold=threshold,
                        reference_n=sample_count,
                    )
                    if not np.isfinite(feat_sd) or feat_sd <= 0:
                        raise ValueError(
                            "Feature standard deviation is not positive."
                        )
                    grid = (
                        np.linspace(
                            -(feat_mean / feat_sd),
                            feat_mean / feat_sd,
                            sample_count,
                        )
                        * feat_sd
                        + feat_mean
                    )
                    reference = grid[grid >= threshold]
                    row["n_reference"] = int(len(reference))
                    result = cucconi_test(
                        values,
                        reference,
                        reps=reps,
                        seed=seed,
                        rank_missing_last=True,
                        random_stream=cu_stream,
                    )
                row.update(result.as_dict())
                row["reference_source"] = "MetabImpute input subject matrix"
            except (ValueError, RuntimeError) as exc:
                row.update(
                    status="failed",
                    statistic=None,
                    p_value=None,
                    q_bh=None,
                    reason=str(exc),
                )
            rows.append(row)

    table = pd.DataFrame(rows)
    if table.empty:
        return table
    for test in table["test"].unique():
        mask = (
            table["test"].eq(test)
            & table["status"].eq("ok")
            & table["p_value"].notna()
        )
        if mask.any():
            table.loc[mask, "q_bh"] = _adjust_bh(table.loc[mask, "p_value"])
            table.loc[mask, "interpretation"] = np.where(
                table.loc[mask, "q_bh"].astype(float) <= 0.05,
                "deviation_detected",
                "deviation_not_detected",
            )
    table["package_label"] = None
    table["package_label_source"] = "not_evaluable"
    has_subjects = table["subject_sample_count"].gt(0)
    rounded = table["rounded_missing_fraction"]
    candidate = table["legacy_candidate"]
    complete = has_subjects & rounded.eq(0)
    excluded = has_subjects & rounded.ge(0.80)
    mcar = has_subjects & ~complete & ~excluded & ~candidate
    high_missing = has_subjects & candidate & rounded.ge(0.60)
    tested = has_subjects & candidate & ~complete & table["q_bh"].notna()
    label_columns = ["package_label", "package_label_source"]
    table.loc[complete, label_columns] = ["NONE", "rounded_complete"]
    table.loc[excluded, label_columns] = ["EX", "excluded"]
    table.loc[mcar, label_columns] = ["MCAR", "prescreen"]
    table.loc[high_missing, label_columns] = ["MNAR", "high_missing_rule"]
    table.loc[tested, "package_label_source"] = "goodness_of_fit"
    table.loc[tested, "package_label"] = np.where(
        table.loc[tested, "q_bh"].le(0.05),
        "MAR",
        "MNAR",
    )
    return table


def _fit_metabimpute_normal(values, start, threshold):
    """Use finite optimizer parameters as truncgof does with optim()$par."""
    return _fit_truncated_normal(
        values,
        start,
        threshold,
        legacy_stopping=True,
    )


def subject_evidence_summary(diagnostics):
    """Pair Subject-only KS/Cucconi results after each test's own BH
    adjustment.
    """
    ks = diagnostics.loc[diagnostics["test"].eq("truncated_KS")].set_index(
        "feature"
    )
    cucconi = diagnostics.loc[diagnostics["test"].eq("Cucconi")].set_index(
        "feature"
    )
    index = ks.index.union(cucconi.index, sort=False)
    ks, cucconi = ks.reindex(index), cucconi.reindex(index)
    summary = pd.DataFrame(index=index)
    summary["Subject_Prescreen"] = ks["legacy_pretest"].combine_first(
        cucconi["legacy_pretest"]
    )
    for field in ("n_observed", "n_missing", "seed"):
        if field in diagnostics:
            summary[f"Subject_{field}"] = ks[field].combine_first(
                cucconi[field]
            )
    for name, rows in (("KS", ks), ("Cucconi", cucconi)):
        for field in (
            "status",
            "reason",
            "statistic",
            "p_value",
            "q_bh",
            "interpretation",
            "reference_model",
            "reference_mean",
            "reference_sd",
            "threshold",
            "n_reference",
            "requested_replicates",
            "completed_replicates",
            "package_label",
            "package_label_source",
        ):
            summary[f"Subject_{name}_{field}"] = rows.get(field)
    valid = (
        ks["status"].eq("ok")
        & ks["q_bh"].between(0, 1)
        & cucconi["status"].eq("ok")
        & cucconi["q_bh"].between(0, 1)
    )
    if "package_label_source" in diagnostics:
        valid &= ks["package_label_source"].eq("goodness_of_fit") & cucconi[
            "package_label_source"
        ].eq("goodness_of_fit")
    ks_reject = ks["q_bh"].le(0.05)
    cu_reject = cucconi["q_bh"].le(0.05)
    evidence = pd.Series("insufficient_evidence", index=ks.index)
    evidence.loc[summary["Subject_Prescreen"].eq("no_subject_samples")] = (
        "no_subject_samples"
    )
    evidence.loc[ks["legacy_pretest"].eq("no_missing_subject")] = (
        "no_missing_subject"
    )
    evidence.loc[
        ks["legacy_pretest"].eq("not_selected_by_missingness_correlation")
    ] = "no_detected_missingness_dependence"
    evidence.loc[valid & ks_reject & cu_reject] = "dual_reference_rejection"
    evidence.loc[valid & ~ks_reject & ~cu_reject] = (
        "dual_reference_not_rejected"
    )
    evidence.loc[valid & (ks_reject != cu_reject)] = "discordant"
    summary["Subject_Missingness_Evidence"] = evidence
    summary["Subject_Mechanism_Hypothesis"] = evidence.map(
        {
            "no_missing_subject": "not_required",
            "dual_reference_rejection": "MAR-oriented",
            "dual_reference_not_rejected": "left-censoring-compatible",
        }
    ).fillna("undetermined")
    group = pd.Series("undetermined", index=index)
    group.loc[summary["Subject_Prescreen"].eq("no_missing_subject")] = (
        "subject_complete"
    )
    group.loc[valid & ks_reject & cu_reject] = "dual_rejection"
    group.loc[valid & ~ks_reject & ~cu_reject] = "dual_nonrejection"
    group.loc[valid & ks_reject & ~cu_reject] = "ks_only"
    group.loc[valid & ~ks_reject & cu_reject] = "cucconi_only"
    summary["subject_test_group"] = pd.Categorical(
        group, categories=SUBJECT_TEST_GROUPS
    )
    return summary


def subject_test_counts(tracking: pd.DataFrame) -> pd.DataFrame:
    """Count all input features by Step 02 quality route and paired Subject
    outcome.
    """
    outcome_labels = {
        "dual_rejection": "KS and Cucconi reject",
        "ks_only": "Only KS rejects",
        "cucconi_only": "Only Cucconi rejects",
        "dual_nonrejection": "Neither rejects",
        "subject_complete": "Complete",
        "undetermined": "Undetermined",
    }
    routes = tracking["quality_route"].replace("INVALID", "Excluded")
    counts = pd.crosstab(routes, tracking["subject_test_group"]).reindex(
        index=["R-route", "S-route", "Excluded"],
        columns=list(outcome_labels),
        fill_value=0,
    )
    counts = counts.rename(columns=outcome_labels).rename_axis(
        index="Quality route", columns="Actual-sample test outcome"
    )
    counts.loc["Total"] = counts.sum()
    counts["Total"] = counts.sum(axis=1)
    return counts


def missingness_distribution_diagnostics(frame, config, routes):
    """Compare original finite observations with explicit reference models.

    References are matched by feature, batch, role and optional biological
    group. No reference is estimated from the same data by default: that
    would introduce an unvalidated censoring model. A supplied model marked
    estimated_from_input requires a separate bootstrap protocol and produces
    no inferential p/q. Independent normal parameters use fixed-parameter
    KS simulation; Cucconi requires an independent reference sample.
    """
    profile = config.get(
        "missingness_diagnostic_profile", "independent_reference"
    )
    if profile == "metabimpute_legacy":
        return _legacy_subject_diagnostics(frame, config, routes)
    if profile != "independent_reference":
        raise ValueError(f"Unknown missingness diagnostic profile: {profile}")

    sample_type = config.get("sample_type", "Sample Type")
    batch_name = config.get("batch", "Batch")
    group_name = config.get("bio_group", "Bio Group")
    roles = config.get("sample_dict", {})
    labels = {
        "QC": roles.get("QC sample", "QC"),
        "Sample": roles.get("Actual sample", "Sample"),
    }
    metadata = frame.columns.to_frame(index=False)
    if sample_type not in metadata or batch_name not in metadata:
        raise ValueError("Distribution diagnostics require Batch/Sample Type.")
    refs = config.get("missingness_diagnostic_references", [])
    minimum = int(config.get("missingness_diagnostic_min_observed", 8))
    sim = int(config.get("missingness_diagnostic_ks_sim", 100))
    reps = int(config.get("missingness_diagnostic_permutations", 1000))
    seed = int(config.get("global_seed", 123))
    rows = []
    for feature, vector in frame.iterrows():
        for batch in pd.unique(metadata[batch_name]):
            for role, label in labels.items():
                selected = (
                    (metadata[batch_name] == batch)
                    & (metadata[sample_type] == label)
                ).to_numpy()
                # Biological distributions remain separate when group
                # labels are supplied; QC is never pooled with Subjects.
                groups = (
                    [None]
                    if role == "QC" or group_name not in metadata
                    else list(pd.unique(metadata.loc[selected, group_name]))
                )
                for group in groups:
                    mask = selected.copy()
                    if group is not None:
                        mask &= (
                            metadata[group_name].isna().to_numpy()
                            if pd.isna(group)
                            else metadata[group_name].eq(group).to_numpy()
                        )
                    if not mask.any():
                        continue
                    group_id = (
                        None if group is None or pd.isna(group) else str(group)
                    )
                    matching = [
                        ref
                        for ref in refs
                        if str(ref["feature"]) == str(feature)
                        and str(ref["batch"]) == str(batch)
                        and ref["sample_type"] == role
                        and (
                            ref.get("group") is None or ref["group"] == group_id
                        )
                    ]
                    if len(matching) > 1:
                        raise ValueError("Ambiguous missingness reference key.")
                    reference = matching[0] if matching else {}
                    scale = reference.get("scale", "raw")
                    original = vector.to_numpy(dtype=float)[mask]
                    observed = original[np.isfinite(original)]
                    nonpositive = (
                        int((observed <= 0).sum()) if scale == "log2" else 0
                    )
                    if scale == "log2" and not nonpositive:
                        observed = np.log2(observed)
                    token = f"{feature}\0{batch}\0{role}\0{group_id}".encode()
                    local_seed = int(
                        np.random.SeedSequence(
                            [seed, zlib.crc32(token)]
                        ).generate_state(1)[0]
                    )
                    base = {
                        "feature": feature,
                        "batch": str(batch),
                        "sample_type": role,
                        "group": group_id,
                        "route": routes.get(feature, "unassigned"),
                        "scale": scale,
                        "n_observed": len(observed),
                        "n_missing": int(np.isnan(original).sum()),
                        "n_nonfinite": int((~np.isfinite(original)).sum()),
                        "n_nonpositive": nonpositive,
                        "seed": local_seed,
                        "reference_source": reference.get("source"),
                        "route_changed": False,
                        "profile": "independent_reference",
                    }
                    for test in ("truncated_KS", "Cucconi"):
                        row = dict(
                            base,
                            test=test,
                            status="reference_required",
                            statistic=None,
                            p_value=None,
                            q_bh=None,
                            interpretation="insufficient_evidence",
                        )
                        if (
                            len(observed) < minimum
                            or nonpositive
                            or np.ptp(observed) == 0
                        ):
                            row.update(
                                status="insufficient_evidence",
                                reason=(
                                    "Observation count or domain unsupported."
                                ),
                            )
                        elif reference.get("estimated_from_input", False):
                            row.update(
                                status="calibration_required",
                                reason=(
                                    "Same-data fitted reference requires "
                                    "calibration."
                                ),
                            )
                        else:
                            try:
                                result = None
                                if (
                                    test == "truncated_KS"
                                    and reference.get("mean") is not None
                                ):
                                    threshold = reference.get("threshold")
                                    result = truncated_ks_test(
                                        observed,
                                        mean=reference["mean"],
                                        sd=reference["sd"],
                                        seed=local_seed,
                                        threshold=(
                                            -np.inf
                                            if threshold is None
                                            else threshold
                                        ),
                                        sim=sim,
                                        tol=0,
                                        refit=False,
                                    )
                                elif test == "Cucconi" and reference.get(
                                    "values"
                                ):
                                    values = np.asarray(
                                        reference["values"], dtype=float
                                    )
                                    # References are explicitly expressed on
                                    # the declared analysis scale already.
                                    result = cucconi_test(
                                        observed,
                                        values,
                                        reps=reps,
                                        seed=local_seed,
                                    )
                                if result is not None:
                                    row.update(result.as_dict())
                                    row["reference_model"] = (
                                        "independent_normal"
                                        if test == "truncated_KS"
                                        else "independent_sample"
                                    )
                            except (ValueError, RuntimeError) as exc:
                                row.update(status="failed", reason=str(exc))
                        rows.append(row)
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    # Separate prespecified families; no pooling of tests with different nulls.
    for test in table["test"].unique():
        mask = (
            table["test"].eq(test)
            & table["status"].eq("ok")
            & table["p_value"].notna()
        )
        if mask.any():
            table.loc[mask, "q_bh"] = _adjust_bh(table.loc[mask, "p_value"])
            table.loc[mask, "interpretation"] = np.where(
                table.loc[mask, "q_bh"].astype(float) <= 0.05,
                "deviation_detected",
                "deviation_not_detected",
            )
    return table
