"""Re-evaluate imputation candidates with artificial masks on Step 04 data."""

from collections import Counter
from copy import copy
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger
from scipy.stats import binomtest, t

from ...core.routes import R_ROUTE
from ..audit import ImputationAuditPayload
from .lls import training_support
from .holdout_diagnostics import DIAGNOSTIC_FIELDS, final_holdout_diagnostics
from .methods import RECOVERABLE_IMPUTATION_ERRORS
from .routing import analytical_blocks


_KEY_COLUMNS = (
    "scope",
    "strategy",
    "mask_seed",
    "model_seed",
    "requested_fraction",
)
_TABLE_NAMES = {
    "scenarios": "Scenarios",
    "candidates": "Candidates",
    "mask_allocation": "Mask_Allocation",
    "lls_support": "LLS_Support",
    "summary": "Summary",
    "recovery": "Recovery",
}
_CANDIDATE_COLUMNS = (
    *_KEY_COLUMNS,
    "method",
    "implementation",
    "status",
    "reason",
    "rank",
    "selected",
    "auto_score",
    "nrmse",
    "low_nrmse",
    "qc_nrmse",
    "subject_nrmse",
    "reconstruction_score",
    "distribution_score",
    "structure_score",
    "held_out",
    "predicted",
    "coverage",
    "log2p1_rmse",
    "log2p1_bias",
    "benchmark_role",
    "eligible_for_auto",
    "native_count",
    "fallback_count",
    "unresolved_count",
    "retained_nrmse",
    "excluded_features",
    "excluded_samples",
    "retained_features",
    "retained_samples",
    *DIAGNOSTIC_FIELDS,
)


def _target_rows(frame, targets, blocks):
    """Apply masking eligibility within blocks, retaining the full fit
    matrix.
    """
    eligible = np.zeros(frame.shape, dtype=bool)
    for positions in blocks.values():
        eligible[:, positions] = (
            targets.iloc[:, positions].any(axis=1).to_numpy()[:, None]
        )
    return frame.where(eligible)


def _lls_support(frame, mask, fit_blocks, n_neighbors=15):
    """Count iterative exposure and structurally unsupported held-out cells."""
    observed = frame.notna().to_numpy()
    held_out = mask.to_numpy()
    for role, pool, positions in fit_blocks:
        available = observed[:, positions]
        masked = held_out[:, positions]
        before = np.count_nonzero(available.all(axis=1))
        training = available & ~masked
        after = np.count_nonzero(training.all(axis=1))
        support = training_support(training, n_neighbors)
        eligible = support["eligible"][:, None] & support["available_samples"]
        if support["mode"] == "unsupported":
            eligible.fill(False)
        n_held_out = int(masked.sum())
        supported = int((masked & eligible).sum())
        yield {
            "batch": "all batches",
            "role": role,
            "qc_pool": pool,
            "lls_complete_references_before": int(before),
            "lls_complete_references_after": int(after),
            "lls_held_out": n_held_out,
            "lls_fit_mode": support["mode"],
            "lls_effective_neighbours": support["effective_k"],
            "lls_iterative_held_out": (
                supported if support["mode"] == "all_features_iterative" else 0
            ),
            "lls_structurally_unsupported_held_out": n_held_out - supported,
        }


def summarize_mask_scenarios(scenarios):
    """Summarize repeats on one matrix, retaining unscored runs in the
    counts.
    """
    rows = []
    for (scope, strategy, ratio), group in scenarios.groupby(
        ["scope", "strategy", "requested_fraction"], sort=True
    ):
        scored = group.loc[
            group.status.eq("scored") & group.selected_method.notna()
        ]
        counts = scored.selected_method.value_counts()
        wins = int(counts.max()) if len(counts) else 0
        modes = sorted(counts.index[counts.eq(wins)])
        n = len(scored)
        interval = (
            binomtest(wins, n).proportion_ci(method="wilson") if n else None
        )
        margins = scored.score_margin.dropna()
        paired = len(margins)
        competitive = scored.loc[margins.index]
        competing_wins = competitive.selected_method.value_counts()
        first_count = int(competing_wins.max()) if paired else 0
        runners = competitive.get(
            "runner_up", pd.Series(dtype=str)
        ).value_counts()
        rows.append(
            {
                "scope": scope,
                "strategy": strategy,
                "requested_fraction": ratio,
                "mask_seeds": len(group),
                "scored_seeds": n,
                "modal_method": " / ".join(modes) or None,
                "winner_count": wins,
                "win_fraction": wins / n if n else np.nan,
                "win_ci_low": interval.low if interval else np.nan,
                "win_ci_high": interval.high if interval else np.nan,
                "paired_seeds": paired,
                "mean_margin": margins.mean(),
                "competitive_seeds": paired,
                "single_candidate_seeds": n - paired,
                "competitive_win_count": first_count,
                "competitive_modal_method": " / ".join(
                    sorted(competing_wins.index[competing_wins.eq(first_count)])
                )
                or None,
                "runner_up_counts": ", ".join(
                    f"{name} {count}" for name, count in runners.items()
                ),
                "margin_ci_half_width": t.ppf(0.975, paired - 1) * margins.sem()
                if paired > 1
                else np.nan,
                "input_missing_fraction": group.input_missing_fraction.iloc[0],
                "mean_masked_input_missing_fraction": (
                    group.masked_input_missing_fraction.mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def summarize_mask_recovery(candidates, scenarios=None):
    """Pool final-matrix error over all shared holdouts, including fallback
    predictions.
    """
    keys = ["scope", "strategy", "requested_fraction", "method"]
    fields = [
        *keys,
        "benchmark_role",
        "seeds",
        "held_out",
        "native_count",
        "fallback_count",
        "unresolved_count",
        "predicted",
        "native_coverage",
        "fallback_fraction",
        "unresolved_fraction",
        "delivered_coverage",
        "mean_seed_nrmse",
        "mean_paired_gain_vs_median_pct",
        "delivered_log2p1_rmse",
    ]
    needed = set(keys) | {
        "held_out",
        "predicted",
        "native_count",
        "fallback_count",
        "unresolved_count",
        "log2p1_rmse",
    }
    if (
        candidates is None
        or candidates.empty
        or not needed.issubset(candidates)
    ):
        return pd.DataFrame(columns=fields)
    values = candidates.copy()
    if "benchmark_role" not in values:
        values["benchmark_role"] = None
    if "nrmse" not in values:
        values["nrmse"] = np.nan
    # A failed scenario may have no candidate records. Include its targets for
    # every tested method so a missing seed cannot improve pooled accuracy.
    identifiers = list(_KEY_COLUMNS)
    if set(identifiers).issubset(values):
        schedule = scenarios if scenarios is not None else values
        if set([*identifiers, "held_out"]).issubset(schedule):
            holdouts = schedule[identifiers + ["held_out"]].drop_duplicates()
            if holdouts.duplicated(identifiers).any():
                raise ValueError(
                    "Methods in one mask scenario must share a single "
                    "held-out count."
                )
            methods = values[["method", "benchmark_role"]].drop_duplicates()
            expected = holdouts.merge(methods, how="cross")
            values = expected.merge(
                values.drop(columns="benchmark_role"),
                on=[*identifiers, "method"],
                how="left",
                suffixes=("", "_candidate"),
                indicator=True,
                validate="one_to_one",
            )
            missing = values["_merge"].eq("left_only")
            if (
                values.loc[~missing, "held_out"]
                .ne(values.loc[~missing, "held_out_candidate"])
                .any()
            ):
                raise ValueError(
                    "Candidate and scenario held-out counts disagree."
                )
            values.loc[
                missing, ["predicted", "native_count", "fallback_count"]
            ] = 0
            values.loc[missing, "unresolved_count"] = values.loc[
                missing, "held_out"
            ]

    values["paired_gain_pct"] = np.nan
    values["nrmse"] = values.nrmse.where(
        values.predicted.eq(values.held_out) & values.held_out.gt(0)
    )
    if set(identifiers).issubset(values):
        baseline = values.loc[
            values.method.eq("Median"), identifiers + ["nrmse"]
        ].rename(columns={"nrmse": "median_nrmse"})
        values = values.merge(
            baseline, on=identifiers, how="left", validate="many_to_one"
        )
        values["paired_gain_pct"] = 100 * (
            1
            - values.nrmse
            / values.median_nrmse.where(values.median_nrmse.gt(0))
        )

    rows = []
    for names, group in values.groupby(keys, sort=False, observed=True):
        counts = group[
            [
                "held_out",
                "native_count",
                "fallback_count",
                "unresolved_count",
                "predicted",
            ]
        ].sum(min_count=len(group))
        total = counts.held_out
        fractions = counts / total if total > 0 else counts * np.nan
        masked = group.loc[group.held_out.gt(0)]
        complete = (
            not masked.empty
            and masked.predicted.eq(masked.held_out).all()
            and np.isfinite(masked.log2p1_rmse).all()
        )
        rows.append(
            {
                **dict(zip(keys, names)),
                **counts.to_dict(),
                "seeds": len(group),
                "benchmark_role": group["benchmark_role"].iloc[0]
                if "benchmark_role" in group
                else None,
                "native_coverage": fractions.native_count,
                "fallback_fraction": fractions.fallback_count,
                "unresolved_fraction": fractions.unresolved_count,
                "delivered_coverage": fractions.predicted,
                "mean_seed_nrmse": group.nrmse.mean()
                if np.isfinite(group.nrmse).all()
                else np.nan,
                "mean_paired_gain_vs_median_pct": (
                    group.paired_gain_pct.mean()
                    if np.isfinite(group.paired_gain_pct).all()
                    else np.nan
                ),
                "delivered_log2p1_rmse": (
                    np.sqrt(
                        np.average(
                            masked.log2p1_rmse**2, weights=masked.held_out
                        )
                    )
                    if complete
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(rows, columns=fields)


def mask_recovery_from_payload(payload):
    """Resolve full-mask accuracy for live results and older saved summaries."""
    recalculated = summarize_mask_recovery(
        payload.get("candidates"), payload.get("scenarios")
    )
    if not recalculated.empty:
        return recalculated
    cached = payload.get("recovery")
    if cached is None:
        return None
    result = cached.drop(columns="native_log2p1_rmse", errors="ignore").copy()
    for field in (
        "delivered_log2p1_rmse",
        "mean_seed_nrmse",
        "mean_paired_gain_vs_median_pct",
    ):
        if field in result:
            result.loc[~result.delivered_coverage.eq(1), field] = np.nan
    return result


def run_mask_sensitivity(processor, result):
    """Replay the AUTO scoring protocol without changing the completed stage."""
    # Estimation and ranking keep temporary state on the processor. A detached
    # work view reuses the input matrix and settings without sharing fit
    # records.
    evaluation = copy(processor)
    evaluation.config = dict(processor.config)
    evaluation._numerical_domain_records = []
    evaluation._lls_fit_records = []
    evaluation._rf_fit_records = []
    evaluation._imputation_phase = "mask_sensitivity"
    config = evaluation.config
    audit = result.require_audit(ImputationAuditPayload)
    model_seed = config["global_seed"]
    mask_seed = (
        model_seed if config["mask_seed"] is None else config["mask_seed"]
    )
    seeds = config["mask_sensitivity_seeds"] or [mask_seed]
    ratios = sorted(config["mask_sensitivity_ratios"])
    scopes = config["mask_sensitivity_scopes"]
    strategies = config["mask_sensitivity_strategies"] or [
        config["mask_strategy"]
    ]

    schema = evaluation.dataset.schema
    types = evaluation.frame.columns.get_level_values(schema.sample_type)
    fit = evaluation.frame.loc[
        :, types.isin([schema.roles.actual, schema.roles.qc])
    ]
    fit = fit.astype(float).replace(0, np.nan)
    input_total = fit.size
    input_missing = int(fit.isna().to_numpy().sum())
    targets = evaluation._cell_routing.reconstruction
    legacy = config["imputation_policy"] == "legacy_routes"
    if legacy:
        r_features = evaluation._missingness_labels().eq(R_ROUTE)
        fit = fit.loc[r_features | targets.any(axis=1)]
    elif not evaluation._complete_delivery:
        fit = fit.loc[fit.notna().any(axis=1)]
    targets = targets.loc[fit.index]
    frame = np.log1p(fit) / np.log(2.0)
    blocks = analytical_blocks(frame.columns, schema)
    fit_blocks = list(evaluation._reconstruction_blocks(frame.columns))
    eligible_frames = {
        "all_observed": frame,
        "reconstruction_rows": _target_rows(frame, targets, blocks),
    }
    present = int(fit.notna().to_numpy().sum())
    missing = fit.size - present
    scenarios, candidate_rows, support_rows, allocation = [], [], [], []
    for scope, strategy, ratio, seed in product(
        scopes, strategies, ratios, seeds
    ):
        if seed == seeds[0]:
            winners = Counter()
            failed_candidates = 0
        config.update(mask_strategy=strategy, mask_seed=seed)
        key = {
            "scope": scope,
            "strategy": strategy,
            "mask_seed": seed,
            "model_seed": model_seed,
            "requested_fraction": ratio,
        }
        mask = evaluation._plan_evaluation_mask(
            eligible_frames[scope],
            ratio,
            model_seed,
            None,
            record_cells=False,
        )
        mask_summary = evaluation._mask_summary
        masked = mask_summary["masked"]
        lls = list(
            _lls_support(frame, mask, fit_blocks, config["lls_neighbors"])
        )
        allocation.extend({**key, **row} for row in mask_summary["strata"])
        evaluation._lls_fit_records = []
        evaluation._rf_fit_records = []
        winner, status, reason, cache = None, "no_holdout", None, {}
        if masked:
            config.pop("auto_evaluation_status", None)
            evaluation._implementation_provenance = []
            evaluation._ranked_imputation_methods = []
            evaluation._evaluation_route_targets = targets
            try:
                winner, cache = evaluation._select_best_imputation_method(
                    frame,
                    frame.index,
                    frame.columns,
                    ratio,
                    model_seed,
                    evaluation_mask=mask,
                    require_eligible=False,
                )
            except RECOVERABLE_IMPUTATION_ERRORS as error:
                status, reason = "scoring_failed", str(error)
                logger.warning(
                    "Mask sensitivity scenario {} failed: {}", key, reason
                )
            else:
                status = (
                    "no_full_holdout_candidate"
                    if winner is None
                    and any(
                        item[0].get("status") == "unsupported_holdout"
                        for item in cache.values()
                    )
                    else "all_candidates_failed"
                    if winner is None
                    else config.get("auto_evaluation_status", "scored")
                )
        # Structural support is computed from the mask. Attach the actual
        # solver outcome only for blocks that LLS fitted in this scenario.
        fits = {
            (record["role"], record["qc_pool"]): record
            for record in evaluation._lls_fit_records
        }
        for row in lls:
            fit_record = fits.get((row["role"], row["qc_pool"]), {})
            support_rows.append(
                {
                    **key,
                    **row,
                    "lls_solver_mode": fit_record.get("mode"),
                    "lls_iteration_steps": fit_record.get("iteration_steps"),
                    "lls_converged": fit_record.get("converged"),
                    "lls_fit_unresolved_cells": fit_record.get(
                        "unresolved_cells"
                    ),
                }
            )
        ranking = [
            method
            for method in evaluation._ranked_imputation_methods
            if method in cache
            and np.isfinite(cache[method][0].get("Auto_Score", np.nan))
        ]
        runner_up = ranking[1] if len(ranking) > 1 else None
        subject_lls = [row for row in lls if row["role"] == "Subject"]
        subject_held_out = sum(row["lls_held_out"] for row in subject_lls)
        subject_iterative = sum(
            row["lls_iterative_held_out"] for row in subject_lls
        )
        subject_unsupported = sum(
            row["lls_structurally_unsupported_held_out"] for row in subject_lls
        )
        scenarios.append(
            {
                **key,
                "status": status,
                "reason": reason,
                "selected_method": winner,
                "runner_up": runner_up,
                "eligible_count": len(ranking),
                "score_margin": (
                    cache[ranking[0]][0]["Auto_Score"]
                    - cache[runner_up][0]["Auto_Score"]
                    if runner_up is not None
                    else np.nan
                ),
                "eligible_observed": mask_summary["observed"],
                "held_out": masked,
                "realized_fraction": mask_summary["realized_fraction"],
                "input_total": input_total,
                "input_missing": input_missing,
                "input_missing_fraction": input_missing / input_total
                if input_total
                else np.nan,
                "masked_input_missing_fraction": (
                    (input_missing + masked) / input_total
                    if input_total
                    else np.nan
                ),
                "fit_input_missing": missing,
                "fit_input_total": fit.size,
                "fit_input_missing_fraction": missing / fit.size
                if fit.size
                else np.nan,
                "lls_subject_iterative_fraction": (
                    subject_iterative / subject_held_out
                    if subject_held_out
                    else np.nan
                ),
                "lls_subject_unsupported_fraction": (
                    subject_unsupported / subject_held_out
                    if subject_held_out
                    else np.nan
                ),
            }
        )
        row, col = np.where(mask.to_numpy())
        diagnostics = final_holdout_diagnostics(
            cache,
            frame.index.take(row),
            frame.columns.get_level_values(schema.sample_id).take(col),
        )
        for method, (metrics, truth, predicted) in cache.items():
            pairs = np.isfinite(truth) & np.isfinite(predicted)
            n_predicted = int(pairs.sum())
            complete = n_predicted == masked and masked > 0
            error = predicted[pairs] - truth[pairs]
            domain = metrics.get("numerical_domain", {})
            if metrics.get("status") not in (None, "ok"):
                failed_candidates += 1
            candidate_rows.append(
                {
                    **key,
                    **diagnostics.get(method, {}),
                    "method": method,
                    "implementation": metrics.get("implementation"),
                    "benchmark_role": metrics.get("benchmark_role"),
                    "eligible_for_auto": metrics.get("eligible_for_auto"),
                    **{
                        name: domain.get(name)
                        for name in (
                            "native_count",
                            "fallback_count",
                            "unresolved_count",
                        )
                    },
                    "status": metrics.get("status", "ok"),
                    "reason": metrics.get("reason"),
                    "rank": (
                        evaluation._ranked_imputation_methods.index(method) + 1
                        if method in evaluation._ranked_imputation_methods
                        else None
                    ),
                    "selected": winner == method,
                    "auto_score": metrics.get("Auto_Score"),
                    "nrmse": metrics.get("NRMSE_Total"),
                    "low_nrmse": metrics.get("NRMSE_Low"),
                    "retained_nrmse": metrics.get("Retained_NRMSE"),
                    **{
                        name: domain.get(name)
                        for name in (
                            "excluded_features",
                            "excluded_samples",
                            "retained_features",
                            "retained_samples",
                        )
                    },
                    "qc_nrmse": metrics.get("Masked_QC_NRMSE"),
                    "subject_nrmse": metrics.get("Masked_Subject_NRMSE"),
                    "reconstruction_score": metrics.get("Reconstruction_Score"),
                    "distribution_score": metrics.get(
                        "Distribution_Preservation_Score"
                    ),
                    "structure_score": metrics.get("Sample_Structure_Score"),
                    "held_out": masked,
                    "predicted": n_predicted,
                    "coverage": n_predicted / masked,
                    "log2p1_rmse": np.sqrt(np.mean(error**2))
                    if complete
                    else np.nan,
                    "log2p1_bias": np.mean(error) if complete else np.nan,
                }
            )
        if status == "scored" and winner is not None:
            winners[winner] += 1
        if seed == seeds[-1]:
            selections = ", ".join(
                f"{name} {count}/{len(seeds)}"
                for name, count in winners.most_common()
            )
            logger.info(
                "Mask {:.0%} | {} / {} | {}/{} seeds scored | AUTO {} | "
                "{} failed or unsupported candidate evaluations",
                ratio,
                strategy,
                scope,
                sum(winners.values()),
                len(seeds),
                selections or "unscored",
                failed_candidates,
            )
    scenario_frame = pd.DataFrame(scenarios)
    candidates = pd.DataFrame(candidate_rows, columns=_CANDIDATE_COLUMNS)
    return {
        "production_label": audit.selected_label,
        "production_mask_fraction": config["sim_mask_ratio"],
        "production_mask_strategy": processor.config["mask_strategy"],
        "scenarios": scenario_frame,
        "summary": summarize_mask_scenarios(scenario_frame),
        "candidates": candidates,
        "recovery": summarize_mask_recovery(candidates, scenario_frame),
        "mask_allocation": pd.DataFrame(allocation),
        "lls_support": pd.DataFrame(support_rows),
        "artifacts": {},
    }


def export_mask_sensitivity(payload, directory: Path):
    """Export this run's sensitivity tables, clearing obsolete owned files on
    reuse.
    """
    directory = directory / "Mask_Sensitivity"
    if payload is None:
        if directory.is_dir() and not directory.is_symlink():
            for name in _TABLE_NAMES.values():
                (directory / f"Imputation_Mask_Sensitivity_{name}.csv").unlink(
                    missing_ok=True
                )
            for ext in ("pdf", "svg"):
                (directory / f"Imputation_Mask_Sensitivity.{ext}").unlink(
                    missing_ok=True
                )
        return
    directory.mkdir(parents=True, exist_ok=True)
    for key, name in _TABLE_NAMES.items():
        path = directory / f"Imputation_Mask_Sensitivity_{name}.csv"
        table = payload.get(key)
        if table is None and key == "recovery":
            table = summarize_mask_recovery(
                payload.get("candidates"), payload.get("scenarios")
            )
        table.to_csv(path, index=False)
        payload["artifacts"][key] = str(path.resolve())
