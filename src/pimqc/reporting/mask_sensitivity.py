"""Build readable, selectable tables from the imputation mask audit."""

import math

import pandas as pd


def mask_recovery_tables(recovery: pd.DataFrame):
    """Tabulate full-mask accuracy and show coverage if delivery is
    incomplete.
    """
    tables = []
    for (scope, strategy), group in recovery.groupby(
        ["scope", "strategy"], sort=False
    ):
        columns = []
        if "mean_seed_nrmse" in group:
            columns.append(("mean_seed_nrmse", "Mean final NRMSE", ".4f"))
        if (
            "mean_paired_gain_vs_median_pct" in group
            and group.mean_paired_gain_vs_median_pct.notna().any()
        ):
            columns.append(
                (
                    "mean_paired_gain_vs_median_pct",
                    "Error reduction vs Median (%)",
                    ".1f",
                )
            )
        columns.append(
            ("delivered_log2p1_rmse", "Pooled log2(1+x) RMSE", ".3f")
        )
        if not group.delivered_coverage.eq(1).all():
            columns.append(
                ("delivered_coverage", "Delivered / withheld", ".1%")
            )
        ratios = sorted(group.requested_fraction.unique())
        rows = []
        for method, method_group in group.groupby("method", sort=False):
            name = (
                f"{method} (control)"
                if method_group.benchmark_role.eq("control").all()
                else method
            )
            metrics = method_group.set_index("requested_fraction").reindex(
                ratios
            )
            for field, label, fmt in columns:
                rows.append(
                    {
                        "Method": name,
                        "Measure": label,
                        **{
                            f"{ratio:.3g}": format(value, fmt)
                            if pd.notna(value)
                            else "—"
                            for ratio, value in metrics[field].items()
                        },
                    }
                )
        tables.append(
            (
                f"{scope}, {strategy}. Columns give the fraction withheld.",
                pd.DataFrame(rows),
            )
        )
    return tables


def mask_sensitivity_tables(
    summary: pd.DataFrame,
) -> list[tuple[str, pd.DataFrame]]:
    """Return a caption and one table for each tested scope and masking
    strategy.
    """
    scopes = {
        "all_observed": "All eligible observations",
        "reconstruction_rows": "Reconstruction features",
    }
    strategies = {
        "random": "random mask",
        "support_aware_random": "support-aware random mask",
        "gmm_low_abundance": "low-abundance GMM mask",
    }
    tables = []
    if summary.empty:
        return tables
    for (scope, strategy), group in summary.groupby(
        ["scope", "strategy"], sort=False
    ):
        rows = []
        has_solo = group.single_candidate_seeds.gt(0).any()
        has_unscored = group.scored_seeds.lt(group.mask_seeds).any()
        for r in group.sort_values("requested_fraction").itertuples():
            paired = int(r.paired_seeds)
            lead = "—"
            if paired and pd.notna(r.mean_margin):
                lead = f"{r.mean_margin:.4f}"
                if (
                    paired >= 2
                    and pd.notna(r.margin_ci_half_width)
                    and math.isfinite(r.margin_ci_half_width)
                ):
                    lead += f" ± {r.margin_ci_half_width:.4f}"
            row = {
                "Holdout": f"{100 * r.requested_fraction:g}%",
                "Total missing": f"{r.mean_masked_input_missing_fraction:.1%}"
                if pd.notna(r.mean_masked_input_missing_fraction)
                else "—",
                "Winner (wins/pairs)": (
                    f"{r.competitive_modal_method} {r.competitive_win_count}/"
                    f"{paired}"
                )
                if paired
                else "—",
                "Runner-up (count)": r.runner_up_counts
                if pd.notna(r.runner_up_counts) and r.runner_up_counts
                else "—",
                "Score lead (95% CI)": lead,
            }
            if has_solo:
                row["One eligible"] = int(r.single_candidate_seeds)
            if has_unscored:
                row["Unscored"] = int(r.mask_seeds - r.scored_seeds)
            rows.append(row)
        native = group.input_missing_fraction.iloc[0]
        seeds = ", ".join(
            str(int(n)) for n in sorted(group.mask_seeds.unique())
        )
        caption = (
            f"{scopes.get(scope, scope)}, {strategies.get(strategy, strategy)} "
            f"({native:.2%} initially missing, {seeds} seeds per rate)"
        )
        tables.append((caption, pd.DataFrame(rows)))
    return tables
