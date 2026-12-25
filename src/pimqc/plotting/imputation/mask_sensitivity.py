"""Display final-matrix accuracy on shared artificial holdouts, including
controls.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

from ..theme import plot_style
from ...processing.imputation.sensitivity import mask_recovery_from_payload


_SCOPE_LABELS = {
    "all_observed": "All eligible observations",
    "reconstruction_rows": "Reconstruction features",
}
_STRATEGY_LABELS = {
    "random": "Random",
    "support_aware_random": "Support-aware random",
    "gmm_low_abundance": "Low-abundance GMM",
}
_KEYS = ["scope", "strategy", "requested_fraction"]
_DARK = "#244762"
_FREQUENCY = LinearSegmentedColormap.from_list(
    "mask_rank_frequency",
    ["#f2f3f4", "#94bdd6", _DARK],
)


def _plot_frequencies(ax, groups, methods, column, title, paired):
    counts = np.asarray(
        [
            groups.get_group(key)[column]
            .value_counts()
            .reindex(methods, fill_value=0)
            .to_numpy()
            if key in groups.groups
            else np.zeros(len(methods), dtype=int)
            for key in paired.index
        ]
    )
    denominator = paired.to_numpy()[:, None]
    fractions = np.divide(
        counts,
        denominator,
        out=np.full(counts.shape, np.nan),
        where=denominator > 0,
    )
    ax.pcolormesh(
        np.arange(len(methods) + 1) - 0.5,
        np.arange(len(paired) + 1) - 0.5,
        fractions,
        cmap=_FREQUENCY,
        vmin=0,
        vmax=1,
        edgecolors="white",
    )
    for row, pairs in enumerate(paired):
        for col, count in enumerate(counts[row]):
            label = f"{count}/{pairs}" if pairs else "—"
            ax.text(
                col,
                row,
                label,
                ha="center",
                va="center",
                fontsize=9,
                color="white" if fractions[row, col] >= 0.7 else "#152d40",
            )
    ax.set_title(title, loc="left", weight="bold", fontsize=10, pad=24)
    ax.set_xticks(range(len(methods)), methods, fontsize=8)
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0, pad=4)
    ax.tick_params(axis="y", left=False, labelleft=False)


def _plot_leads(ax, data):
    for index, row in enumerate(data.itertuples()):
        if row.paired_seeds:
            interval = row.margin_ci_half_width
            has_interval = interval is not None and np.isfinite(interval)
            ax.errorbar(
                row.mean_margin,
                index,
                xerr=interval if has_interval else None,
                fmt="o",
                color=_DARK,
                markersize=4,
                capsize=3,
                linewidth=1.3,
                zorder=3,
            )
        else:
            ax.text(
                0.5,
                index,
                "—",
                transform=ax.get_yaxis_transform(),
                ha="center",
                va="center",
                color=_DARK,
            )
    ax.axvline(0, color="#6c7379", linewidth=0.8, linestyle="--")
    ax.set_title(
        "Paired score lead", loc="left", weight="bold", fontsize=10, pad=24
    )
    ax.set_xlabel("Mean AUTO score difference (95% CI)", fontsize=9)
    ax.grid(axis="x", color="#d1d4d5", linewidth=0.6)
    ax.tick_params(axis="y", left=False, labelleft=False)
    ax.tick_params(axis="x", labelsize=8)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    left, right = ax.get_xlim()
    if data.paired_seeds.any():
        ax.set_xlim(min(0, left), right)
    else:
        ax.set_xticks([])


def _plot_legacy_ranks(payload):
    """Render older summaries that contain no source-resolved candidate
    counts.
    """
    summary = payload["summary"]
    if summary.empty:
        fig, ax = plt.subplots(figsize=(7.4, 2.5), layout="constrained")
        ax.text(
            0.5, 0.5, "No mask-sensitivity scenarios", ha="center", va="center"
        )
        ax.axis("off")
        return fig

    scenarios = payload["scenarios"]
    paired = scenarios.loc[
        scenarios.status.eq("scored")
        & scenarios.selected_method.notna()
        & scenarios.score_margin.notna()
    ]
    grouped = paired.groupby(_KEYS)
    candidates = payload.get("candidates")
    has_candidate_roles = (
        candidates is not None and "benchmark_role" in candidates
    )
    production = (
        candidates.loc[candidates.benchmark_role.eq("production")].set_index(
            _KEYS
        )
        if has_candidate_roles
        else None
    )
    groups = list(summary.groupby(_KEYS[:2], sort=False))
    heights = [1.25 + 0.36 * len(frame) for _, frame in groups]
    fig = plt.figure(figsize=(10, sum(heights)), layout="constrained")
    for subfig, ((scope, strategy), data) in zip(
        fig.subfigures(
            len(groups),
            1,
            squeeze=False,
            height_ratios=heights,
        ).ravel(),
        groups,
    ):
        data = data.sort_values("requested_fraction").set_index(_KEYS)
        pairs = grouped.size().reindex(data.index, fill_value=0)
        methods = (
            []
            if production is None
            else production.loc[production.index.isin(data.index), "method"]
            .dropna()
            .unique()
            .tolist()
        )
        if not methods:
            ranked = paired.set_index(_KEYS)
            ranked = ranked.loc[ranked.index.isin(data.index)]
            methods = set(ranked.selected_method.dropna()) | set(
                ranked.runner_up.dropna()
            )
        methods = sorted(methods) or ["—"]
        widths = [
            2.6,
            max(1, 0.65 * len(methods)),
            max(1, 0.65 * len(methods)),
            2.7,
        ]
        metadata, wins, runners, leads = subfig.subplots(
            1, 4, sharey=True, width_ratios=widths
        )
        design = (
            f"{_STRATEGY_LABELS.get(strategy, strategy)} mask · "
            f"{_SCOPE_LABELS.get(scope, scope)}"
        )
        native = data.input_missing_fraction.iloc[0]
        seeds = ", ".join(map(str, sorted(data.mask_seeds.unique())))
        subfig.suptitle(
            f"{design} · Input MV {native:.2%} · {seeds} seeds per holdout",
            fontsize=10,
            color=_DARK,
            weight="bold",
        )
        metadata.set_xlim(-0.5, 4.5)
        metadata.set_ylim(len(data) - 0.5, -0.5)
        metadata.set_title(
            "Missingness and seed counts",
            loc="left",
            weight="bold",
            fontsize=10,
            pad=24,
        )
        headers = ["Holdout", "Total MV", "Pairs", "Solo", "Unscored"]
        for col, header in enumerate(headers):
            metadata.text(
                col,
                1.025,
                header,
                transform=metadata.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=8,
            )
        for index, row in enumerate(data.reset_index().itertuples()):
            metadata.axhspan(
                index - 0.5,
                index + 0.5,
                color="#f2f3f4" if index % 2 == 0 else "white",
            )
            values = (
                f"{100 * row.requested_fraction:g}%",
                f"{row.mean_masked_input_missing_fraction:.1%}",
                row.paired_seeds,
                row.single_candidate_seeds,
                row.mask_seeds - row.scored_seeds,
            )
            for col, value in enumerate(values):
                label = "—" if value == "nan%" else str(value)
                metadata.text(
                    col,
                    index,
                    label,
                    ha="center",
                    va="center",
                    fontsize=9,
                    color=_DARK,
                )
        metadata.set_axis_off()
        _plot_frequencies(
            wins, grouped, methods, "selected_method", "Wins", pairs
        )
        _plot_frequencies(
            runners, grouped, methods, "runner_up", "Runner-up", pairs
        )
        _plot_leads(leads, data)
        for ax in (wins, runners, leads):
            for spine in ax.spines.values():
                spine.set_visible(False)
    return fig


def _recovery_panel(ax, matrix, title, field):
    values = matrix.to_numpy(dtype=float)
    finite = values[np.isfinite(values)]
    coverage = field == "delivered_coverage"
    gains = field == "mean_paired_gain_vs_median_pct"
    limit = (
        1.0 if coverage or not finite.size else max(float(finite.max()), 1e-9)
    )
    # Positive gains are improvements. Negative gains use the light background
    # and their explicit sign rather than stretching the scale for all methods.
    ax.pcolormesh(
        np.ma.masked_invalid(values),
        cmap=_FREQUENCY,
        vmin=0,
        vmax=limit,
        edgecolors="white",
        linewidth=1,
    )
    for (row, column), value in np.ndenumerate(values):
        if not np.isfinite(value):
            label = "—"
        elif gains:
            label = f"{value:+.1f}%" if value else "0.0%"
        elif not coverage:
            label = f"{value:.4f}"
        elif 0 < value < 0.001:
            label = "<0.1%"
        elif 0.999 < value < 1:
            label = ">99.9%"
        else:
            label = format(100 * value, ".1f").rstrip("0").rstrip(".") + "%"
        ax.text(
            column + 0.5,
            row + 0.5,
            label,
            ha="center",
            va="center",
            fontsize=8,
            color="white" if value / limit >= 0.7 else "#152d40",
        )
    ax.set_title(title, loc="left", weight="bold", fontsize=10, pad=8)
    ax.set_xticks(
        np.arange(matrix.shape[1]) + 0.5,
        [f"{x:g}%" for x in 100 * matrix.columns],
    )
    ax.set_xlabel("Measured cells withheld", fontsize=8)
    ax.set_yticks(np.arange(matrix.shape[0]) + 0.5, matrix.index)
    ax.set_ylim(matrix.shape[0], 0)
    ax.tick_params(length=0, labelsize=8)
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_mask_sensitivity(payload):
    """Plot production NRMSE across mask seeds and paired improvements over
    Median.
    """
    recovery = mask_recovery_from_payload(payload)
    if recovery is None:
        return _plot_legacy_ranks(payload)
    groups = list(payload["summary"].groupby(["scope", "strategy"], sort=False))
    if recovery.empty or not groups:
        fig, ax = plt.subplots(figsize=(7, 2), layout="constrained")
        ax.text(
            0.5, 0.5, "No evaluated holdout cells", ha="center", va="center"
        )
        ax.axis("off")
        return fig
    widths = max(len(summary) for _, summary in groups)
    heights = [1.55 + 0.38 * recovery.method.nunique()] * len(groups)
    fig = plt.figure(
        figsize=(max(8.5, 2.5 + widths * 1.4), sum(heights)),
        layout="constrained",
    )
    for subfig, ((scope, strategy), summary) in zip(
        fig.subfigures(
            len(groups), 1, squeeze=False, height_ratios=heights
        ).ravel(),
        groups,
    ):
        design = recovery.loc[
            recovery.scope.eq(scope) & recovery.strategy.eq(strategy)
        ].copy()
        title = (
            f"{_STRATEGY_LABELS.get(strategy, strategy)} mask · "
            f"{_SCOPE_LABELS.get(scope, scope)}"
        )
        input_mv = summary.input_missing_fraction.iloc[0]
        seeds = ", ".join(
            str(int(n)) for n in sorted(summary.mask_seeds.unique())
        )
        header = (
            f"{title} · Input missing {input_mv:.2%} · {seeds} seeds per rate"
        )
        if design.empty:
            subfig.suptitle(header, fontsize=10, color=_DARK, weight="bold")
            ax = subfig.subplots()
            ax.text(
                0.5, 0.5, "No evaluated holdout cells", ha="center", va="center"
            )
            ax.axis("off")
            continue
        controls = design.benchmark_role.eq("control")
        design.loc[controls, "method"] = (
            design.loc[controls, "method"] + " (control)"
        )
        methods = design.method.drop_duplicates()
        fractions = sorted(summary.requested_fraction.unique())
        panels = [("mean_seed_nrmse", "Mean final NRMSE · lower is better")]
        if (
            "mean_paired_gain_vs_median_pct" in design
            and design.mean_paired_gain_vs_median_pct.notna().any()
        ):
            panels.append(
                (
                    "mean_paired_gain_vs_median_pct",
                    "Error reduction vs Median · higher is better",
                )
            )
        if "mean_seed_nrmse" not in design:
            design["mean_seed_nrmse"] = np.nan
        if design.delivered_coverage.eq(1).all():
            note = (
                "All held-out measurements delivered. Each seed uses its "
                "shared log2(1 + intensity) truth range."
            )
        else:
            panels.append(("delivered_coverage", "Delivered / withheld"))
            note = (
                "NRMSE includes fallback and requires a score on every "
                "shared mask. A dash means unavailable."
            )
        subfig.suptitle(
            f"{header}\n{note}", fontsize=10, color=_DARK, weight="bold"
        )
        axes = subfig.subplots(
            1, len(panels), squeeze=False, sharey=True
        ).ravel()
        for ax, (field, heading) in zip(axes, panels):
            matrix = design.pivot(
                index="method", columns="requested_fraction", values=field
            )
            _recovery_panel(
                ax,
                matrix.reindex(index=methods, columns=fractions),
                heading,
                field,
            )
    return fig


def save_mask_sensitivity(payload, output_dir):
    """Save the same figure the package report and tutorial display."""
    stem = Path(output_dir) / "Mask_Sensitivity" / "Imputation_Mask_Sensitivity"
    stem.parent.mkdir(parents=True, exist_ok=True)
    with plot_style(["DejaVu Sans"]):
        figure = plot_mask_sensitivity(payload)
        try:
            for suffix in ("svg", "pdf"):
                path = stem.with_suffix(f".{suffix}")
                figure.savefig(path)
                payload["artifacts"][f"dashboard_{suffix}"] = str(
                    path.resolve()
                )
        finally:
            plt.close(figure)
