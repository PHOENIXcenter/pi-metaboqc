"""Tabular views of completed stages for interactive inspection."""

from collections.abc import Mapping
from html import escape
from pathlib import Path
from typing import Any

import pandas as pd

from ..processing.stage import StageResult
from ..runtime import is_jupyter
from ..statistics.sensitivity import reweight_scorecard


_COMPONENT_LABELS = {
    "qc_performance": "QC performance",
    "heldout_qc_gain": "Held-out QC gain",
    "technical_precision": "QC technical precision",
    "d_ratio": "D-ratio",
    "oof_consistency": "Full/OOF agreement",
    "sample_structure": "Study-sample structure",
    "reconstruction": "Masked reconstruction",
    "distribution": "Distribution preservation",
    "rle_alignment_change_score": "Held-out QC alignment",
    "variance_stabilization_score": "QC repeatability",
    "qc_structure_change_score": "QC compactness",
    "sample_structure_score": "Study-sample structure",
}


def score_component_label(key: str) -> str:
    """Use the same component names in the notebook, CSV and narrative
    report.
    """
    return _COMPONENT_LABELS.get(key, key)


def auto_candidate_table(
    result: StageResult, *, label_weights: bool = False
) -> pd.DataFrame:
    """Show the configured AUTO ranking, its components and unranked
    candidates.
    """
    selection = result.audit.metrics.get("selection", {})
    if selection.get("is_auto") is False:
        fields = {
            "method": selection.get("selected_method"),
            "implementation": selection.get("implementation"),
            "status": selection.get(
                "evaluation_status", selection.get("status")
            ),
            "selected": True,
        }
        return (
            pd.DataFrame([fields])
            .set_index("method")
            .dropna(axis="columns", how="all")
        )
    card = selection.get("scorecard")
    scored = {}
    weights = {}
    if card:
        baseline = reweight_scorecard(card)
        weights = baseline["effective_weights"]
        scored = {row["method"]: row for row in baseline["candidates"]}
    records = {
        row["method"]: row for row in selection.get("candidate_results", [])
    }
    for key in (
        "disabled_candidates",
        "skipped_candidates",
        "failed_candidates",
    ):
        for item in selection.get(key, []):
            records.setdefault(item["method"], item)

    rows = []
    for method in dict.fromkeys((*records, *scored)):
        record = records.get(method, {})
        score = scored.get(method, {})
        validation = record.get("validation") or {}
        rank = record.get("rank", score.get("rank"))
        total = record.get(
            "auto_score", record.get("overall_score", score.get("score"))
        )
        eligible = score.get(
            "eligible",
            record.get(
                "eligible_for_auto", validation.get("eligible_for_auto")
            ),
        )
        if eligible is None:
            eligible = pd.notna(rank) or (
                record.get("status") == "ok" and pd.notna(total)
            )
        row = {
            "method": method,
            "rank": rank,
            "selected": record.get("selected", False),
            "eligible": eligible,
            "implementation": record.get("implementation"),
            "status": record.get("status"),
            "role": record.get("benchmark_role"),
            "auto_score": total if eligible or not label_weights else None,
            **score.get("components", {}),
            "reason": (
                record.get("reason")
                or record.get("error")
                or score.get("ineligibility_reason")
                or (
                    validation.get("reason")
                    if validation.get("eligible_for_auto") is False
                    else None
                )
            ),
        }
        rows.append(row)
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    table["rank"] = table["rank"].astype("Int64")
    table = table.sort_values("rank", kind="stable").set_index("method")
    optional = ["implementation", "status", "role", "reason"]
    table = table.drop(
        columns=[key for key in optional if table[key].isna().all()]
    )
    if label_weights and card:
        # The same effective weights apply to every candidate. Keep them in
        # the column titles so the reader can see them once across the table.
        table = table.drop(
            columns=[key for key in card["components"] if key not in weights],
            errors="ignore",
        )
        table = table.rename(
            columns={
                key: f"{score_component_label(key)} ({weight:.4g})"
                for key, weight in weights.items()
            }
        )
    return table.round(4)


def export_auto_candidate_table(result: StageResult, path: Path) -> None:
    """Write the configured ranking, or clear this stage's stale AUTO table."""
    selection = result.audit.metrics.get("selection", {})
    table = (
        auto_candidate_table(result, label_weights=True)
        if selection.get("is_auto")
        else None
    )
    if table is None or table.empty:
        path.unlink(missing_ok=True)
    else:
        table.to_csv(path, encoding="utf-8-sig", na_rep="NA")


def imputation_holdout_table(result: StageResult) -> pd.DataFrame:
    """Report errors on delivered values and the number of fallback
    predictions.
    """
    rows = []
    for record in result.audit.metrics.get("selection", {}).get(
        "candidate_results", []
    ):
        domain = record.get("numerical_domain") or {}
        errors = record.get("holdout_diagnostics") or {}
        rows.append(
            {
                "method": record["method"],
                "nrmse_total": record.get("nrmse_total"),
                **{
                    key: domain.get(key)
                    for key in (
                        "target_count",
                        "native_count",
                        "fallback_count",
                        "unresolved_count",
                    )
                },
                **{
                    key: errors.get(key)
                    for key in (
                        "features_better_than_median",
                        "features_compared_with_median",
                        "worst_fold_error",
                        "worst_feature",
                        "worst_sample",
                        "worst_direction",
                    )
                },
            }
        )
    return pd.DataFrame(rows).set_index("method") if rows else pd.DataFrame()


def imputation_delivery_table(result: StageResult) -> pd.DataFrame:
    """Count decisions on original analytical gaps by QC and study-sample
    role.
    """
    routing = result.audit.metrics.get("missingness_routing", {})
    completion = routing.get("completion") or {}
    if completion:
        actions = ("primary", "fallback", "excluded_feature", "excluded_sample")
        counts = completion.get("delivery_by_role")
        if counts is None and completion.get("original_gap_count") != 0:
            entries = getattr(result.audit, "route_entries", None)
            if entries is None or not {"role", "delivery_action"}.issubset(
                entries
            ):
                return pd.DataFrame()
            counts = {
                role: rows["delivery_action"].value_counts().to_dict()
                for role, rows in entries.groupby("role")
            }
    else:
        counts = routing.get("by_role")
        if counts is None:
            return pd.DataFrame()
        actions = ("reconstruction", "left_censored", "retained_na")
    table = pd.DataFrame.from_dict(counts or {}, orient="index")
    table = (
        table.reindex(index=["QC", "Subject"], columns=actions)
        .fillna(0)
        .astype(int)
    )
    table.insert(0, "original_gaps", table.sum(axis=1))
    return table.rename(index={"Subject": "Study sample"}).rename_axis(
        "Sample role"
    )


def normalization_diagnostics_table(result: StageResult) -> pd.DataFrame:
    """Show the QC measurements underlying each candidate's alignment and
    repeatability.
    """
    records = result.audit.metrics.get("selection", {}).get(
        "candidate_results", []
    )
    if not records:
        return pd.DataFrame()
    measures = {
        "heldout_qc_rle_center_offset": "QC RLE center offset",
        "heldout_qc_rle_spread": "QC RLE spread",
        "qc_dispersion_median": "Median QC dispersion",
        "mean_variance_abs_rho": "Intensity–dispersion |ρ|",
    }
    columns = {
        f"{key}_{phase}": (label, phase)
        for key, label in measures.items()
        for phase in ("before", "after")
    }
    ranked = auto_candidate_table(result).index
    table = (
        pd.DataFrame(records)
        .set_index("method")
        .reindex(index=ranked, columns=columns)
    )
    table.columns = pd.MultiIndex.from_tuples(columns.values())
    return table.round(5)


def show_tables(*named_tables: tuple[str, pd.DataFrame | None]) -> None:
    """Display available tables with captions and horizontal scrolling in
    Jupyter.
    """
    if not is_jupyter():
        return
    from IPython.display import HTML, display

    sections = []
    for title, table in named_tables:
        if table is None or table.empty:
            continue
        body = table.to_html(
            max_rows=pd.get_option("display.max_rows"), escape=True
        )
        sections.append(
            '<section style="max-width:100%;'
            f'overflow-x:auto"><strong>{escape(title)}</strong>'
            f"{body}</section>"
        )
    if sections:
        display(HTML("".join(sections)))


def weight_sensitivity_table(analyses: Mapping[str, dict]) -> pd.DataFrame:
    """Compare configured ranks and win fractions, including unevaluable
    stages.
    """
    rows = []
    for stage, payload in analyses.items():
        if payload["status"] != "evaluated":
            rows.append(
                {
                    "stage": stage,
                    "reason": payload.get("reason", payload["status"]),
                }
            )
            continue
        for candidate in payload["analysis"]["candidate_summary"]:
            rows.append(
                {
                    "stage": stage,
                    "method": candidate["method"],
                    "configured_rank": candidate["configured_rank"],
                    "configured_score": candidate["configured_score"],
                    "win_fraction": candidate["win_fraction"],
                    "reason": candidate.get("ineligibility_reason"),
                }
            )
    table = pd.DataFrame(rows)
    if "configured_rank" in table:
        table["configured_rank"] = table["configured_rank"].astype("Int64")
        table = table.sort_values(["stage", "configured_rank"], kind="stable")
    return table.dropna(axis="columns", how="all").reset_index(drop=True)


def stage_sample_summary(
    stage_results: Mapping[str, StageResult[Any]],
) -> pd.DataFrame:
    """Count features, injections and remaining gaps at each processing
    checkpoint.
    """
    rows = []
    for stage, result in stage_results.items():
        data = result.data
        if stage == "signal_correction":
            data = next(reversed(data.values()))
        row = {
            "stage": stage,
            "features": len(data.intensity),
            "blank_injections": len(data.role_sample_ids("blank")),
        }
        for role in ("actual", "qc"):
            ids = data.role_sample_ids(role)
            row[f"{role}_injections"] = len(ids)
            row[f"{role}_gaps"] = int(
                data.intensity.loc[:, ids].isna().to_numpy().sum()
            )
        rows.append(row)
    return pd.DataFrame(rows).set_index("stage")


def workflow_summary_table(
    stage_results: Mapping[str, StageResult[Any]],
) -> pd.DataFrame:
    """Pair each delivered matrix with its recorded decision and remaining
    missingness.
    """
    counts = stage_sample_summary(stage_results)
    labels = {
        "raw_dataset": "01 Input",
        "sample_missing_value_filtering": "02 Sample missingness filter",
        "high_mv_feature_filtering": "02 Feature missingness filter",
        "signal_correction": "03 Correction",
        "low_quality_feature_filtering": "04 Quality filter",
        "missing_value_imputation": "05 Imputation",
        "normalization": "06 Normalization",
    }
    rows = []
    for stage, count in counts.iterrows():
        metrics = stage_results[stage].audit.metrics
        selection = metrics.get("selection", {})
        outcome = []
        if stage == "raw_dataset":
            batches = metrics.get("batches", {}).get("batch_count")
            if batches is not None:
                outcome.append(f"{batches} analytical batches")
        elif stage == "sample_missing_value_filtering":
            removed = metrics.get("sample_retention", {}).get("dropped_count")
            if removed is not None:
                outcome.append(f"Injections removed: {removed}")
        elif stage == "high_mv_feature_filtering":
            feature_audit = metrics.get("feature_wise", {})
            removed = feature_audit.get("feature_retention", {}).get(
                "dropped_count"
            )
            absent = feature_audit.get("batch_detection", {}).get(
                "excluded_features"
            )
            if removed is not None:
                outcome.append(f"Features removed: {removed}")
            if absent is not None:
                outcome.append(f"of which undetected in a batch: {absent}")
        elif stage == "low_quality_feature_filtering":
            breakdown = metrics.get("filtering_breakdown", {})
            for key, label in (
                ("dropped_by_blank", "Blank/QC"),
                ("dropped_by_rsd", "QC-RSD"),
            ):
                removed = breakdown.get(key, {}).get("total")
                if removed is not None:
                    outcome.append(f"Removed by {label}: {removed}")
        elif stage == "signal_correction":
            perf = metrics.get("overall_performance", {})
            before, after = (
                perf.get("median_qc_rsd_baseline"),
                perf.get("median_qc_rsd_current_full"),
            )
            if pd.notna(before) and pd.notna(after):
                outcome.append(
                    f"Median QC-RSD (Full): {before:.1%} → {after:.1%}"
                )
        elif stage == "missing_value_imputation":
            completion = (
                metrics.get("missingness_routing", {}).get("completion") or {}
            )
            delivered = completion.get("delivery_counts", {})
            for key in ("primary", "fallback"):
                if key in delivered:
                    outcome.append(
                        f"{key.capitalize()} fills: {delivered[key]}"
                    )
        elif stage == "normalization" and pd.notna(
            selection.get("selected_score")
        ):
            outcome.append(f"AUTO score: {selection['selected_score']:.4f}")
        if not outcome and metrics.get("skip_reason"):
            outcome.append(metrics["skip_reason"])

        row = {
            "Stage": labels.get(stage, stage),
            "Method": selection.get("selected_method"),
            "Outcome": " · ".join(outcome) or None,
            "Features": count.features,
            "Study / QC / Blank injections": (
                f"{count.actual_injections} / {count.qc_injections} / "
                f"{count.blank_injections}"
            ),
        }
        for role, label in (("actual", "Study missing"), ("qc", "QC missing")):
            cells = count.features * count[f"{role}_injections"]
            missing = count[f"{role}_gaps"]
            row[label] = (
                f"{missing:,} / {cells:,} ({missing / cells:.2%})"
                if cells
                else "N/A"
            )
        rows.append(row)
    return pd.DataFrame(rows).set_index("Stage").fillna("—")
