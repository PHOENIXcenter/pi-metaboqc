"""Describe the final Full correction on the original feature-by-batch
support.
"""

import numpy as np
import pandas as pd


def summarize_full_blocks(
    raw,
    corrected,
    batches,
    blank,
    eligibility,
    *,
    method,
    implementation,
    diagnostics,
    fit_scope,
):
    """Count disjoint delivery outcomes and keep model evidence independent of
    delivery.

    A returned value from a joint or opaque worker does not identify an
    independently fitted feature-by-batch model. Identity predictions count
    as delivered when the worker actually produced them.
    """
    original = raw.to_numpy(dtype=float)
    output = corrected.to_numpy(dtype=float)
    observed = np.isfinite(original) & (original > 0)
    delivered = observed & np.isfinite(output) & (output > 0)
    no_forest = {
        (row["feature"], row["batch"])
        for row in diagnostics.get("full_no_forest_blocks", [])
    }
    full_fit_records = diagnostics.get("fits", {}).get("full", [])
    native_fits = {
        (row["feature"], row["scope"])
        for row in full_fit_records
        if row.get("status") == "ok" and "feature" in row and "scope" in row
    }
    native_fits.update(
        (row["feature"], row["batch"])
        for row in diagnostics.get("selected_spans", {}).get("full", [])
    )
    # Only adapters with model-level evidence can supply this count. A
    # successful sklearn SVR/RF fit produces the baseline even if subsequent
    # centering or domain checks remove every corrected value.
    rows = []
    for batch in pd.unique(batches):
        targets = (batches == batch) & ~blank
        inputs = observed[:, targets].sum(axis=1)
        outputs = delivered[:, targets].sum(axis=1)
        support = (
            np.ones(len(raw), dtype=bool)
            if eligibility is None
            else eligibility.reindex(index=raw.index, columns=[batch])
            .iloc[:, 0]
            .fillna(False)
            .to_numpy(dtype=bool)
        )
        eligible = support & (inputs > 0)
        skipped = eligible & np.array(
            [(str(feature), str(batch)) in no_forest for feature in raw.index],
            dtype=bool,
        )
        attempted = eligible & ~skipped
        applied = attempted & (outputs > 0)
        fitted = None
        if (
            method == "SERRF"
            and "full_forest_fit_counts_by_batch" in diagnostics
        ):
            fitted = diagnostics["full_forest_fit_counts_by_batch"].get(
                str(batch)
            )
        elif (
            method == "Cubic spline correction"
            or "selected_spans" in diagnostics
        ):
            key = "global" if fit_scope == "feature_global" else str(batch)
            fitted = sum(
                bool(ok) and (str(feature), key) in native_fits
                for feature, ok in zip(raw.index, eligible)
            )
        elif method in {"QC-SVR", "QC-RFSC"} and implementation == "python":
            if (
                diagnostics.get("fit_diagnostics", {}).get(f"full/{batch}")
                is not None
            ):
                fitted = int(eligible.sum())
        elif method == "QC-RLSC":
            detail = diagnostics.get("fit_diagnostics", {}).get(
                f"full/{batch}", {}
            )
            records = detail.get(
                "features", detail.get("diagnostics", {}).get("features")
            )
            if records is not None:
                fitted = sum(
                    bool(eligible[int(r["feature_position"])])
                    and r["status"] in {"ok", "partial"}
                    for r in records
                )
        elif method == "QC-RSC" and implementation == "python":
            fitted_positions = {
                int(record["feature_position"])
                for record in full_fit_records
                if record.get("batch") == str(batch)
                and record.get("status") == "ok"
                and 0 <= int(record["feature_position"]) < len(eligible)
                and eligible[int(record["feature_position"])]
            }
            fitted = len(fitted_positions)
        rows.append(
            {
                "batch": str(batch),
                "fit_scope": fit_scope,
                "blocks": len(raw),
                "eligible_blocks": int(eligible.sum()),
                "fitted_blocks_with_native_evidence": fitted,
                "applied_blocks": int(applied.sum()),
                "partial_output_blocks": int(
                    (applied & (outputs < inputs)).sum()
                ),
                "unsupported_passthrough_blocks": int(
                    (~support & (inputs > 0)).sum()
                ),
                "no_model_blocks": int(skipped.sum()),
                "failed_output_blocks": int((attempted & (outputs == 0)).sum()),
                "no_observed_input_blocks": int((inputs == 0).sum()),
                "eligible_observed_cells": int(inputs[eligible].sum()),
                "applied_observed_cells": int(outputs[applied].sum()),
            }
        )
    eligible_cells = sum(row["eligible_observed_cells"] for row in rows)
    applied_cells = sum(row["applied_observed_cells"] for row in rows)
    applied_blocks = sum(row["applied_blocks"] for row in rows)
    status = (
        "unavailable"
        if not eligible_cells
        else (
            "failed"
            if not applied_cells
            else "partial"
            if applied_cells < eligible_cells
            else "ok"
        )
    )
    return {
        "unit": (
            "feature by acquisition batch, original positive non-Blank "
            "observations"
        ),
        "fit_scope": fit_scope,
        "by_batch": rows,
        "applied_blocks": applied_blocks,
        "status": status,
        "eligible_observed_cells": eligible_cells,
        "applied_observed_cells": applied_cells,
        "observed_coverage": applied_cells / eligible_cells
        if eligible_cells
        else None,
    }
