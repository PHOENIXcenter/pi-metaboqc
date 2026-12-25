"""Measure agreement between Full and held-out correction for each feature.

The input QC and Subject observations define the eligible feature set used
to compare methods and report coverage alongside the two dispersion metrics.
"""

import numpy as np
import pandas as pd

from ...statistics.dispersion import stable_cv, stable_d_ratio
from .qc_validation import build_feature_batch_evaluation_support


def featurewise_heldout_qc_gain(
    original,
    held_out,
    expected,
    batches,
    qc,
    fold_ids,
    *,
    min_qc=3,
    seed=0,
    n_bootstrap=1000,
):
    """Score correction of QC observations excluded from each fold's fit.

    Input support is fixed before candidate evaluation. Each feature-Batch-fold
    is scored independently because fold-specific correction models may use
    different scale anchors. A supported unit with a missing/invalid candidate
    prediction receives zero gain. Raw units whose QC-RSD is already zero do
    not define an improvement opportunity and are omitted from the denominator.
    Confidence limits use a feature-cluster bootstrap over equally weighted
    feature summaries.
    """
    if not isinstance(original, pd.DataFrame):
        raise TypeError("original must be a feature-by-sample DataFrame.")
    raw = original.to_numpy(dtype=float)
    if isinstance(expected, pd.DataFrame):
        expected_values = (
            expected.reindex_like(original).fillna(False).to_numpy(bool)
        )
    else:
        expected_values = np.asarray(expected, dtype=bool)
    batch_values = np.asarray(batches)
    qc_values = np.asarray(qc, dtype=bool)
    folds = np.asarray(fold_ids)
    if (
        expected_values.shape != raw.shape
        or batch_values.shape != (raw.shape[1],)
        or qc_values.shape != batch_values.shape
        or folds.shape != batch_values.shape
        or folds.dtype.kind not in "iu"
    ):
        raise ValueError(
            "Held-out QC gain inputs must align to the original matrix."
        )
    if (
        isinstance(min_qc, bool)
        or not isinstance(min_qc, (int, np.integer))
        or min_qc < 2
    ):
        raise ValueError("min_qc must be an integer of at least two.")
    if (
        isinstance(n_bootstrap, bool)
        or not isinstance(n_bootstrap, (int, np.integer))
        or n_bootstrap < 1
    ):
        raise ValueError("n_bootstrap must be a positive integer.")

    if held_out is not None:
        if not isinstance(held_out, pd.DataFrame):
            raise TypeError(
                "held_out must be a feature-by-sample DataFrame or None."
            )
        if not held_out.index.equals(
            original.index
        ) or not held_out.columns.equals(original.columns):
            held_out = held_out.reindex(
                index=original.index, columns=original.columns
            )
        predicted = held_out.to_numpy(dtype=float)
        output_support = held_out.attrs.get("evaluation_support_mask")
        if isinstance(output_support, pd.DataFrame):
            output_support = (
                output_support.reindex_like(original)
                .fillna(False)
                .to_numpy(bool)
            )
        elif output_support is not None:
            output_support = np.asarray(output_support, dtype=bool)
            if output_support.shape != raw.shape:
                raise ValueError(
                    "Held-out output support must match the original matrix."
                )
        else:
            output_support = np.ones(raw.shape, dtype=bool)
        degenerate = set(
            held_out.attrs.get("degenerate_projection", {}).get(
                "feature_ids", []
            )
        )
    else:
        predicted = np.full(raw.shape, np.nan, dtype=float)
        output_support = np.zeros(raw.shape, dtype=bool)
        degenerate = set()

    unit_rows = []
    unique_batches = list(pd.unique(batch_values))
    unique_folds = sorted(set(int(value) for value in folds if value >= 0))
    expected_cell_count = 0
    predicted_cell_count = 0
    for batch in unique_batches:
        in_batch = batch_values == batch
        for fold in unique_folds:
            held_mask = in_batch & qc_values & (folds == fold)
            if not held_mask.any():
                continue
            for row, feature in enumerate(original.index):
                input_cells = (
                    held_mask
                    & expected_values[row]
                    & np.isfinite(raw[row])
                    & (raw[row] > 0)
                )
                raw_count = int(input_cells.sum())
                if raw_count < min_qc:
                    continue
                raw_rsd = float(stable_cv(raw[row, input_cells]))
                if not np.isfinite(raw_rsd) or raw_rsd <= 0:
                    continue
                expected_cell_count += raw_count
                paired = (
                    input_cells
                    & output_support[row]
                    & np.isfinite(predicted[row])
                    & (predicted[row] > 0)
                )
                predicted_count = int(paired.sum())
                predicted_cell_count += predicted_count
                complete = (
                    predicted_count == raw_count and feature not in degenerate
                )
                corrected_rsd = (
                    float(stable_cv(predicted[row, input_cells]))
                    if complete
                    else np.nan
                )
                gain = (
                    float(
                        np.clip((raw_rsd - corrected_rsd) / raw_rsd, 0.0, 1.0)
                    )
                    if np.isfinite(corrected_rsd)
                    else 0.0
                )
                unit_rows.append(
                    {
                        "feature_id": str(feature),
                        "batch": str(batch),
                        "fold_id": int(fold),
                        "raw_qc_count": raw_count,
                        "predicted_qc_count": predicted_count,
                        "raw_qc_rsd": raw_rsd,
                        "heldout_qc_rsd": corrected_rsd
                        if np.isfinite(corrected_rsd)
                        else None,
                        "relative_rsd_improvement": (raw_rsd - corrected_rsd)
                        / raw_rsd
                        if np.isfinite(corrected_rsd)
                        else None,
                        "gain_score": gain,
                        "complete_prediction": bool(complete),
                    }
                )

    feature_batch_scores = {}
    batch_feature_scores = {}
    for row in unit_rows:
        key = (row["feature_id"], row["batch"])
        feature_batch_scores.setdefault(key, []).append(row["gain_score"])
        batch_feature_scores.setdefault(row["batch"], {}).setdefault(
            row["feature_id"], []
        ).append(row["gain_score"])
    per_feature_batch = {
        key: float(np.mean(values))
        for key, values in feature_batch_scores.items()
    }
    feature_scores = {}
    for (feature, _batch), value in per_feature_batch.items():
        feature_scores.setdefault(feature, []).append(value)
    per_feature = np.asarray(
        [np.mean(values) for values in feature_scores.values()], dtype=float
    )
    per_batch = {
        batch: float(np.mean([np.mean(values) for values in features.values()]))
        for batch, features in batch_feature_scores.items()
    }
    expected_units = len(unit_rows)
    score = float(per_feature.mean()) if per_feature.size else None
    ci = [None, None]
    if per_feature.size >= 2:
        rng = np.random.default_rng(int(seed))
        draws = rng.integers(
            0, per_feature.size, size=(int(n_bootstrap), per_feature.size)
        )
        boot = per_feature[draws].mean(axis=1)
        ci = [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]
    return {
        "metric_basis": "feature_batch_fold_raw_to_heldout_qc_rsd_gain",
        "status": (
            "unavailable"
            if held_out is None and expected_units
            else "available"
            if expected_units
            else "unsupported"
        ),
        "reason": (
            "no_held_out_qc_predictions"
            if held_out is None and expected_units
            else None
            if expected_units
            else "no_input_supported_fold_with_nonzero_raw_qc_rsd"
        ),
        "score": score,
        "ci95": ci,
        "expected_unit_count": expected_units,
        "scored_unit_count": int(
            sum(row["complete_prediction"] for row in unit_rows)
        ),
        "expected_qc_count": expected_cell_count,
        "predicted_qc_count": predicted_cell_count,
        "prediction_coverage": predicted_cell_count / expected_cell_count
        if expected_cell_count
        else None,
        "feature_coverage": len(feature_scores) / len(original.index)
        if len(original.index)
        else None,
        "feature_score_count": int(per_feature.size),
        "score_by_batch": per_batch,
        "unit_count_by_batch": {
            batch: int(sum(row["batch"] == batch for row in unit_rows))
            for batch in unique_batches
        },
        "feature_evidence": unit_rows,
    }


def original_oof_support(frame, batches, qc, subjects, fold_ids, allowed):
    """Fix expected cells before fitting, including the per-batch QC/subject
    gate.
    """
    support = build_feature_batch_evaluation_support(
        frame,
        frame,
        batches,
        qc,
        subjects,
        support_mask=allowed,
        fold_ids=fold_ids,
        is_oof=True,
        require_subject=True,
    )["original_support_mask"]
    values = np.where(support, frame.to_numpy(dtype=float), np.nan)
    # A feature with two constant groups has no original D-ratio. A constant
    # QC group with variable Subjects, in contrast, has a valid D of zero.
    defined = np.isfinite(stable_d_ratio(values[:, qc], values[:, subjects]))
    support.iloc[~defined, :] = False
    return support


def _canberra_agreement(full, held_out):
    """Canberra agreement on informative pairs; two measured zeros lack a
    relative scale.
    """
    maximum = np.maximum(full, held_out)
    ratio = np.full_like(maximum, np.nan)
    np.divide(np.minimum(full, held_out), maximum, out=ratio, where=maximum > 0)
    return 2 * ratio / (1 + ratio)


def featurewise_oof_consistency(
    frame, full, held_out, expected, batches, qc, subjects
):
    """Compare both outputs on identical positions and audit unpaired features.

    Held-out predictions replace only QC intensities. Subject dispersion uses
    the same Full-corrected Subjects to define the D-ratio in both comparisons.
    Cell coverage describes returned held-out QC values. Only input-supported
    features with both metric pairs contribute measured agreement.
    QC-RSD levels follow the stage convention (SD/mean). D-ratio levels are
    percentages. Both signed OOF-minus-Full changes are in percentage points.
    """
    expected_values = expected.to_numpy(dtype=bool)
    expected_qcs = expected_values[:, qc].sum(axis=1)
    expected_features = expected_qcs > 0
    expected_count = int(expected_features.sum())
    expected_cells = int(expected_qcs.sum())
    predicted_qcs = np.zeros(len(frame), dtype=int)
    paired_qcs = np.zeros(len(frame), dtype=int)
    metric_values = np.full((4, len(frame)), np.nan)
    full_rsd, oof_rsd, full_d, oof_d = metric_values
    if held_out is not None and expected_count:
        full_values = full.to_numpy(dtype=float)
        held_values = held_out.to_numpy(dtype=float)
        valid = expected_values & np.isfinite(held_values) & (held_values > 0)
        eligible = held_out.attrs.get("evaluation_support_mask")
        if eligible is not None:
            valid &= np.asarray(eligible, dtype=bool)
        predicted_qcs = valid[:, qc].sum(axis=1)
        # The shared OOF runner carries Full-corrected Subject values. If an
        # adapter failed to return some, they cannot enter either dispersion.
        valid &= np.isfinite(full_values) & (full_values > 0)
        eligible = full.attrs.get("evaluation_support_mask")
        if eligible is not None:
            valid &= np.asarray(eligible, dtype=bool)
        degenerate = set(
            full.attrs.get("degenerate_projection", {}).get("feature_ids", [])
        )
        degenerate.update(
            held_out.attrs.get("degenerate_projection", {}).get(
                "feature_ids", []
            )
        )
        valid[frame.index.isin(degenerate)] = False
        paired = build_feature_batch_evaluation_support(
            frame,
            full,
            batches,
            qc,
            subjects,
            support_mask=valid,
            require_subject=True,
        )["evaluation_support_mask"].to_numpy(dtype=bool)
        paired_qcs = paired[:, qc].sum(axis=1)
        full_qc = np.where(paired[:, qc], full_values[:, qc], np.nan)
        held_qc = np.where(paired[:, qc], held_values[:, qc], np.nan)
        full_subjects = np.where(
            paired[:, subjects], full_values[:, subjects], np.nan
        )
        full_rsd[:] = stable_cv(full_qc)
        oof_rsd[:] = stable_cv(held_qc)
        full_d[:] = stable_d_ratio(full_qc, full_subjects)
        oof_d[:] = stable_d_ratio(held_qc, full_subjects)

    finite = np.isfinite(metric_values).all(axis=0)
    double_zero_rsd = (full_rsd == 0) & (oof_rsd == 0)
    double_zero_d = (full_d == 0) & (oof_d == 0)
    uninformative = double_zero_rsd | double_zero_d
    measured = expected_features & finite & ~uninformative
    measured_count = int(measured.sum())
    agreements = np.full(len(frame), np.nan)
    predicted = int(predicted_qcs.sum())
    result = {
        "metric_basis": "featurewise_canberra_fixed_input_support",
        "status": "unavailable",
        "reason": "no complete held-out/full feature pair",
        "score": None,
        "conditional_score": None,
        "joint_loss": None,
        "rsd_gap": None,
        "d_ratio_gap": None,
        "expected_feature_count": expected_count,
        "paired_feature_count": measured_count,
        "double_zero_feature_count": int(
            (expected_features & uninformative).sum()
        ),
        "feature_coverage": measured_count / expected_count
        if expected_count
        else None,
        "expected_qc_count": expected_cells,
        "predicted_qc_count": predicted,
        "paired_qc_count": int(paired_qcs.sum()),
        "coverage": predicted / expected_cells if expected_cells else None,
        "directional_deltas": {},
    }
    if measured_count:
        rsd_agreement = _canberra_agreement(
            full_rsd[measured], oof_rsd[measured]
        )
        d_agreement = _canberra_agreement(full_d[measured], oof_d[measured])
        agreements[measured] = (rsd_agreement + d_agreement) / 2
        conditional = float(agreements[measured].mean())
        result.update(
            status="available",
            reason=None,
            conditional_score=conditional,
            score=float(agreements[measured].sum() / expected_count),
            joint_loss=1 - conditional,
            rsd_gap=float((1 - rsd_agreement).mean()),
            d_ratio_gap=float((1 - d_agreement).mean()),
        )
    for key, left, right in (
        ("qc_rsd", full_rsd, oof_rsd),
        ("d_ratio", full_d, oof_d),
    ):
        delta_pp = (right[measured] - left[measured]) * (
            100 if key == "qc_rsd" else 1
        )
        quantiles = (
            np.quantile(delta_pp, [0.1, 0.25, 0.5, 0.75, 0.9]).tolist()
            if measured_count
            else [None] * 5
        )
        result["directional_deltas"][key] = dict(
            zip(("q10", "q25", "median", "q75", "q90"), quantiles)
        )
        for mode, values in (("full", left), ("oof", right)):
            metric = "rsd" if key == "qc_rsd" else key
            result[f"{mode}_{metric}_on_oof_support"] = (
                float(np.median(values[measured])) if measured_count else None
            )

    def number(value):
        return float(value) if np.isfinite(value) else None

    result["feature_evidence"] = [
        {
            "feature_id": str(frame.index[i]),
            "paired": bool(measured[i]),
            "double_zero_qc_rsd": bool(double_zero_rsd[i]),
            "double_zero_d_ratio": bool(double_zero_d[i]),
            "expected_qc_count": int(expected_qcs[i]),
            "predicted_qc_count": int(predicted_qcs[i]),
            "paired_qc_count": int(paired_qcs[i]),
            "full_qc_rsd": number(full_rsd[i]),
            "oof_qc_rsd": number(oof_rsd[i]),
            "full_d_ratio": number(full_d[i]),
            "oof_d_ratio": number(oof_d[i]),
            "agreement": number(agreements[i]),
        }
        for i in np.flatnonzero(expected_features)
    ]
    return result
