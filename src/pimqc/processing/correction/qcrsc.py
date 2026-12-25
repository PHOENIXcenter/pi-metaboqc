"""Blank-compatible reconstruction of pmp's QC-RSC drift correction.

The R implementation delegates Full and masked fold fits to pmp::QCRSC with the
upstream defaults. Both routes select a cubic smoothing spline by ordinary
leave-one-out CV within each batch's training QCs. The outer validation
folds separately exclude held-out QCs from fitting and scale restoration.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
import scipy

from ..numeric_domain import require_raw_correction_scale
from ..r_backend import require_r_functions, run_r_function
from .cubic_spline import _SplineDesign
from .execution import run_correction_validation


QC_RSC = "QC-RSC"
QC_RSC_STAGE = "QC-RSC corrected"
QC_RSC_MIN_QC = 5
_QC_RSC_SPAR_RANGE = (-1.5, 1.5)


_R_QCRSC = r"""
function(mat, params) {
    if (!requireNamespace("SummarizedExperiment", quietly=TRUE)) {
        stop("pmp::QCRSC requires SummarizedExperiment")
    }
    orders <- as.numeric(unlist(params$order))
    batches <- as.character(unlist(params$batch))
    classes <- as.character(unlist(params$classes))
    held_out <- as.logical(unlist(params$held_out))
    # Keep target order coordinates but mask all held-out observations.
    # pmp drops missing QCs before checking minQC in each feature and batch.
    # Its row median therefore uses only training QCs and study injections.
    input <- mat
    input[, held_out] <- NA_real_
    # With repeated coordinates smooth.spline can fail even when minQC is
    # met. Keep the original training median for every other batch. Mask
    # only the impossible spline's QCs in the copy sent to the fitter.
    fit_input <- input
    excluded <- list()
    for (batch in unique(batches)) {
        idx <- which(batches == batch & classes == "QC" & !held_out)
        if (length(idx) < 5L) next
        x <- sort(orders[idx])
        # Any subset's IQR is at most the full span. For well-separated
        # orders every subset with five QCs has enough distinct positions.
        if (min(diff(x)) > 1e-6 * diff(range(x))) next
        invalid <- vapply(seq_len(nrow(input)), function(i) {
            z <- orders[idx[!is.na(input[i, idx])]]
            if (length(z) < 5L) return(FALSE)
            tol <- 1e-6 * stats::IQR(z)
            !is.finite(tol) || tol <= 0 ||
                length(unique(round((z - mean(z)) / tol))) < 4L
        }, logical(1))
        if (any(invalid)) {
            fit_input[invalid, idx] <- NA_real_
            excluded[[batch]] <- which(invalid)
        }
    }
    experiment <- SummarizedExperiment::SummarizedExperiment(
        assays=list(fit_input))
    corrected <- pmp::QCRSC(
        experiment, order=orders, batch=batches, classes=classes,
        spar=0, log=TRUE, minQC=5L, qc_label="QC", spar_lim=c(-1.5, 1.5)
    )
    fit <- S4Vectors::metadata(corrected)$processing_history$QCRSC$QC_fit
    if (!identical(dim(fit), dim(mat))) {
        stop("pmp::QCRSC did not return one baseline per input cell")
    }
    result <- SummarizedExperiment::assay(corrected)
    if (length(excluded)) {
        rows <- unique(unlist(excluded, use.names=FALSE))
        original_anchor <- matrixStats::rowMedians(
            input[rows, , drop=FALSE], na.rm=TRUE)
        result[rows, ] <- input[rows, , drop=FALSE] /
            (fit[rows, , drop=FALSE] / original_anchor)
    }
    if (!isTRUE(params$is_full)) {
        # QC_fit stores the unscaled curve. Apply pmp's own normalization
        # to the held-out intensities only after the fit has completed.
        anchor <- matrixStats::rowMedians(input, na.rm=TRUE)
        denominator <- fit[, held_out, drop=FALSE] / anchor
        result[, held_out] <- mat[, held_out, drop=FALSE] / denominator
    }
    result[!is.finite(result) | result <= 0] <- NA_real_
    if (length(excluded)) {
        attr(result, "pimqc_diagnostics") <- list(
            insufficient_order_feature_positions=lapply(
                excluded, function(rows) rows - 1L)
        )
    }
    result
}
"""


def _glog(values: np.ndarray) -> np.ndarray:
    """Apply pmp's generalized log with a=1 stably."""
    return np.arcsinh(values) - np.log(2.0)


def _inverse_glog(values: np.ndarray) -> np.ndarray:
    """Invert pmp's generalized log with a=1."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        return np.exp(values) - 0.25 * np.exp(-values)


class QCRSCCorrector:
    """Fit pmp QC-RSC with original Blank values passed through unchanged."""

    def __init__(self, *, implementation: str = "python") -> None:
        """Select the QC-RSC backend and store its fitting options."""
        if implementation not in {"python", "r"}:
            raise ValueError("QC-RSC implementation must be 'python' or 'r'.")
        self.implementation = implementation
        self.diagnostics: dict[str, Any] = {}
        self.provenance: dict[str, Any] = {
            "implementation": implementation,
            "method": QC_RSC,
            "reference_package": "pmp",
            "reference_package_version": "1.26.0",
            "reference_function": "pmp::QCRSC",
            "parameters": {
                "spar": 0,
                "log": True,
                "minQC": QC_RSC_MIN_QC,
                "minimum_distinct_training_orders": 4,
                "insufficient_training_qc": (
                    "missing baseline and unavailable correction"
                ),
                "qc_label": "QC",
                "spar_lim": list(_QC_RSC_SPAR_RANGE),
                "blank_policy": (
                    "exclude from fitting and scale anchor; restore input "
                    "values"
                ),
                "scale_anchor": (
                    "row median across non-Blank positive input values"
                ),
                "oof_scale_anchor": (
                    "row median excluding held-out QC injections"
                ),
            },
        }
        if implementation == "python":
            self.provenance.update(
                package="scipy",
                package_version=scipy.__version__,
                function="BSpline / solveh_banded / bounded LOOCV",
                selector="ordinary leave-one-out cross-validation (LOOCV)",
                reference_selector=(
                    "stats::smooth.spline(cv=TRUE), selected by pmp when spar=0"
                ),
                equivalence_note=(
                    "Python and R implement ordinary CV independently. "
                    "Near-interpolating "
                    "fits can select different smoothing parameters due to "
                    "finite precision."
                ),
            )
        else:
            package = require_r_functions({"pmp": ("QCRSC",)})["packages"][
                "pmp"
            ]
            self.provenance.update(
                package="pmp",
                package_version=package["version"],
                package_path=package["path"],
                function="pmp::QCRSC",
            )

    @staticmethod
    def _python_baseline(values, training, order, targets):
        """Return a feature-wise pmp-style baseline for one Batch."""
        baseline = np.full(values.shape, np.nan, dtype=float)
        records = []

        @lru_cache(maxsize=32)
        def design(orders):
            return _SplineDesign(np.asarray(orders), all_knots=False)

        for feature, row in enumerate(values):
            fit = training & np.isfinite(row) & (row > 0)
            unique_order = np.unique(order[fit])
            n_qc = int(fit.sum())
            record = {"feature_position": feature, "training_qcs": n_qc}
            if n_qc < QC_RSC_MIN_QC or unique_order.size < 4:
                record.update(
                    status="insufficient_qc",
                    distinct_orders=int(unique_order.size),
                )
                records.append(record)
                continue
            response = _glog(row[fit])
            try:
                fitted, spar = design(tuple(order[fit])).predict(
                    response,
                    order[targets],
                    spar=None,
                    spar_range=_QC_RSC_SPAR_RANGE,
                    loocv=True,
                    diagnostics=record,
                )
                baseline[feature, targets] = _inverse_glog(fitted)
            except (
                ValueError,
                FloatingPointError,
                np.linalg.LinAlgError,
            ) as exc:
                record.update(status="fit_failed", error=str(exc))
            else:
                record.update(
                    status="ok",
                    distinct_orders=int(unique_order.size),
                    selector="LOOCV",
                    spar=spar,
                )
            records.append(record)
        return baseline, records

    def fit_transform(
        self,
        intensity_df: pd.DataFrame,
        batch_array,
        qc_mask,
        order_array,
        blank_mask=None,
        *,
        fold_ids=None,
        plan=None,
    ):
        """Fit a Full matrix and shared held-out-QC predictions."""
        require_raw_correction_scale(intensity_df, context=QC_RSC)
        values = intensity_df.to_numpy(dtype=float)
        qc = np.asarray(qc_mask, dtype=bool)
        orders = np.asarray(order_array, dtype=float)
        batches = np.asarray(batch_array)
        blank = (
            np.zeros(values.shape[1], dtype=bool)
            if blank_mask is None
            else np.asarray(blank_mask, dtype=bool)
        )
        if any(
            mask.shape != (values.shape[1],)
            for mask in (qc, blank, batches, orders)
        ):
            raise ValueError(
                "QC-RSC sample roles and injection orders must align with "
                "the input matrix."
            )
        if (
            np.any(qc & blank)
            or not np.isfinite(orders).all()
            or pd.isna(batches).any()
        ):
            raise ValueError(
                "QC-RSC requires disjoint QC/Blank roles and finite ordered "
                "Batch metadata."
            )
        if plan is None:
            from .execution import CorrectionFoldPlan

            plan = CorrectionFoldPlan.from_arrays(
                qc,
                fold_ids,
                blank,
                intensity_df.columns,
            )
        if not np.array_equal(qc, plan.qc_mask) or not np.array_equal(
            blank, plan.blank_mask
        ):
            raise ValueError(
                "QC-RSC sample roles must match the shared fold plan."
            )
        self.diagnostics = {"execution": {}, "fits": {}}

        def correct(context):
            output = values.copy()
            target_mask = ~blank if context.is_full else context.held_out
            training_qc = context.training_qc & ~blank
            held_out = (
                np.zeros(values.shape[1], dtype=bool)
                if context.is_full
                else np.asarray(context.held_out, dtype=bool)
            )
            records = []
            if self.implementation == "r":
                active = ~blank
                data = intensity_df.loc[:, active]
                data = data.where(np.isfinite(data) & (data > 0))
                active_order = orders[active]
                active_batch = batches[active].astype(str)
                active_qc = qc[active]
                active_held = held_out[active]
                corrected, provenance = run_r_function(
                    data,
                    method=QC_RSC,
                    package="pmp",
                    function="pmp::QCRSC",
                    code=_R_QCRSC,
                    parameters={
                        "order": active_order.tolist(),
                        "batch": active_batch.tolist(),
                        "classes": np.where(active_qc, "QC", "Sample").tolist(),
                        "held_out": active_held.tolist(),
                        "is_full": bool(context.is_full),
                    },
                    allow_missing=True,
                    allow_all_missing_input=True,
                    defer_output_domain=True,
                    transforms=(
                        "pmp generalized-log QC-RSC with spar=0, log=TRUE, "
                        "minQC=5, qc_label='QC', spar_lim=(-1.5, 1.5)",
                        "Blank injections excluded before fit and restored "
                        "unchanged",
                        "Full and masked held-out fits use pmp::QCRSC and "
                        "its unscaled QC_fit",
                    ),
                )
                output[:, active] = corrected.to_numpy(dtype=float)
                if context.is_full:
                    self.provenance.update(
                        {
                            key: provenance[key]
                            for key in (
                                "r_version",
                                "rpy2_version",
                                "package_source",
                            )
                            if key in provenance
                        }
                    )
                records.append(
                    {
                        "scope": "all_batches",
                        "status": "ok",
                        "implementation": "pmp::QCRSC",
                        "masked_qcs": int(active_held.sum()),
                        **provenance.get("diagnostics", {}),
                    }
                )
            else:
                observed = values[:, context.training_samples]
                valid = np.isfinite(observed) & (observed > 0)
                anchor = np.full(len(values), np.nan)
                usable = valid.any(axis=1)
                anchor[usable] = np.nanmedian(
                    np.where(valid, observed, np.nan)[usable], axis=1
                )
                for batch in pd.unique(batches):
                    in_batch = batches == batch
                    train = in_batch & training_qc
                    targets = in_batch & target_mask
                    if not targets.any():
                        continue
                    batch_values = values[:, in_batch]
                    batch_orders = orders[in_batch]
                    batch_train = train[in_batch]
                    batch_targets = targets[in_batch]
                    baseline, batch_records = self._python_baseline(
                        batch_values,
                        batch_train,
                        batch_orders,
                        batch_targets,
                    )
                    for record in batch_records:
                        record.update(batch=str(batch))
                    records.extend(batch_records)
                    with np.errstate(
                        over="ignore", divide="ignore", invalid="ignore"
                    ):
                        denominator = (
                            baseline[:, batch_targets] / anchor[:, None]
                        )
                        corrected = batch_values[:, batch_targets] / denominator
                    corrected[
                        ~np.isfinite(corrected)
                        | (corrected <= 0)
                        | (denominator <= 0)
                    ] = np.nan
                    output[:, targets] = corrected

            result = pd.DataFrame(
                output, index=intensity_df.index, columns=intensity_df.columns
            )
            result.attrs.update(intensity_df.attrs)
            self.diagnostics["fits"][
                "full" if context.is_full else f"fold_{context.fold_id}"
            ] = records
            return {QC_RSC_STAGE: result}

        return run_correction_validation(
            intensity_df,
            correct,
            qc_mask=qc,
            fold_ids=fold_ids,
            blank_mask=blank,
            plan=plan,
            diagnostics=self.diagnostics["execution"],
        )
