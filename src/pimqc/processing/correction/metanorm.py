"""Call the original Metanorm rLOESS kernel through the optional R runtime.

The support-aware Full path excludes Blank. Explicit held-out plans use the
same original fitting kernel with training QC labels and a training-only
restoring center. Fold execution and output assembly belong to the shared
validation runner, not to the R adapter.
The exported worker avoids the high-level entry point's PSOCK cluster.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np
import pandas as pd

from ..r_backend import run_r_function
from .execution import run_correction_validation


_RLOESS_CODE = """
function(mat, params) {
    diagnostics <- vector("list", nrow(mat))
    result <- lapply(seq_len(nrow(mat)), function(i) {
        # metanormWorker cannot accept NA/NaN in a feature trace.  Filter
        # only the missing observations for this feature, fit the original
        # kernel on the finite subset, and map predictions back to their
        # original sample positions.  Python restores any unavailable cells.
        # mat is already log2(raw): zero and negative logs are valid.
        finite <- is.finite(mat[i, ])
        out <- rep(NA_real_, ncol(mat))
        record <- list(feature_position=i-1L, finite_input_count=sum(finite),
                       status="unsupported", error=NULL)
        if (sum(finite) < 4L) {
            diagnostics[[i]] <<- record
            return(out)
        }
        fit_error <- NULL
        fit <- tryCatch(
            metanorm::metanormWorker(
                raw = unname(mat[i, finite]),
                order = params$order[finite],
                keepScale = params$keepScale, QConly = params$QConly,
                QCcheck = params$QCcheck, QCcheckp = params$QCcheckp,
                changepoints = params$changepoints,
                type = params$type[finite],
                batch = factor(params$batch[finite]),
                batchwise = params$batchwise,
                weights = params$weights[finite], model = params$model,
                k = params$k, cv = params$cv,
                plotdir = NULL, plottype = "pdf", i = i
            ),
            error = function(e) { fit_error <<- conditionMessage(e); NULL }
        )
        if (!is.null(fit)) out[finite] <- as.numeric(fit)
        record$error <- fit_error
        record$invalid_prediction_count <- sum(!is.finite(out[finite]))
        record$status <- if (is.null(fit) || all(!is.finite(out[finite])))
            "fit_failed" else
                         if (any(!is.finite(out[finite]))) "partial" else "ok"
        diagnostics[[i]] <<- record
        out
    })
    output <- do.call(rbind, result)
    attr(output, "pimqc_diagnostics") <- list(features=diagnostics)
    output
}
"""


class MetanormRLOESSCorrector:
    """Fit QC-only, batchwise robust quadratic LOESS with GCV span choice.

    Input intensities must be positive (existing missing values are allowed).
    Correction uses ``log2 -> keepScale=TRUE -> exp2``. No pseudocount,
    clipping, extrapolation, extra batch alignment, or fallback is introduced.
    """

    def __init__(self, *, random_state: int) -> None:
        """Record the reproducible R seed without initializing R."""
        self.random_state = random_state
        self.provenance: dict[str, Any] = {}
        self.diagnostics: dict[str, Any] = {}

    def fit_transform(
        self,
        intensity_df: pd.DataFrame,
        batch_array: np.ndarray,
        qc_mask: np.ndarray,
        order_array: np.ndarray,
        sample_type_array: np.ndarray | None = None,
        support_manifest: dict[str, object] | None = None,
        *,
        fold_ids: np.ndarray | None = None,
        plan=None,
    ) -> dict[str, tuple[pd.DataFrame, pd.DataFrame | None]]:
        """Use one shared validation runner; absent plans mean Full only."""
        return _run_metanorm_validation(
            self,
            intensity_df,
            batch_array,
            qc_mask,
            order_array,
            sample_type_array,
            support_manifest,
            fold_ids=fold_ids,
            plan=plan,
        )

    def _fit_predict(
        self,
        intensity_df: pd.DataFrame,
        batch_array: np.ndarray,
        qc_mask: np.ndarray,
        order_array: np.ndarray,
        sample_type_array: np.ndarray | None = None,
        support_manifest: dict[str, object] | None = None,
        *,
        heldout_mask: np.ndarray | None = None,
    ) -> dict[str, tuple[pd.DataFrame, None]]:
        """Fit training QC labels and predict all retained sample positions."""
        values = intensity_df.to_numpy(dtype=float, copy=True)
        batches = np.asarray(batch_array)
        qc = np.asarray(qc_mask, dtype=bool)
        order = np.asarray(order_array, dtype=float)
        n_samples = values.shape[1]
        heldout = (
            np.zeros(n_samples, dtype=bool)
            if heldout_mask is None
            else np.asarray(heldout_mask, dtype=bool)
        )
        sample_types = (
            np.asarray(sample_type_array, dtype=str)
            if sample_type_array is not None
            else np.where(qc, "QC", "Sample")
        )
        if any(
            array.shape != (n_samples,)
            for array in (batches, qc, order, sample_types, heldout)
        ):
            raise ValueError("Metanorm metadata must align with all samples.")
        if pd.isna(batches).any() or not np.isfinite(order).all():
            raise ValueError("Metanorm requires finite order and batch labels.")
        model_values = values[:, sample_types != "Blank"]
        if np.isinf(model_values).any() or (model_values <= 0).any():
            raise ValueError(
                "MetaNorm-rLOESS requires positive raw intensities; "
                "resolve zero/negative/infinite values explicitly first."
            )
        # Metanorm's original loess predictor cannot extrapolate beyond the
        # first/last QC. Boundary Blanks are valid run-order controls (for
        # column equilibration/cleaning), so remove them from the fitted
        # model domain and restore their original values after correction.
        # Biological Samples outside this envelope are rejected by the shared
        # correction contract before this adapter is called.
        boundary_blank = np.zeros(n_samples, dtype=bool)
        for batch in pd.unique(batches):
            in_batch = batches == batch
            qc_idx = in_batch & qc
            if not qc_idx.any():
                # The common support layer will mark this Batch unsupported;
                # leave its observations untouched rather than calling min/max
                # on an empty QC coordinate set.
                continue
            qmin = float(np.min(order[qc_idx]))
            qmax = float(np.max(order[qc_idx]))
            boundary_blank |= (
                in_batch
                & (sample_types == "Blank")
                & ((order < qmin) | (order > qmax))
            )
        blank_all = sample_types == "Blank"
        active = ~boundary_blank
        fit_values = values[:, active]
        fit_batches = batches[active]
        fit_qc = qc[active]
        fit_order = order[active]
        fit_types = sample_types[active]
        fit_columns = intensity_df.columns[active]
        fit_frame = pd.DataFrame(
            fit_values, index=intensity_df.index, columns=fit_columns
        )

        # The common feature-by-Batch support layer is method independent.
        # Metanorm's worker raises for an underdetermined row, which would
        # otherwise abort the complete matrix when only one feature/Batch is
        # unsupported (for example, an all-missing QC trace).  In the
        # supported path run the original worker on each Batch and only on
        # eligible feature rows; unsupported cells remain exactly raw.  This
        # preserves the original package kernel for every estimable cell while
        # making the adapter obey the shared passthrough contract.
        full_eligible = None
        if support_manifest is not None:
            candidate = support_manifest.get("full_eligible")
            if isinstance(candidate, pd.DataFrame):
                full_eligible = candidate.reindex(index=intensity_df.index)
                if full_eligible.empty:
                    full_eligible = None
        if full_eligible is not None:
            corrected_values = values.copy()
            provenance_runs: list[dict[str, Any]] = []
            fit_records: list[dict[str, Any]] = []
            # The original worker centers after fitting all batches:
            # raw - batch_prediction + mean(raw, na.rm=TRUE).
            # See MetaNorm commit ef6f6ee, R/metanorm.R, lines 607-630.
            # Support-aware calls below fit one batch at a time, so replace
            # each worker's local mean with the same global observed non-Blank
            # log mean used by native MetaNorm-rLOESS. Unsupported blocks
            # still belong to this input reference but remain raw on output.
            nonblank_log = np.log2(values[:, ~blank_all & ~heldout])
            center_counts = np.isfinite(nonblank_log).sum(axis=1)
            global_log_center = np.divide(
                np.nansum(nonblank_log, axis=1),
                center_counts,
                out=np.full(values.shape[0], np.nan),
                where=center_counts > 0,
            )
            for batch in pd.unique(batches):
                batch_columns = np.flatnonzero(
                    active & (batches == batch) & ~blank_all
                )
                if batch_columns.size == 0:
                    continue
                # Batch labels are normally strings, but preserve the exact
                # manifest column key when callers use numeric labels.
                if batch in full_eligible.columns:
                    eligible_rows = full_eligible[batch].to_numpy(dtype=bool)
                elif str(batch) in full_eligible.columns:
                    eligible_rows = full_eligible[str(batch)].to_numpy(
                        dtype=bool
                    )
                else:
                    eligible_rows = np.zeros(len(intensity_df), dtype=bool)
                if not eligible_rows.any():
                    continue
                # Only common unsupported blocks are passed through. A
                # method-specific failure on eligible input remains missing.
                corrected_values[
                    np.ix_(np.flatnonzero(eligible_rows), batch_columns)
                ] = np.nan
                batch_qc = qc[batch_columns]
                if int(batch_qc.sum()) < 4:
                    fit_records.append(
                        {
                            "batch": str(batch),
                            "status": "fit_failed",
                            "reason": "fewer_than_four_training_QCs",
                        }
                    )
                    continue
                # Blanks are output-only observations.  They are removed from
                # the temporary worker input and restored below, including
                # boundary Blanks already removed by ``active``.
                worker_values = values[eligible_rows][:, batch_columns]
                worker_orders = order[batch_columns]
                worker_qc = batch_qc
                observed_qc = np.isfinite(worker_values[:, worker_qc]) & (
                    worker_values[:, worker_qc] > 0
                )
                # Recheck the same four-QC/four-order contract at the adapter
                # boundary, before the original rLOESS worker is called.
                qc_orders = worker_orders[worker_qc]
                row_ok = observed_qc.sum(axis=1) >= 4
                row_ok &= np.array(
                    [
                        np.unique(qc_orders[finite]).size >= 4
                        for finite in observed_qc
                    ],
                    dtype=bool,
                )
                # Keep all observed training QCs, but query only within each
                # feature's training envelope. One unsupported target must not
                # reject the other targets in its feature/Batch. Coordinates
                # remain the original values: the R wrapper filters missing
                # targets without compressing acquisition order.
                prediction_domain = np.zeros_like(worker_values, dtype=bool)
                for r in np.flatnonzero(row_ok):
                    support_orders = qc_orders[observed_qc[r]]
                    prediction_domain[r] = (
                        worker_orders >= support_orders.min()
                    ) & (worker_orders <= support_orders.max())
                outside_counts = np.sum(
                    np.isfinite(worker_values) & ~prediction_domain, axis=1
                )
                for r in np.flatnonzero(~row_ok):
                    feature = intensity_df.index[
                        np.flatnonzero(eligible_rows)[r]
                    ]
                    fit_records.append(
                        {
                            "batch": str(batch),
                            "feature": str(feature),
                            "status": "fit_failed",
                            "reason": (
                                "insufficient_observed_training_QC_support"
                            ),
                        }
                    )
                if not row_ok.any():
                    continue
                row_indices = np.flatnonzero(eligible_rows)[row_ok]
                worker_values = worker_values[row_ok].copy()
                worker_values[~prediction_domain[row_ok]] = np.nan
                outside_counts = outside_counts[row_ok]
                worker_columns = intensity_df.columns[batch_columns]
                worker_frame = pd.DataFrame(
                    np.log2(worker_values),
                    index=intensity_df.index[row_indices],
                    columns=worker_columns,
                )
                r_types = np.where(worker_qc, "QC", "Non-QC")
                parameters = {
                    "order": worker_orders.tolist(),
                    "batch": [str(batch)] * int(batch_columns.size),
                    "type": r_types.tolist(),
                    "input_type": r_types.tolist(),
                    "keepScale": True,
                    "QConly": True,
                    "QCcheck": False,
                    "QCcheckp": 0.1,
                    "changepoints": False,
                    "batchwise": True,
                    "weights": [1.0] * int(batch_columns.size),
                    "model": "rLOESS",
                    "k": min(int(batch_columns.size) * 0.9, 10),
                    "cv": "GCV",
                }
                corrected_log, provenance = run_r_function(
                    worker_frame,
                    method="MetaNorm-rLOESS",
                    package="metanorm",
                    function="metanorm::metanormWorker",
                    code=_RLOESS_CODE,
                    parameters=parameters,
                    seed=self.random_state,
                    transforms=(
                        "log2(raw intensities)",
                        "QC-only fitting; unsupported feature-Batch cells "
                        "passthrough",
                        "replace worker batch log-mean with global observed "
                        "non-Blank log-mean",
                        "exp2(corrected values)",
                    ),
                    allow_missing=True,
                    allow_all_missing_input=True,
                    defer_output_domain=True,
                )
                native = provenance.get("diagnostics") or {}
                native_records = {
                    int(record["feature_position"]): record
                    for record in native.get("features", [])
                    if isinstance(record, dict) and "feature_position" in record
                }
                worker_log_center = np.nanmean(
                    worker_frame.to_numpy(dtype=float), axis=1
                )
                center_shift = (
                    global_log_center[row_indices] - worker_log_center
                )
                with np.errstate(over="ignore", invalid="ignore"):
                    batch_corrected = np.exp2(
                        corrected_log.to_numpy(dtype=float)
                        + center_shift[:, None]
                    )
                raw_batch = values[row_indices[:, None], batch_columns]
                invalid = ~np.isfinite(batch_corrected) | (batch_corrected <= 0)
                batch_corrected[invalid] = np.nan
                for r, feature in enumerate(intensity_df.index[row_indices]):
                    observed = np.isfinite(raw_batch[r])
                    invalid_count = int((invalid[r] & observed).sum())
                    record = native_records.get(r, {})
                    fit_records.append(
                        {
                            "batch": str(batch),
                            "feature": str(feature),
                            "status": "fit_failed"
                            if invalid_count == int(observed.sum())
                            else "partial"
                            if invalid_count
                            else "ok",
                            "invalid_raw_output_count": invalid_count,
                            "outside_training_envelope_count": int(
                                outside_counts[r]
                            ),
                            "worker_status": record.get("status"),
                            "worker_error": record.get("error"),
                        }
                    )
                corrected_values[row_indices[:, None], batch_columns] = (
                    batch_corrected
                )
                provenance_runs.append(provenance)

            corrected_values[:, blank_all] = values[:, blank_all]
            corrected_values[np.isnan(values)] = np.nan
            frame = pd.DataFrame(
                corrected_values,
                index=intensity_df.index,
                columns=intensity_df.columns,
            )
            frame.attrs.update(intensity_df.attrs)
            self.provenance = (
                dict(provenance_runs[0])
                if provenance_runs
                else {
                    "implementation": "r",
                    "method": "MetaNorm-rLOESS",
                    "package": "metanorm",
                    "function": "metanorm::metanormWorker",
                    "warnings": [],
                }
            )
            self.provenance["support_policy"] = (
                "feature-Batch unsupported cells passthrough; Blank raw"
            )
            self.provenance["centering_policy"] = (
                "global observed non-Blank log2 mean; replaces each worker "
                "batch log2 mean before inverse transformation"
            )
            self.provenance["prediction_domain_policy"] = (
                "per-target original observed training-QC envelope; "
                "outside targets missing, in-range targets retained"
            )
            self.provenance["batchwise_runs"] = len(provenance_runs)
            self.provenance["batchwise_provenance"] = provenance_runs
            self.diagnostics["feature_batch_fits"] = fit_records
            self.provenance["boundary_blank_policy"] = {
                "trimmed_count": int(boundary_blank.sum()),
                "restored_original_values": True,
                "indices": np.flatnonzero(boundary_blank).tolist(),
            }
            return {"MetaNorm-rLOESS corrected": (frame, None)}

        for batch in pd.unique(fit_batches):
            batch_mask = fit_batches == batch
            fit_mask = batch_mask & fit_qc
            if np.unique(fit_order[fit_mask]).size < 4:
                raise ValueError(
                    f"Metanorm batch {batch!r} requires at least four "
                    "distinct QC injection orders."
                )
            # The original stats::predict.loess does not extrapolate. Check
            # per feature because missing boundary QCs narrow its support.
            for feature, row in zip(fit_frame.index, fit_values):
                observed = np.isfinite(row)
                observed_qc = fit_mask & observed
                support = fit_order[observed_qc]
                if np.unique(support).size < 4:
                    raise ValueError(
                        f"Metanorm feature {feature!r}, batch {batch!r}: "
                        "fewer than four finite distinct QC orders."
                    )
                targets = fit_order[batch_mask & observed]
                if targets.size == 0:
                    raise ValueError(
                        f"Metanorm feature {feature!r}, batch {batch!r}: "
                        "no finite observations are available."
                    )
                if targets.min() < support.min() or (
                    targets.max() > support.max()
                ):
                    outside = (
                        batch_mask
                        & observed
                        & (
                            (fit_order < support.min())
                            | (fit_order > support.max())
                        )
                    )
                    fit_values[fit_frame.index.get_loc(feature), outside] = (
                        np.nan
                    )
        # Metanorm recognizes the literal QC label. Preserve Blank and other
        # labels, but prevent a non-QC's coincidental label from fitting.
        r_types = np.where(
            fit_qc, "QC", np.where(fit_types == "QC", "Non-QC", fit_types)
        )
        parameters = {
            "order": fit_order.tolist(),
            "batch": fit_batches.astype(str).tolist(),
            "type": r_types.tolist(),
            "input_type": fit_types.tolist(),
            "keepScale": True,
            "QConly": True,
            "QCcheck": False,
            "QCcheckp": 0.1,
            "changepoints": False,
            "batchwise": True,
            "weights": [1.0] * int(active.sum()),
            "model": "rLOESS",
            "k": min(int(active.sum()) * 0.9, 10),
            "cv": "GCV",
        }
        logged = pd.DataFrame(
            np.log2(fit_values),
            index=intensity_df.index,
            columns=fit_columns,
        )
        corrected_log, self.provenance = run_r_function(
            logged,
            method="MetaNorm-rLOESS",
            package="metanorm",
            function="metanorm::metanormWorker",
            code=_RLOESS_CODE,
            parameters=parameters,
            seed=self.random_state,
            transforms=(
                "log2(raw intensities)",
                "QC-only fitting; original full-input log-mean centering "
                "includes all sample types, including Blank",
                "QC labels canonicalized to QC; non-QC labels retained",
                "exp2(corrected values)",
            ),
            allow_missing=True,
            allow_all_missing_input=True,
            defer_output_domain=True,
        )
        # The unchanged worker uses every supplied response in keepScale.
        # Correct for targets removed only from the worker's query domain.
        # The original input still defines Full centering; held-out validation
        # instead excludes held-out QC values and Blank intensities.
        # pandas 3.0 may return a read-only frame buffer. Restoring the
        # worker mean below updates this array in place.
        corrected_log_values = corrected_log.to_numpy(dtype=float, copy=True)
        reference_log = (
            np.log2(values[:, ~blank_all & ~heldout])
            if heldout.any()
            else np.log2(values[:, active])
        )
        center = np.nanmean(reference_log, axis=1)
        worker_center = np.nanmean(logged.to_numpy(dtype=float), axis=1)
        with np.errstate(over="ignore", invalid="ignore"):
            corrected_log_values += (center - worker_center)[:, None]
            corrected = np.exp2(corrected_log_values)
        invalid = ~np.isfinite(corrected) | (corrected <= 0)
        corrected[invalid] = np.nan
        self.diagnostics["invalid_raw_output_count"] = int(
            (
                invalid
                & np.isfinite(fit_values)
                & (fit_types != "Blank")[None, :]
            ).sum()
        )
        full_corrected = values.copy()
        full_corrected[:, active] = corrected
        full_corrected[:, ~active] = values[:, ~active]
        # All Blank output cells remain the raw observations, including
        # internal Blanks that were inside the QC support interval.
        full_corrected[:, blank_all] = values[:, blank_all]
        frame = pd.DataFrame(
            full_corrected,
            index=intensity_df.index,
            columns=intensity_df.columns,
        )
        frame.attrs.update(intensity_df.attrs)
        self.provenance["boundary_blank_policy"] = {
            "trimmed_count": int(boundary_blank.sum()),
            "restored_original_values": True,
            "indices": np.flatnonzero(boundary_blank).tolist(),
        }
        return {"MetaNorm-rLOESS corrected": (frame, None)}


def _run_metanorm_validation(
    engine,
    frame,
    batch,
    qc,
    order,
    sample_types,
    support_manifest,
    *,
    fold_ids=None,
    plan=None,
):
    """Bind a MetaNorm fitting callback to the common correction executor."""
    qc = np.asarray(qc, dtype=bool)
    types = (
        np.asarray(sample_types, dtype=str)
        if sample_types is not None
        else np.where(qc, "QC", "Sample")
    )
    execution = {}
    engine.diagnostics = {"execution": execution, "fit_records": {}}
    full_provenance = {}
    full_diagnostics = {}

    def fit_predict(context):
        manifest = support_manifest
        if not context.is_full and support_manifest is not None:
            manifest = dict(support_manifest)
            if "oof_eligible" in support_manifest:
                manifest["full_eligible"] = support_manifest["oof_eligible"]
        result = engine._fit_predict(
            frame,
            batch,
            context.training_qc,
            order,
            types,
            manifest,
            heldout_mask=context.held_out,
        )
        detail = {
            key: deepcopy(engine.diagnostics[key])
            for key in (
                "feature_batch_fits",
                "native_worker",
                "invalid_raw_output_count",
            )
            if key in engine.diagnostics
        }
        label = "full" if context.is_full else f"fold_{context.fold_id}"
        engine.diagnostics["fit_records"][label] = detail
        if context.is_full:
            full_provenance.update(deepcopy(engine.provenance))
            full_diagnostics.update(detail)
        return {stage: pair[0] for stage, pair in result.items()}

    result = run_correction_validation(
        frame,
        fit_predict,
        qc_mask=qc,
        fold_ids=fold_ids,
        blank_mask=types == "Blank",
        plan=plan,
        diagnostics=execution,
    )
    # The public provenance identifies the Full algorithm output; subsequent
    # folds have their own fit diagnostics and cannot overwrite that record.
    engine.provenance = full_provenance
    engine.diagnostics.update(full_diagnostics)
    available = any(pair[1] is not None for pair in result.values())
    engine.diagnostics["oof_available"] = available
    engine.provenance["oof_adapter"] = {
        "executor": "shared_correction_validation",
        "training": "QC-only; held-out QC relabelled Non-QC",
        "prediction": "original worker predicts retained target positions",
        "centering": "exclude held-out QC and Blank from restoring log mean",
        "full_kernel_unchanged": True,
    }
    return result
