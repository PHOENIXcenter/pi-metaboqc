"""Original MetaNorm GAM references, with a QC-only comparison profile.

The original multi-batch worker is retained: splitting calls by batch would
change its basis-dimension heuristic.  The package defaults to fitting all
samples; this explicitly declared QC-only profile instead matches the other
QC-guided correction candidates. It is not the authors' recommended complete
QC+sample workflow. Shared held-out validation reuses that same profile.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from joblib import effective_n_jobs

from ..r_backend import run_r_function
from .metanorm import _run_metanorm_validation


_GAM_CODE = r"""
function(mat, params) {
    worker <- function(i, mat, params) {
        warnings <- character()
        error <- NULL
        fit <- tryCatch(withCallingHandlers(
            metanorm::metanormWorker(
                raw=unname(mat[i,]), order=params$order,
                keepScale=TRUE, QConly=TRUE, QCcheck=FALSE,
                QCcheckp=0.1, changepoints=FALSE,
                type=params$type, batch=factor(params$batch),
                batchwise=TRUE, weights=params$weights,
                model=params$model, k=params$k, cv="GCV",
                plotdir=NULL, plottype="pdf", i=i
            ), warning=function(w) {
                warnings <<- c(warnings, conditionMessage(w))
                invokeRestart("muffleWarning")
            }), error=function(e) {error <<- conditionMessage(e); NULL})
        if (is.null(fit)) fit <- rep(NA_real_, ncol(mat))
        list(values=as.numeric(fit), diagnostics=list(
            feature_position=i-1L, error=error, warnings=unique(warnings),
            status=if(is.null(error)) "ok" else "fit_failed"))
    }
    started <- proc.time()[["elapsed"]]
    workers <- min(as.integer(params$workers), nrow(mat))
    if (workers > 1L) {
        cl <- parallel::makePSOCKcluster(workers)
        on.exit(parallel::stopCluster(cl), add=TRUE)
        libs <- .libPaths()
        parallel::clusterCall(cl, function(libs) {
            .libPaths(libs)
            loadNamespace("metanorm")
            NULL
        }, libs)
        ready <- proc.time()[["elapsed"]]
        fits <- parallel::parLapplyLB(cl, seq_len(nrow(mat)), worker,
                                      mat=mat, params=params)
    } else {
        ready <- proc.time()[["elapsed"]]
        fits <- lapply(seq_len(nrow(mat)), worker, mat=mat, params=params)
    }
    finished <- proc.time()[["elapsed"]]
    out <- do.call(rbind, lapply(fits, `[[`, "values"))
    attr(out, "pimqc_diagnostics") <- list(
        features=lapply(fits, `[[`, "diagnostics"),
        workers=workers, cluster_startup_seconds=ready-started,
        worker_fit_seconds=finished-ready,
        profile="QC-only; not the recommended all-sample/QCcheck profile")
    out
}
"""


class MetanormGAMCorrector:
    """Fit MetaNorm GAM corrections with shared Full/OOF execution."""

    def __init__(
        self,
        *,
        model: str,
        random_state: int,
        n_jobs: int = -1,
        implementation: str = "r",
    ) -> None:
        """Select the GAM worker and store the seed and parallelism settings."""
        if model not in {"tGAM", "rGAM"}:
            raise ValueError("MetaNorm GAM model must be 'tGAM' or 'rGAM'.")
        if implementation not in {"python", "r"}:
            raise ValueError("implementation must be 'python' or 'r'.")
        self.implementation = implementation
        self.model = model
        self.method = f"MetaNorm-{model}"
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.provenance: dict[str, Any] = {}
        self.diagnostics: dict[str, Any] = {}

    def fit_transform(
        self,
        intensity_df,
        batch_array,
        qc_mask,
        order_array,
        sample_type_array=None,
        support_manifest=None,
        *,
        fold_ids=None,
        plan=None,
    ):
        """Fit the QC-guided GAM and evaluate held-out predictions on shared
        folds.
        """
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
        intensity_df,
        batch_array,
        qc_mask,
        order_array,
        sample_type_array,
        support_manifest,
        *,
        heldout_mask=None,
    ):
        values = intensity_df.to_numpy(dtype=float, copy=True)
        batch = np.asarray(batch_array)
        qc = np.asarray(qc_mask, dtype=bool)
        order = np.asarray(order_array, dtype=float)
        types = (
            np.asarray(sample_type_array, dtype=str)
            if sample_type_array is not None
            else np.where(qc, "QC", "Sample")
        )
        if any(
            x.shape != (values.shape[1],) for x in (batch, qc, order, types)
        ):
            raise ValueError("MetaNorm metadata must align with all samples.")
        if pd.isna(batch).any() or not np.isfinite(order).all():
            raise ValueError("MetaNorm requires finite order and batch labels.")
        heldout = (
            np.zeros(values.shape[1], dtype=bool)
            if heldout_mask is None
            else np.asarray(heldout_mask, bool)
        )
        if heldout.shape != qc.shape:
            raise ValueError("Held-out mask must align with all samples.")
        active = types != "Blank"
        x = values[:, active]
        if np.isinf(x).any() or (x <= 0).any():
            raise ValueError(
                f"{self.method} requires positive raw intensities."
            )

        support = (support_manifest or {}).get("full_eligible")
        eligible = np.zeros(values.shape, dtype=bool)
        for name in pd.unique(batch):
            cols = (batch == name) & active
            if isinstance(support, pd.DataFrame):
                key = name if name in support else str(name)
                rows = (
                    support[key]
                    .reindex(intensity_df.index)
                    .fillna(False)
                    .to_numpy(bool)
                    if key in support
                    else np.zeros(len(intensity_df), bool)
                )
            else:
                valid_qc = np.isfinite(values[:, cols & qc])
                rows = valid_qc.sum(axis=1) >= 4
                rows &= np.array(
                    [
                        np.unique(order[cols & qc][ok]).size >= 4
                        for ok in valid_qc
                    ]
                )
            eligible[:, cols] = rows[:, None]
        row_ids = np.flatnonzero(eligible.any(axis=1))
        output = values.copy()
        output[eligible] = np.nan
        if row_ids.size:
            raw_log = np.log2(x[row_ids])
            worker_log = raw_log.copy()
            worker_log[~eligible[row_ids][:, active]] = np.nan
            # Keep all original batch labels, including all-NA unsupported
            # blocks. This preserves the source's multi-batch k.batch branch.
            frame = pd.DataFrame(
                worker_log,
                index=intensity_df.index[row_ids],
                columns=intensity_df.columns[active],
            )
            workers = min(effective_n_jobs(self.n_jobs), len(row_ids))
            parameters = {
                "model": self.model,
                "order": order[active].tolist(),
                "batch": batch[active].astype(str).tolist(),
                "type": np.where(qc[active], "QC", "Non-QC").tolist(),
                "weights": [1.0] * int(active.sum()),
                "k": min(int((active & ~heldout).sum()) * 0.9, 10),
                "gam.k": 10,
                "gam.frac": 0.9,
                "QConly": True,
                "QCcheck": False,
                "batchwise": True,
                "keepScale": True,
                "changepoints": False,
                "workers": workers,
            }
            if self.implementation == "python":
                from .gam_python import fit_metanorm_gam_python

                fitted, diagnostics = fit_metanorm_gam_python(
                    worker_log,
                    order[active],
                    batch[active],
                    qc[active],
                    self.model,
                    parameters["k"],
                    n_jobs=workers,
                )
                corrected = pd.DataFrame(
                    fitted, index=frame.index, columns=frame.columns
                )
                self.provenance = {
                    "implementation": "python",
                    "method": self.method,
                    "parameters": parameters,
                    "diagnostics": diagnostics,
                    "warnings": [],
                    "function": "fit_metanorm_gam_python",
                }
            else:
                corrected, self.provenance = run_r_function(
                    frame,
                    method=self.method,
                    package="metanorm",
                    function="metanorm::metanormWorker",
                    code=_GAM_CODE,
                    parameters=parameters,
                    seed=self.random_state,
                    transforms=(
                        "log2(raw intensities)",
                        "QC-only original GAM worker; Blank excluded",
                        "unsupported feature-Batch blocks excluded from fit",
                        "global observed non-Blank log2 mean centering",
                        "exp2(corrected values)",
                    ),
                    allow_missing=True,
                    allow_all_missing_input=True,
                    defer_output_domain=True,
                )
            # keepScale in the original worker sees all supplied responses.
            # Remove that center before restoring a reference which excludes
            # held-out QC. Full retains its original all-nonblank center.
            reference_log = raw_log[:, ~heldout[active]]
            shift = np.nanmean(reference_log, axis=1) - np.nanmean(
                worker_log, axis=1
            )
            with np.errstate(over="ignore", invalid="ignore"):
                raw_corrected = np.exp2(
                    corrected.to_numpy(float) + shift[:, None]
                )
            raw_corrected[
                ~np.isfinite(raw_corrected) | (raw_corrected <= 0)
            ] = np.nan
            replacement = output[row_ids][:, active]
            mask = eligible[row_ids][:, active]
            replacement[mask] = raw_corrected[mask]
            output[np.ix_(row_ids, np.flatnonzero(active))] = replacement
            self.diagnostics["native_worker"] = self.provenance.get(
                "diagnostics", {}
            )
        else:
            self.provenance = {
                "implementation": self.implementation,
                "method": self.method,
                "package": "metanorm",
                "function": "metanorm::metanormWorker",
                "warnings": [],
                "parameters": {"model": self.model},
            }
        output[np.isnan(values)] = np.nan
        self.provenance["comparison_profile"] = (
            "QC-only (QConly=TRUE, QCcheck=FALSE); differs from "
            "author-recommended "
            "QC+sample normalization with QCcheck=TRUE"
        )
        self.provenance["support_policy"] = (
            "unsupported feature-Batch passthrough; Blank raw"
        )
        self.provenance["centering_policy"] = (
            "global observed non-Blank log2 mean"
        )
        result = pd.DataFrame(
            output, index=intensity_df.index, columns=intensity_df.columns
        )
        result.attrs.update(intensity_df.attrs)
        return {f"{self.method} corrected": (result, None)}
