"""Original TIGERr correction with the shared Full/held-out QC contract."""

from copy import deepcopy

import numpy as np
import pandas as pd
from joblib import effective_n_jobs

from ..r_backend import run_r_function
from .execution import run_correction_validation


_TIGER_CODE = r"""
function(mat, params) {
    values <- as.data.frame(t(mat))
    names(values) <- paste0("feature_", seq_len(ncol(values)))
    meta <- data.frame(sample_id=paste0("sample_", seq_len(nrow(values))),
                       sample_type=ifelse(params$qc, "QC", "Sample"),
                       batch=params$batch, stringsAsFactors=FALSE)
    training <- as.logical(params$qc)
    biological <- as.logical(params$biological)
    if (!any(training) || !any(biological))
        stop("TIGER requires training QC and biological samples.")
    train_num <- values[training,,drop=FALSE]
    study_num <- values[biological,,drop=FALSE]
    # The author's ranking-expansion loop requires at least five available
    # common predictors. Check this before entering the unchanged selector.
    qc_cor <- suppressWarnings(
        stats::cor(train_num, use="pairwise.complete.obs"))
    study_cor <- suppressWarnings(
        stats::cor(study_num, use="pairwise.complete.obs"))
    available <- is.finite(qc_cor) & is.finite(study_cor)
    diag(available) <- FALSE
    if (any(rowSums(available) < 5L))
        stop(
        "TIGER has a feature with fewer than five common finite predictors.")
    selected <- TIGERr::select_variable(
        train_num=train_num, test_num=study_num,
        selectVar_corMethod="pearson", selectVar_corUse="pairwise.complete.obs",
        selectVar_minNum=5L, selectVar_maxNum=10L, selectVar_batchWise=FALSE)
    targets <- TIGERr::compute_targetVal(
        QC_num=train_num, sampleType=rep("QC", sum(training)),
        targetVal_method="mean", targetVal_batchWise=FALSE,
        targetVal_removeOutlier=TRUE)
    # Freeze selection using real biological samples. The query also contains
    # QC so that Full and held-out precision can be assessed on corrected QC.
    result <- TIGERr::run_TIGER(
        test_samples=cbind(meta, values),
        train_samples=cbind(meta, values)[training,,drop=FALSE],
        col_sampleID="sample_id",
            col_sampleType="sample_type", col_batchID="batch",
        targetVal_external=targets, targetVal_method="mean",
        targetVal_batchWise=FALSE, targetVal_removeOutlier=TRUE,
        selectVar_external=selected,
        mtry_percent=seq(0.2, 0.8, 0.2), nodesize_percent=seq(0.2, 0.8, 0.2),
        ntree=500L, set_seed=params$seed, parallel.cores=params$workers)
    output <- t(as.matrix(result[names(values)]))
    attr(output, "pimqc_diagnostics") <- list(
        selected_predictor_counts=lengths(selected$wholeDataset),
        training_qc_count=sum(training),
            biological_selection_count=sum(biological),
        workers=params$workers, trees_per_forest=500L,
        internal_cv_folds=5L, correlation="pearson",
        order_predictor=FALSE, target="pooled QC mean with outlier removal")
    output
}
"""


class TIGERCorrector:
    """Fit TIGER corrections with shared Full/held-out QC execution."""

    def __init__(self, *, random_state, n_jobs=1, implementation="r"):
        """Configure the TIGER backend, random seed and worker count."""
        if implementation not in {"python", "r"}:
            raise ValueError("implementation must be 'python' or 'r'.")
        self.implementation = implementation
        self.random_state = int(random_state)
        self.n_jobs = int(n_jobs)
        self.provenance = {}
        self.diagnostics = {}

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
        """Correct intensities and compute held-out predictions when planned."""
        qc = np.asarray(qc_mask, dtype=bool)
        types = (
            np.asarray(sample_type_array, dtype=str)
            if sample_type_array is not None
            else np.where(qc, "QC", "Sample")
        )
        execution = {}
        records = {}
        full_provenance = {}
        self.diagnostics = {"execution": execution, "fit_records": records}

        def fit_predict(context):
            manifest = support_manifest
            if not context.is_full and support_manifest is not None:
                manifest = dict(support_manifest)
                manifest["full_eligible"] = support_manifest.get("oof_eligible")
            result = self._fit_predict(
                intensity_df,
                batch_array,
                context.training_qc,
                order_array,
                types,
                manifest,
                heldout_mask=context.held_out,
            )
            key = "full" if context.is_full else f"fold_{context.fold_id}"
            records[key] = deepcopy(self.provenance)
            if context.is_full:
                full_provenance.update(deepcopy(self.provenance))
            return {stage: pair[0] for stage, pair in result.items()}

        result = run_correction_validation(
            intensity_df,
            fit_predict,
            qc_mask=qc,
            fold_ids=fold_ids,
            blank_mask=types == "Blank",
            plan=plan,
            diagnostics=execution,
        )
        self.provenance = full_provenance
        return result

    def _fit_predict(
        self,
        frame,
        batch,
        qc,
        order,
        types,
        support_manifest,
        *,
        heldout_mask=None,
    ):
        values = frame.to_numpy(dtype=float, copy=True)
        batch = np.asarray(batch)
        qc = np.asarray(qc, dtype=bool)
        types = np.asarray(types, dtype=str)
        heldout = (
            np.zeros(values.shape[1], dtype=bool)
            if heldout_mask is None
            else np.asarray(heldout_mask, dtype=bool)
        )
        if any(
            x.shape != (values.shape[1],) for x in (batch, qc, types, heldout)
        ):
            raise ValueError(
                "TIGER metadata must align with all input samples."
            )
        active = types != "Blank"
        if (
            pd.isna(batch).any()
            or np.isinf(values[:, active]).any()
            or (values[:, active] <= 0).any()
        ):
            raise ValueError(
                "TIGER requires batch labels and positive finite observed "
                "intensities."
            )
        biological = active & ~qc & ~heldout
        output = values.copy()
        fit_frame = frame.loc[:, active]
        if self.implementation == "python":
            from .tiger_python import fit_tiger_python

            fitted, diagnostics = fit_tiger_python(
                fit_frame.to_numpy(float),
                batch[active],
                qc[active],
                biological[active],
                seed=self.random_state,
                n_jobs=min(effective_n_jobs(self.n_jobs), len(frame)),
            )
            corrected = pd.DataFrame(
                fitted, index=fit_frame.index, columns=fit_frame.columns
            )
            self.provenance = {
                "implementation": "python",
                "method": "TIGER",
                "function": "fit_tiger_python",
                "diagnostics": diagnostics,
                "parameters": {"seed": self.random_state},
                "warnings": [],
            }
        else:
            corrected, self.provenance = run_r_function(
                fit_frame,
                method="TIGER",
                package="TIGERr",
                function="TIGERr::run_TIGER",
                code=_TIGER_CODE,
                parameters={
                    "qc": qc[active].tolist(),
                    "biological": biological[active].tolist(),
                    "batch": batch[active].astype(str).tolist(),
                    "seed": self.random_state,
                    "workers": min(effective_n_jobs(self.n_jobs), len(frame)),
                },
                seed=self.random_state,
                transforms=(
                    "positive raw intensities; Blank excluded",
                    "training QC target and QC/biological predictor "
                    "selection frozen before query",
                    "original TIGERr temporary NA-to-zero handling; original "
                    "NA restored",
                    "original ensemble grid and five-fold internal validation",
                ),
                allow_missing=True,
                allow_all_missing_input=True,
                defer_output_domain=True,
            )
        output[:, active] = corrected.to_numpy(dtype=float)
        support = (support_manifest or {}).get("full_eligible")
        if isinstance(support, pd.DataFrame):
            for name in pd.unique(batch):
                key = name if name in support else str(name)
                supported = (
                    support[key]
                    .reindex(frame.index)
                    .fillna(False)
                    .to_numpy(bool)
                    if key in support
                    else np.zeros(len(frame), dtype=bool)
                )
                mask = (~supported)[:, None] & (batch == name)[None, :]
                output[mask] = values[mask]
        output[np.isnan(values)] = np.nan
        result = pd.DataFrame(output, index=frame.index, columns=frame.columns)
        result.attrs.update(frame.attrs)
        return {"TIGER corrected": (result, None)}
