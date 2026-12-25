"""Held-out QC validation around the pinned, user-supplied SERRF source.

The upstream function has no prediction API. A ranger hook records its fitted
models and QC predictor scales without changing any returned model. Validation
QCs are never supplied to the upstream fit, correlations, or alignment. Their
correction uses R prediction and the fold's fitted QC alignment factor. This
is a pi-metaboqc validation adapter, not an upstream SERRF OOF implementation.
No upstream function body is redistributed in this module.
Shared runtime adapters repair NA-unsafe subscripts and adapt the per-forest
seed to random_state without editing the verified source.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from ..r_backend import run_r_function
from .execution import execute_oof_folds
from .serrf_r_missing import (
    NA_SAFE_SUBSCRIPTS,
    RUNTIME_FIXES,
    supported_serrf_features,
)


_VALIDATE_SOURCE = """
function(mat, params) {
    old_threads <- Sys.getenv("R_RANGER_NUM_THREADS", unset=NA_character_)
    old_options <- options(ranger.num.threads=as.integer(params$n_jobs))
    Sys.setenv(R_RANGER_NUM_THREADS=as.character(params$n_jobs))
    on.exit({
        options(old_options)
        if (is.na(old_threads)) Sys.unsetenv("R_RANGER_NUM_THREADS")
        else Sys.setenv(R_RANGER_NUM_THREADS=old_threads)
    }, add=TRUE)
    extract <- __EXTRACT_FUNCTION__
    definition <- extract(__SOURCE_TEXT__, params$effective_model_seed)
    repair_subscripts <- __NA_SAFE_SUBSCRIPTS__
    definition <- repair_subscripts(definition)
    records <- new.env(parent=emptyenv())
    env <- new.env(parent=asNamespace("stats"))
    env$boxplot.stats <- grDevices::boxplot.stats
    env$withProgress <- function(message, value, expr, ...) {
        eval(substitute(expr), envir=parent.frame())
    }
    env$incProgress <- function(...) invisible(NULL)
    env$ranger <- function(...) {
        state <- parent.frame()
        model <- ranger::ranger(..., num.trees=as.integer(params$n_estimators),
                                num.threads=as.integer(params$n_jobs))
        selected <- state$sel_var[!state$train_NA_index]
        selected <- selected[state$good_column]
        qc <- state$train.index_current_batch == "qc"
        predictors <- state$e_current_batch[selected, qc, drop=FALSE]
        response <- state$e_current_batch[state$j, qc]
        key <- paste(state$j, state$current_batch, sep="::")
        records[[key]] <- list(
            model=model, selected=selected,
            centers=rowMeans(predictors),
            scales=apply(predictors, 1L, stats::sd),
            response=response, response_center=mean(response),
            training_data=state$train_data,
            columns=colnames(state$train_data)[-1L]
        )
        model
    }
    adapted <- eval(definition, envir=env)
    training <- as.logical(params$training_qc)
    held_out <- as.logical(params$held_out_qc)
    sample <- !as.logical(params$qc)
    arrangement <- c(which(training), which(sample))
    fitted <- adapted(
        train=mat[, training, drop=FALSE],
        target=mat[, sample, drop=FALSE],
        num=as.integer(params$n_correlated_features),
        batch.=factor(params$batch[arrangement]),
        time.=params$order[arrangement],
        sampleType.=ifelse(training[arrangement], "qc", "sample"),
        minus=FALSE, cl=NULL
    )
    output <- matrix(NA_real_, nrow=nrow(mat), ncol=ncol(mat))
    training_batches <- params$batch[training]
    for (batch in unique(params$batch[held_out])) {
        query <- which(held_out & params$batch == batch)
        fitted_indices <- which(training_batches == batch)
        for (feature in seq_len(nrow(mat))) {
            key <- paste(feature, batch, sep="::")
            if (!exists(key, envir=records, inherits=FALSE)) next
            fit <- records[[key]]
            # Extra predictions run after the upstream fit finishes,
            # so they cannot advance RNG before upstream random repairs.
            baseline_train <- as.numeric(stats::predict(
                fit$model, data=fit$training_data)$predictions)
            baseline_train <- baseline_train + fit$response_center
            ratio <- fit$response / baseline_train
            aligned <- fitted$normed_train[feature, fitted_indices]
            good <- is.finite(baseline_train) & baseline_train > 0 &
                is.finite(ratio) & ratio > 0 &
                is.finite(aligned) & aligned > 0
            if (sum(good) < 2L) next
            # All un-repaired training QCs share one alignment scalar.
            # Reject random upstream repairs instead of learning from them.
            factors <- aligned[good] / ratio[good]
            factor <- stats::median(factors)
            if (!is.finite(factor) || factor <= 0 ||
                any(abs(factors / factor - 1) > 1e-7)) next
            predictors <- t(mat[fit$selected, query, drop=FALSE])
            predictors <- sweep(predictors, 2L, fit$centers, "-")
            predictors <- sweep(predictors, 2L, fit$scales, "/")
            valid_query <- apply(is.finite(predictors), 1L, all) &
                is.finite(mat[feature, query])
            if (!any(valid_query)) next
            valid_indices <- query[valid_query]
            newdata <- as.data.frame(predictors[valid_query, , drop=FALSE])
            colnames(newdata) <- fit$columns
            baseline <- as.numeric(stats::predict(fit$model, data=newdata)$
                predictions) + fit$response_center
            valid <- is.finite(baseline) & baseline > 0
            output[feature, valid_indices[valid]] <-
                mat[feature, valid_indices[valid]] / baseline[valid] * factor
        }
    }
    output
}
"""


def validate_serrf_qcs(
    data: pd.DataFrame,
    full: pd.DataFrame,
    *,
    source: str,
    extractor: str,
    parameters: dict[str, Any],
    batches: np.ndarray,
    qc: np.ndarray,
    cv_folds: int,
    random_state: int,
    cv_strategy: str = "random",
    fold_ids: np.ndarray | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    """Refit the seed/index-adapted R kernel, retaining failed-fold evidence."""
    folds = (
        np.full(len(qc), -1, dtype=int)
        if fold_ids is None
        else np.asarray(fold_ids)
    )
    if folds.shape != qc.shape or folds.dtype.kind not in "iu":
        raise ValueError("SERRF R fold_ids must be aligned integers.")
    if not np.any(folds >= 0):
        return None
    oof = full.mask(data.isna())
    oof.loc[:, qc] = np.nan
    code = (
        _VALIDATE_SOURCE.replace("__EXTRACT_FUNCTION__", extractor)
        .replace("__SOURCE_TEXT__", json.dumps(source, ensure_ascii=True))
        .replace("__NA_SAFE_SUBSCRIPTS__", NA_SAFE_SUBSCRIPTS)
    )
    fold_records: list[dict[str, Any]] = []
    provenance_records: list[dict[str, Any]] = []
    values = data.to_numpy(dtype=float)
    execution = {}
    records = {}

    def record_factory(fold):
        record = {
            "fold": fold,
            "training_qc_indices": np.flatnonzero(
                qc & (folds != fold)
            ).tolist(),
            "held_out_qc_indices": np.flatnonzero(
                qc & (folds == fold)
            ).tolist(),
        }
        records[fold] = record
        return record

    def predict_fold(fold):
        held_out = qc & (folds == fold)
        training = qc & ~held_out
        record = records[fold]
        supported, support = supported_serrf_features(
            data,
            batches,
            training | ~qc,
            parameters["n_correlated_features"],
        )
        record.update(support)
        prediction = pd.DataFrame(
            np.nan, index=data.index, columns=data.columns
        )
        labels = pd.unique(batches)
        support_masks = np.asarray(
            [
                np.sum(
                    np.isfinite(values[:, training & (batches == b)])
                    & (values[:, training & (batches == b)] > 0),
                    axis=1,
                )
                >= 4
                for b in labels
            ]
        ).T
        groups = {}
        for feature in np.flatnonzero(supported):
            groups.setdefault(tuple(support_masks[feature]), []).append(feature)
        group_provenance = []
        for mask, features in groups.items():
            eligible_batches = labels[np.asarray(mask, dtype=bool)]
            active = np.isin(batches, eligible_batches)
            if not active.any():
                continue
            observed_training = training & active
            local_data = data.loc[supported, active]
            local_qc = qc[active]
            local_train = observed_training[active]
            local_test = held_out[active]
            if not local_test.any():
                continue
            params = {
                **parameters,
                "qc": local_qc.tolist(),
                "batch": batches[active].astype(str).tolist(),
                "order": np.asarray(
                    parameters.get("order", np.arange(len(qc)))
                )[active].tolist(),
                "original_model_seed": 1,
                "effective_model_seed": random_state,
                "n_jobs": parameters.get("n_jobs", 1),
                "n_estimators": parameters.get("n_estimators", 500),
                "model_seed_policy": "explicit source-mode forest seed",
                "training_qc": local_train.tolist(),
                "held_out_qc": local_test.tolist(),
                "validation_fold": fold,
            }
            result, provenance = run_r_function(
                local_data,
                method="SERRF",
                package="ranger",
                function="pi-metaboqc::serrfR held-out QC adapter",
                code=code,
                parameters=params,
                seed=random_state,
                allow_all_missing_input=True,
                defer_output_domain=True,
                transforms=(
                    "source repairs within training QC and real Sample "
                    "inputs; original support fixed",
                    "held-out QC excluded from fit, internal repair, and "
                    "alignment",
                    "ranger model prediction with fitted QC scales and "
                    "alignment",
                    "missing held-out responses/predictors remain missing; "
                    "no validation repair",
                ),
            )
            names = data.index[features]
            columns = data.columns[active & held_out]
            prediction.loc[names, columns] = result.loc[names, columns]
            provenance["input_support"] = support
            provenance["runtime_fixes"] = list(RUNTIME_FIXES)
            provenance["response_feature_ids"] = [str(value) for value in names]
            provenance["training_qc_ids"] = [
                str(value) for value in data.columns[observed_training]
            ]
            group_provenance.append(provenance)
        held_prediction = prediction.loc[:, held_out].to_numpy().copy()
        eligible = np.isfinite(values[:, held_out]) & (values[:, held_out] > 0)
        held_prediction[~eligible] = np.nan
        retained = (
            np.isfinite(held_prediction) & (held_prediction > 0) & eligible
        )
        record.update(
            status="completed"
            if eligible.any() and retained.sum() == eligible.sum()
            else "degraded",
            finite_held_out_cells=int(np.isfinite(held_prediction).sum()),
            total_held_out_cells=int(held_prediction.size),
            eligible_held_out_cells=int(eligible.sum()),
            retained_eligible_cells=int(retained.sum()),
        )
        provenance_records.extend(group_provenance)
        return held_prediction

    def accept_fold(fold, prediction):
        oof.loc[:, qc & (folds == fold)] = prediction

    fold_records = execute_oof_folds(
        folds,
        predict_fold,
        accept_fold=accept_fold,
        record_factory=record_factory,
        diagnostics=execution,
    )
    for record in fold_records:
        detail = records.get(record["fold_id"], {})
        if record["status"] != "failed":
            record.update(detail)
        else:
            record["error"] = record.get("reason", "OOF fold failed")
    held_out_values = oof.loc[:, qc].to_numpy(dtype=float)
    coverage = float(np.isfinite(held_out_values).sum()) / max(
        1, held_out_values.size
    )
    eligible = np.isfinite(values[:, qc]) & (values[:, qc] > 0)
    retained = np.isfinite(held_out_values) & (held_out_values > 0) & eligible
    eligible_coverage = float(retained.sum()) / max(1, int(eligible.sum()))
    diagnostics = {
        "execution": execution,
        "validation_backend": "pi-metaboqc R/ranger held-out-QC adapter",
        "cv_strategy": cv_strategy,
        "validation": (
            "within-batch held-out QCs; seed/index-adapted R source refitted "
            "without "
            "held-out QCs; training-only QC selection, scaling, response "
            "and alignment; biological cohort remains transductive"
        ),
        "fold_assignments": folds.tolist(),
        "effective_folds_by_batch": {
            str(batch): int(
                np.unique(folds[(batches == batch) & (folds >= 0)]).size
            )
            for batch in pd.unique(batches)
        },
        "qc_oof_value_coverage": coverage,
        "qc_oof_eligible_value_coverage": eligible_coverage,
        "qc_oof_coverage_denominator": "all non-Blank QC intensity cells",
        "qc_oof_eligible_coverage_denominator": (
            "original positive finite non-Blank QC intensity cells"
        ),
        "folds": fold_records,
        "status": "ok" if eligible_coverage == 1.0 else "degraded",
        "differences_from_author": [
            "per-forest set.seed(1) adapted at runtime to random_state",
            "upstream has no held-out QC prediction API",
            "fitted ranger models/scales captured without altering fit",
            "validation does not apply random repairs to held-out output",
        ],
    }
    return oof, diagnostics, provenance_records
