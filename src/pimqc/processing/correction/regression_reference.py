"""Small rpy2 source adapters for correction reference kernels.

The adapter keeps the reference R implementations behind the same numerical
boundary used by native regression engines. It passes explicit masks, fold
training identities, random-forest defaults, and Blank policies into one
feature-wise R call, then returns a pandas matrix with provenance suitable for
the correction audit. It is deliberately a source adapter rather than a new
statistical method.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..r_backend import run_r_function


_CODE = r"""
function(mat, p) {
 out <- matrix(NA_real_, nrow(mat), ncol(mat), dimnames=dimnames(mat))
 if (p$method == "QC-RFSC") {
  # statTarget 1.40.0 does not export REGfit; it is the package's internal
  # worker used by shiftCor. Call that exact worker rather than reimplementing
  # randomForest in this adapter. REGfit returns corrected values (raw / fit),
  # so convert them back to the baseline prediction expected by pi-metaboqc.
  regfit <- get("REGfit", envir=asNamespace("statTarget"))
  if (identical(p$rfsc_mode, "statTarget-global")) {
   # statTarget::shiftCor does not pass its raw matrix directly to REGfit.
   # It first applies impute::impute.knn to the sample-by-feature matrix.
   # The direct REGfit adapter must reproduce that prerequisite when a
   # feature contains a missing QC; otherwise REGfit aborts with
   # "NA not permitted in response" before it can fit any other feature.
   # This is a temporary fitting matrix only. The Python caller retains the
   # original matrix and restores its missing/Blank output cells afterwards.
   if (anyNA(mat)) {
    imputed <- impute::impute.knn(t(mat), rowmax=0.99, colmax=0.99,
                                  maxp=15000)$data
    mat <- t(imputed)
    attr(out, "pimqc_diagnostics") <- list(
      adapter="statTarget::REGfit via shiftCor-compatible input",
      temporary_imputation=
          "impute::impute.knn on transposed sample-by-feature input",
      original_missingness="restored by pi-metaboqc after baseline prediction",
      imputed_cells=sum(is.na(mat)) == 0L)
   }
   idx <- order(p$order, seq_along(p$order))
   if (!isTRUE(p$train_qc[idx[1]]) ||
       !isTRUE(p$train_qc[idx[length(idx)]])) {
    stop("QC-RFSC statTarget-global requires QC at both sequence endpoints")
   }
   x <- mat[, idx, drop=FALSE]
   colnames(x) <- ifelse(p$train_qc[idx], paste0("QC_", idx), paste0("S_", idx))
   xfit <- if (nrow(x) == 1) rbind(x, x) else x
   corrected <- regfit(
    x=xfit, y=seq_along(idx), ntree=as.integer(p$rf_n_tree)
   )
   corrected <- corrected[seq_len(nrow(x)), , drop=FALSE]
   raw <- mat[, idx, drop=FALSE]
   baseline <- raw / corrected
   baseline[, p$blank[idx]] <- NA_real_
   out[, idx] <- baseline
   return(out)
  }
  for (b in unique(p$batch)) {
   all_idx <- which(p$batch == b)
   if (length(all_idx) < 4) next
   for (i in seq_len(nrow(mat))) {
    valid_train <- p$batch == b & p$train_qc & !p$blank &
                   is.finite(mat[i,]) & mat[i,] > 0
    if (sum(valid_train) < 4 || length(unique(p$order[valid_train])) < 4) next
   # REGfit identifies training QC columns from their names and requires the
   # first and last columns to be QC. Keep interior Blank/sample rows in the
   # ordered detached sequence, and restrict the call to the interval
   # bracketed by the first and last training QC. A held-out QC outside that
   # bracket remains unavailable in the experimental OOF wrapper rather than
   # being extrapolated.
   qidx <- which(valid_train)
   # REGfit uses column position as its predictor.  Sort the detached input
   # by the supplied injection order so that an input frame whose columns
   # were reordered still has the same acquisition sequence as statTarget.
   qord <- p$order[qidx]
   idx <- all_idx[p$order[all_idx] >= min(qord) &
                 p$order[all_idx] <= max(qord)]
   idx <- idx[order(p$order[idx], seq_along(idx))]
   # REGfit requires a QC column at both ends.  Trimming only the leading
   # and trailing non-QC observations preserves every interior Blank/sample
   # position while changing the positional predictor by at most a constant
   # translation, which leaves tree splits and predictions unchanged.
   qpos <- which(valid_train[idx])
   if (length(qpos) < 2) next
   idx <- idx[qpos[1]:qpos[length(qpos)]]
   x <- matrix(mat[i, idx], nrow=1)
   colnames(x) <- ifelse(valid_train[idx],
       paste0("QC_", idx), paste0("S_", idx))
   y <- data.frame(order=seq_along(idx))
   # statTarget's progress bar rejects a one-feature matrix (max == min).
   # The production dispatcher calls this adapter feature-wise, so add a
   # detached duplicate row solely to satisfy that package guard and discard
   # it immediately after the direct REGfit call.
   xfit <- if (nrow(x) == 1) rbind(x, x) else x
   corrected <- regfit(x=xfit, y=y, ntree=as.integer(p$rf_n_tree))
   corrected <- as.numeric(corrected[1, ])
   raw <- as.numeric(mat[i, idx])
   baseline <- rep(NA_real_, length(idx))
   good <- is.finite(raw) & is.finite(corrected) & corrected != 0
   baseline[good] <- raw[good] / corrected[good]
   baseline[p$blank[idx]] <- NA_real_
    out[i, idx] <- baseline
   }
  }
  return(out)
 }
 if (p$method == "QC-SVR") {
  # The input is a detached, KNN-completed matrix. Eligibility and training
  # masks were computed BEFORE completion, so missing QC never become donors.
  original_train <- matrix(p$feature_train_qc,nrow=nrow(mat),byrow=TRUE)
  for (b in unique(p$batch)) {
   bidx <- which(p$batch == b)
   patterns <- apply(original_train[,bidx,drop=FALSE], 1, paste0, collapse="")
   for (pattern in unique(patterns)) {
    features <- which(patterns == pattern)
    train_mask <- as.logical(original_train[features[1],])
    train <- bidx[train_mask[bidx]]
    if (length(train) < 4 || length(unique(p$order[train])) < 4) next
    lo <- min(p$order[train]); hi <- max(p$order[train])
    # Retain every interior acquisition position, including Blank and missing
    # QC placeholders. They are Subjects, never training QC. Only translate
    # coordinates; do not compress gaps after feature-specific NA handling.
    active <- bidx[p$order[bidx] >= lo & p$order[bidx] <= hi]
    active <- active[order(p$order[active], active)]
    train_active <- train_mask[active]
    if (all(train_active))
        stop("masscleaner QC-SVR requires Subject predictions")
    vals <- mat[features,active,drop=FALSE]
    sample_ids <- paste0("S_", active)
    feature_ids <- paste0("F_", features)
    dimnames(vals) <- list(feature_ids,sample_ids)
    sample_info <- data.frame(
      sample_id=sample_ids, class=ifelse(train_active,"QC","Subject"),
      batch=as.character(b),
      injection.order=p$order[active]-min(p$order[active])+1,
      stringsAsFactors=FALSE)
    object <- massdataset::create_mass_dataset(
      expression_data=as.data.frame(vals), sample_info=sample_info,
      variable_info=data.frame(variable_id=feature_ids,stringsAsFactors=FALSE))
    normalized <- masscleaner::normalize_data(
      object=object,method="svr",multiple=1,
      threads=min(as.integer(p$threads),length(features)))
    corrected <- as.matrix(massdataset::extract_expression_data(normalized))
    corrected <- corrected[feature_ids,sample_ids,drop=FALSE]
    anchors <- apply(vals[,train_active,drop=FALSE],1,median)
    baseline <- anchors * vals / corrected
    baseline[!is.finite(baseline)] <- NA_real_
    baseline[,p$blank[active]] <- NA_real_
    out[features,active] <- baseline
   }
  }
  attr(out,"pimqc_diagnostics") <- list(
    adapter="masscleaner-QC-SVR-KNN-compatible",
    fit="masscleaner::normalize_data(method='svr')",
    missing_input_policy=
        "training-donor KNN placeholders; original mask restored",
    coordinate_policy="preserve acquisition gaps; translation only",
    blank_policy="passthrough",oof_policy="original finite training QC only")
  return(out)
 }
 if (p$method == "QC-RLSC") {
  fit_records <- list()
  # statTarget 1.40.0 no longer ships QCRLSC (it was removed in 1.29.4).
  # The maintained CRAN implementation is qcrlscR 0.1.3, whose public
  # qc.rlsc() worker is the direct R reference used here.  The worker expects
  # samples as rows and features as columns, so the one-feature call below is
  # transposed back into the feature-by-sample contract after deriving the
  # fitted baseline from its divide-mode corrected output.
  if (!requireNamespace("qcrlscR", quietly=TRUE)) {
   stop("Required R package qcrlscR is unavailable")
  }
  for (b in unique(p$batch)) {
   target <- which(p$batch == b)
   # qcrlscR uses row position (1:length(y)) as its acquisition coordinate.
   # Present rows in injection order, then restore the original column order
   # when placing predictions into the feature-by-sample output matrix.
   target <- target[order(p$order[target], seq_along(target))]
   for (i in seq_len(nrow(mat))) {
    valid_train <- p$batch == b & p$train_qc & !p$blank &
                   is.finite(mat[i,]) & mat[i,] > 0
    record <- list(batch=as.character(b), feature_position=i-1L,
                   training_qc_count=sum(valid_train), status="unsupported",
                   error=NULL, warnings=character())
    if (sum(valid_train) < 4 || length(unique(p$order[valid_train])) < 4) {
     record$reason <- "fewer_than_four_valid_distinct_training_QCs"
     fit_records[[length(fit_records)+1L]] <- record
     next
    }
    # Held-out QCs are labelled as non-QC in OOF calls.  Their values remain
    # targets, but cannot enter qcrlscR's QC fit or centering mean.
    cls <- ifelse(
     valid_train[target], "QC",
     ifelse(p$blank[target], "Blank", "Sample")
    )
    dat <- data.frame(value=as.numeric(mat[i, target]))
    fit_error <- NULL
    fit_warnings <- character()
    corrected <- tryCatch(withCallingHandlers(
     qcrlscR::qc.rlsc(
      dat, cls, method="divide",
      opti=(p$span_selection == "gcv"),
      span=as.numeric(p$span), degree=as.integer(p$degree)
     ), warning=function(w) {
         fit_warnings <<- c(fit_warnings,conditionMessage(w))
     }),
     error=function(e) { fit_error <<- conditionMessage(e); NULL }
    )
    record$error <- fit_error
    record$warnings <- unique(fit_warnings)
    if (is.null(corrected)) {
     record$status <- "fit_failed"
     fit_records[[length(fit_records)+1L]] <- record
     next
    }
    raw <- as.numeric(mat[i, target])
    corrected <- as.numeric(corrected[, 1])
    qc_mean <- mean(mat[i, valid_train], na.rm=TRUE)
    observed <- !p$blank[target] & is.finite(raw) & raw > 0
    good <- observed & is.finite(corrected) & corrected > 0 &
            is.finite(qc_mean) & qc_mean > 0
    baseline <- rep(NA_real_, length(target))
    baseline[good] <- raw[good] * qc_mean / corrected[good]
    valid_baseline <- is.finite(baseline) & baseline > 0
    baseline[!valid_baseline] <- NA_real_
    record$invalid_baseline_count <- sum(observed & !valid_baseline)
    record$observed_target_count <- sum(observed)
    record$status <- if (!any(observed & valid_baseline)) "fit_failed" else
                     if (record$invalid_baseline_count > 0L) "partial" else "ok"
    if (record$invalid_baseline_count > 0L)
         record$reason <- "nonpositive_or_nonfinite_reference_output"
    fit_records[[length(fit_records)+1L]] <- record
    out[i, target] <- baseline
   }
  }
  attr(out,"pimqc_diagnostics") <- list(features=fit_records,
      output_scale="raw-intensity predicted baseline",
          invalid_baseline_policy="missing; never zero or passthrough")
  return(out)
 }
 stop("Unsupported R regression method")
 out
}
"""


def _complete_masscleaner_input(frame, batches, train_qc, blank, original_qc):
    """Detached KNN placeholders; no held-out QC or Blank donor leakage.

    SVR fits one response at a time. Filled values only satisfy mass_dataset's
    completeness requirement: feature-specific original QC masks exclude them
    from every fit, and original missing targets are restored after prediction.
    """
    from sklearn.impute import KNNImputer

    values = frame.to_numpy(dtype=float, copy=True)
    observed = np.isfinite(values) & (values > 0)
    temporary = np.where(observed, values, np.nan)
    feature_train = observed & train_qc[None, :] & ~blank[None, :]
    for batch in dict.fromkeys(np.asarray(batches).tolist()):
        positions = np.flatnonzero(np.asarray(batches) == batch)
        donor_mask = (train_qc | ~original_qc) & ~blank
        donors = positions[donor_mask[positions]]
        if not len(donors):
            continue
        active_features = np.any(np.isfinite(temporary[:, donors]), axis=1)
        if active_features.any():
            imputer = KNNImputer(
                n_neighbors=min(5, len(donors)), weights="uniform"
            )
            imputer.fit(temporary[np.ix_(active_features, donors)].T)
            filled = imputer.transform(
                temporary[np.ix_(active_features, positions)].T
            ).T
            temporary[np.ix_(active_features, positions)] = filled
        # All-empty features cannot enter a supported QC fit. A harmless
        # placeholder is needed only for completeness, never as model evidence.
        temporary[np.ix_(~active_features, positions)] = 1.0
    temporary[~np.isfinite(temporary)] = 1.0
    temporary[:, blank] = 1.0
    return pd.DataFrame(
        temporary, index=frame.index, columns=frame.columns
    ), feature_train


def predict_r_regression(
    frame: pd.DataFrame,
    batches,
    order,
    train_qc,
    blank,
    method: str,
    params: dict,
):
    """Call the installed source-adapted R reference kernel."""
    if method == "QC-RLSC":
        package = "qcrlscR"
        function = "qcrlscR::qc.rlsc"
    elif method == "QC-RFSC":
        package = "statTarget"
        function = "statTarget::REGfit (internal shiftCor worker)"
    else:
        package = "masscleaner"
        function = (
            "masscleaner::normalize_data(method='svr') / "
            "massdataset::create_mass_dataset"
        )
    batches = np.asarray(batches)
    train_qc = np.asarray(train_qc, dtype=bool)
    blank = np.asarray(blank, dtype=bool)
    original = frame
    feature_train = None
    if method == "QC-SVR":
        expected = {
            "svr_kernel": "rbf",
            "svr_c": 1.0,
            "svr_gamma": 1.0,
            "svr_epsilon": 0.1,
        }
        differences = {
            key: params[key]
            for key, value in expected.items()
            if key in params and params[key] != value
        }
        if differences:
            raise ValueError(
                "masscleaner::normalize_data(svr) uses fixed e1071 defaults "
                f"{expected}; unsupported overrides: {differences}"
            )
        original_qc = np.asarray(
            params.get("_original_qc_mask", train_qc), dtype=bool
        )
        if original_qc.shape != train_qc.shape:
            raise ValueError(
                "Original QC identities must align with regression columns."
            )
        frame, feature_train = _complete_masscleaner_input(
            frame, batches, train_qc, blank, original_qc
        )
    elif method == "QC-RFSC":
        unsupported = (
            int(params.get("rf_min_samples_leaf", 1)) != 1
            or int(params.get("rf_min_samples_split", 6)) != 6
            or not bool(params.get("rf_bootstrap", True))
            or params.get("rf_max_features", 1.0) != 1.0
        )
        if unsupported:
            raise ValueError(
                "statTarget REGfit exposes ntree only; nodesize=5, "
                "bootstrap=True, one predictor must retain reference defaults."
            )
    elif (
        method == "QC-RLSC"
        and params.get("rlsc_span_selection", "gcv") == "gcv"
    ):
        span_range = tuple(params.get("rlsc_span_range", (0.05, 0.95)))
        tolerance = float(
            params.get("rlsc_gcv_tolerance", np.finfo(float).eps ** 0.25)
        )
        if (
            span_range != (0.05, 0.95)
            or tolerance != np.finfo(float).eps ** 0.25
        ):
            raise ValueError(
                "qcrlscR::qc.rlsc fixes GCV range=(.05,.95) and optimizer "
                "tolerance=double.eps**.25; custom values are Python-only."
            )
    elif method != "QC-RLSC":
        raise ValueError(f"Unsupported R regression method: {method}")
    import os

    # masscleaner creates a fresh BiocParallel cluster inside every
    # normalize_data() call. On Windows this is a PSOCK cluster, so using all
    # cores for the small feature groups produced by the feature-specific
    # missingness adapter is often much slower than one worker. Keep the
    # package's parallel option available when callers explicitly set
    # ``r_threads``; otherwise use the measured Windows-safe default.
    if method == "QC-SVR" and "r_threads" not in params:
        configured_threads = (
            1 if os.name == "nt" else int(params.get("n_jobs", -1))
        )
    else:
        configured_threads = int(
            params.get("r_threads", params.get("n_jobs", -1))
        )
    threads = (
        (os.cpu_count() or 1)
        if configured_threads < 0
        else max(1, configured_threads)
    )
    result, provenance = run_r_function(
        frame,
        method=method,
        package=package,
        function=function,
        code=_CODE,
        parameters={
            "batch": np.asarray(batches).astype(str).tolist(),
            "order": np.asarray(order, float).tolist(),
            "train_qc": np.asarray(train_qc, bool).tolist(),
            "blank": np.asarray(blank, bool).tolist(),
            "method": method,
            "kernel": "radial"
            if params.get("svr_kernel", "rbf") == "rbf"
            else params.get("svr_kernel", "linear"),
            "cost": float(params.get("svr_c", 1.0)),
            "gamma": float(params.get("svr_gamma", 1.0)),
            "epsilon": float(params.get("svr_epsilon", 0.1)),
            "degree": int(
                params.get("loess_degree", params.get("rlsc_loess_degree", 2))
            ),
            "span_selection": str(params.get("rlsc_span_selection", "gcv")),
            "span": float(params.get("loess_span", 0.75)),
            "rf_n_tree": int(params.get("rf_n_tree", 500)),
            "rf_min_samples_leaf": int(params.get("rf_min_samples_leaf", 1)),
            "rf_min_samples_split": int(params.get("rf_min_samples_split", 6)),
            "rf_bootstrap": bool(params.get("rf_bootstrap", True)),
            "rfsc_mode": str(params.get("rfsc_mode", "batch")),
            "threads": threads,
            "threads_requested": configured_threads,
            "threads_policy": (
                "windows_default_single_worker_for_repeated_masscleaner_calls"
                if method == "QC-SVR"
                and "r_threads" not in params
                and os.name == "nt"
                else "explicit_or_platform_default"
            ),
            "feature_train_qc": feature_train.ravel().tolist()
            if feature_train is not None
            else [],
        },
        seed=int(
            params.get("model_seed")
            if params.get("model_seed") is not None
            else params.get("global_seed", 42)
        ),
        allow_missing=True,
        allow_all_missing_input=True,
        defer_output_domain=True,
        transforms=(
            "training-QC-only source adapter",
            "Blank passthrough",
            "original missingness retained",
        ),
    )

    if method == "QC-RLSC":
        for record in provenance.get("diagnostics", {}).get("features", []):
            record["feature"] = str(
                original.index[int(record["feature_position"])]
            )
    if method == "QC-SVR":
        # The adapter returns a baseline. Missing original observations must
        # remain missing even though the temporary mass_dataset was complete.
        original_values = original.to_numpy(dtype=float)
        result = result.mask(
            ~np.isfinite(original_values) | (original_values <= 0)
        )
        result.loc[:, blank] = np.nan
    return result, provenance
