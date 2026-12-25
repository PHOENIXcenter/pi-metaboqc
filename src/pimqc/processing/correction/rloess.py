"""QC-only MetaNorm rLOESS semantics with native and R LOESS kernels.

Both implementations use log2 intensities, batchwise quadratic symmetric
LOESS, the fANCOVA GCV criterion and continuous span optimization. The stage
adapter excludes Blank from centering and preserves its input values. Held-out
QC values never enter span selection, fitting, or centering. Predictions
outside training-QC support remain missing, including boundary-QC OOF values.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from joblib.externals.loky import ProcessPoolExecutor
from scipy.optimize import minimize_scalar

from ...constants import DEFAULT_RANDOM_SEED
from ..r_backend import run_r_function
from .rloess_kernel import SVD_RCOND, LocalFit, fit_local, window
from .execution import run_full_fit, execute_oof_folds, run_oof_validation


_OPTIMIZE_TOL = np.finfo(float).eps ** 0.25


class RLOESSModel:
    """Native LOESS fit/predict with training-only fANCOVA span selection."""

    def __init__(
        self,
        *,
        span_selection: str = "gcv",
        span: float = 0.75,
        iterations: int = 4,
    ) -> None:
        """Store the span-selection and robust-iteration settings for
        fitting.
        """
        self.span_selection = span_selection
        self.span = span
        self.iterations = iterations

    def fit(self, x: np.ndarray, y: np.ndarray) -> RLOESSModel:
        """Choose a window on finite training QCs, then retain its surface."""
        valid = np.isfinite(x) & np.isfinite(y)
        self.x_ = np.asarray(x, dtype=float)[valid]
        self.y_ = np.asarray(y, dtype=float)[valid]
        n = len(self.x_)
        if n < 5 or np.unique(self.x_).size < 4:
            raise ValueError("rLOESS needs five QCs at four distinct orders.")
        if self.iterations < 1 or not 0 < self.span <= 1:
            raise ValueError("rLOESS needs 0 < span <= 1 and iterations >= 1.")
        if self.span_selection == "gcv" and n < 6:
            raise ValueError("GCV requires at least six training QCs.")

        # The objective is constant for a given neighbourhood size and
        # leaf capacity. Never share fits between features, batches or folds.
        cache: dict[tuple[int, int], tuple[LocalFit, float] | None] = {}
        penalty = np.finfo(float).max

        def objective(span: float) -> float:
            key = window(n, span)
            if key not in cache:
                cache[key] = None
                if key[0] >= 3:
                    try:
                        fit = fit_local(self.x_, self.y_, *key, self.iterations)
                    except (ValueError, np.linalg.LinAlgError):
                        return penalty
                    df = n - fit.trace
                    if df != 0:
                        cost = n * (fit.sse / (n - 1)) / df**2
                        if np.isfinite(cost):
                            cache[key] = fit, cost
            trial = cache[key]
            return penalty if trial is None else trial[1]

        def supported(trial: tuple[LocalFit, float] | None) -> bool:
            # The reference evaluates rank-deficient windows during search.
            # A delivered fit additionally needs data at every final vertex.
            return (
                trial is not None
                and trial[0].has_support
                and trial[0].trace < n - 1e-8
            )

        self.restricted_search_ = False
        if self.span_selection == "gcv":
            # R optimize maps nonfinite costs to DBL_MAX. Small trial
            # windows can affect the path even when they cannot be retained.
            with np.errstate(over="ignore", invalid="ignore"):
                result = minimize_scalar(
                    objective,
                    bounds=(0.05, 0.95),
                    method="bounded",
                    options={"xatol": _OPTIMIZE_TOL},
                )
            if not result.success:
                raise ValueError("No estimable rLOESS GCV span was found.")
            self.span_ = float(result.x)
            # For sparse folds the unrestricted optimum can be an
            # interpolating trial or have fewer than five neighbours.
            # Search the admissible interval on these training QCs only.
            key = window(n, self.span_)
            trial = cache.get(key)
            if key[0] < 5 or not supported(trial):
                self.restricted_search_ = True

                def admissible(span: float) -> float:
                    cost = objective(span)
                    candidate = cache[window(n, span)]
                    if not supported(candidate):
                        return penalty
                    return cost

                with np.errstate(over="ignore", invalid="ignore"):
                    result = minimize_scalar(
                        admissible,
                        bounds=(max(0.05, 5 / n), 0.95),
                        method="bounded",
                        options={"xatol": _OPTIMIZE_TOL},
                    )
                if not result.success or result.fun == penalty:
                    raise ValueError("No admissible rLOESS GCV span was found.")
                self.span_ = float(result.x)
        else:
            self.span_ = float(self.span)
        key = window(n, self.span_)
        if key[0] < 5:
            raise ValueError("Quadratic LOESS needs five span neighbours.")
        objective(self.span_)
        selected = cache[key]
        if selected is None or not supported(selected):
            raise ValueError(
                "rLOESS requires final local support and residual degrees of "
                "freedom."
            )
        self.model_, self.gcv_ = selected
        self.trace_hat_ = self.model_.trace
        self.neighbours_ = key[0]
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict on training support only, without extrapolation."""
        targets = np.asarray(x, dtype=float)
        result = np.full(targets.shape, np.nan)
        supported = (targets >= self.x_.min()) & (targets <= self.x_.max())
        if supported.any():
            result[supported] = self.model_.predict(targets[supported])
        return result


_R_PREDICT = """
function(mat, params) {
    result <- matrix(NA_real_, nrow(mat), ncol(mat))
    selected <- list()
    for (b in unique(params$batch)) {
        targets <- which(params$batch == b & !params$blank)
        training <- which(params$batch == b & params$train_qc)
        for (i in seq_len(nrow(mat))) {
            observed <- training[is.finite(mat[i, training])]
            x <- params$order[observed]
            y <- mat[i, observed]
            if (length(y) < 5 || length(unique(x)) < 4 ||
                (params$span_selection == "gcv" && length(y) < 6)) {
                warning(sprintf("feature %d, batch %s: insufficient QCs", i,b))
                next
            }
            fit_span <- function(span) {
                if (floor(length(y) * span + 1e-5) < 3)
                    stop("too few neighbours")
                suppressWarnings(stats::loess(
                    y ~ x, degree=2, span=span, family="symmetric",
                    control=stats::loess.control(iterations=params$iterations,
                        surface="interpolate", statistics="approximate",
                        trace.hat="exact", cell=0.2)))
            }
            objective <- function(span, restricted=FALSE) {
                tryCatch({
                    fit <- fit_span(span)
                    n <- length(y)
                    if (restricted && fit$trace.hat >= n - 1e-8) return(Inf)
                    sigma2 <- sum(fit$residuals^2) / (n - 1)
                    n * sigma2 / (n - fit$trace.hat)^2
                }, error=function(e) Inf)
            }
            tryCatch({
                span <- params$span
                restricted <- FALSE
                if (params$span_selection == "gcv") {
                    optimum <- suppressWarnings(stats::optimize(
                        objective, c(0.05, 0.95), tol=.Machine$double.eps^0.25))
                    if (floor(length(y) * optimum$minimum + 1e-5) < 5 ||
                        !is.finite(objective(optimum$minimum, TRUE))) {
                        restricted <- TRUE
                        optimum <- suppressWarnings(stats::optimize(
                            function(s) objective(s, TRUE),
                            c(max(0.05, 5 / length(y)), 0.95),
                            tol=.Machine$double.eps^0.25))
                    }
                    if (!is.finite(optimum$objective))
                        stop("no estimable rLOESS GCV span")
                    span <- optimum$minimum
                }
                if (floor(length(y) * span + 1e-5) < 5)
                    stop("too few neighbours for final fit")
                fit <- fit_span(span)
                if (any(!is.finite(fit$fitted)) || !is.finite(fit$trace.hat) ||
                    fit$trace.hat >= length(y) - 1e-8)
                    stop("nonestimable LOESS fit")
                selected[[length(selected) + 1L]] <- list(
                    feature=as.integer(i), batch=as.character(b),
                    span=span, gcv=objective(span),
                        restricted_search=restricted)
                supported <- targets[params$order[targets] >= min(x) &
                                     params$order[targets] <= max(x)]
                if (length(supported)) result[i, supported] <- as.numeric(
                    stats::predict(fit,
                        newdata=data.frame(x=params$order[supported])))
            }, error=function(e) warning(sprintf(
                "feature %d, batch %s: %s", i, b, conditionMessage(e))))
        }
    }
    attr(result, "pimqc_diagnostics") <- list(selected_spans=selected)
    result
}
"""


class NativeMetaNormRLOESSCorrector:
    """MetaNorm rLOESS correction with leakage-free held-out QC validation.

    MetaNorm's full-input log-mean is adapted to nonblank input. An OOF fold
    additionally removes its held-out QCs from this centering reference.
    Both internal kernels use a scaled pseudoinverse for rank-deficient
    local fits. The public R backend calls the original Metanorm worker
    separately from the internal stats::loess reference used here.
    """

    def __init__(
        self,
        *,
        implementation: str = "python",
        span_selection: str = "gcv",
        span: float = 0.75,
        iterations: int = 4,
        cv_folds: int = 5,
        random_state: int = DEFAULT_RANDOM_SEED,
        validation_strategy: str = "random",
    ) -> None:
        """Validate shared fitting controls and configure the QC backend."""
        if implementation not in {"python", "r"}:
            raise ValueError("rLOESS implementation must be python or r.")
        if span_selection not in {"gcv", "fixed"}:
            raise ValueError("rLOESS span_selection must be gcv or fixed.")
        if not 0 < span <= 1 or iterations < 1:
            raise ValueError("rLOESS needs 0 < span <= 1 and iterations >= 1.")
        if cv_folds not in (0,) and cv_folds < 2:
            raise ValueError("rLOESS cv_folds must be zero or at least two.")
        self.implementation = implementation
        self.span_selection = span_selection
        self.span = float(span)
        self.iterations = int(iterations)
        self.cv_folds = int(cv_folds)
        self.random_state = int(random_state)
        self.validation_strategy = validation_strategy
        self.provenance: dict[str, Any] = {}
        self.diagnostics: dict[str, Any] = {}

    @property
    def parameters(self) -> dict[str, Any]:
        """Return the shared algorithm contract recorded in the audit."""
        return {
            "span_selection": self.span_selection,
            "span": self.span,
            "span_range": [0.05, 0.95],
            "degree": 2,
            "optimizer": "bounded Brent",
            "optimizer_tolerance": float(_OPTIMIZE_TOL),
            "family": "symmetric",
            "iterations": self.iterations,
            "kernel_family": "local quadratic with symmetric bisquare weights",
            "surface": "interpolate",
            "statistics": "approximate",
            "trace_hat": "exact",
            "cell": 0.2,
            "criterion": "n * (SSE / (n - 1)) / (n - trace_hat)^2",
            "QConly": True,
            "batchwise": True,
            "keepScale": True,
            "scale": "log2 -> residual + nonblank log-mean -> exp2",
            "minimum_qc": 5,
            "minimum_qc_for_gcv": 6,
            "minimum_distinct_qc_orders": 4,
            "minimum_span_neighbours": 5,
            "weighted_design_min_singular_ratio": float(SVD_RCOND),
            "neighbour_count": "min(n, floor(n * span + 1e-5))",
            "minimum_trial_neighbours": 3,
            "symmetric_fit": "lowesw bisquare iterations",
            "source": "MetaNorm rLOESS / fANCOVA GCV / stats lowesw",
            "source_adaptations": [
                "QC-only input; exclude Blank from log-mean centering",
                "fold-local span, fitting and centering for QC validation",
                "require five neighbours, local support and positive "
                "residual degrees of freedom for final fits",
                "retry GCV on the admissible interval if the selected fit is "
                "unsupported",
                "isolate native code; no full-fit or R fallback",
            ],
            "singular_fit_policy": "column-scaled SVD pseudoinverse",
            "outside_qc_support": "missing; no extrapolation",
            "blank_policy": "excluded from fit and center; passthrough",
            "oof_center": "exclude held-out QC values",
            "validation_strategy": self.validation_strategy,
            "cv_folds": self.cv_folds,
            "execution": (
                "isolated single native worker"
                if self.implementation == "python"
                else "serial R main thread"
            ),
        }

    def _predict(
        self,
        logged: pd.DataFrame,
        batches: np.ndarray,
        order: np.ndarray,
        train_qc: np.ndarray,
        blank: np.ndarray,
        fit_label: str,
    ) -> np.ndarray:
        if self.implementation == "r":
            result, provenance = run_r_function(
                logged,
                method="MetaNorm-rLOESS",
                package="stats",
                function="stats::loess / fANCOVA GCV criterion",
                code=_R_PREDICT,
                parameters={
                    **self.parameters,
                    "batch": batches.astype(str).tolist(),
                    "order": order.tolist(),
                    "blank": blank.tolist(),
                    "train_qc": train_qc.tolist(),
                    "fit": fit_label,
                },
                seed=self.random_state,
                allow_missing=True,
                allow_all_missing_input=True,
                defer_output_domain=True,
                transforms=("QC-only log2 LOESS drift predictions",),
            )
            if fit_label == "full":
                self.provenance = provenance
            self.diagnostics["fit_warnings"][fit_label] = provenance["warnings"]
            selected = provenance.get("diagnostics", {}).get(
                "selected_spans", []
            )
            for fit in selected:
                fit["feature"] = str(logged.index[int(fit["feature"]) - 1])
            self.diagnostics["selected_spans"][fit_label] = selected
            return result.to_numpy(dtype=float)
        result = np.full(logged.shape, np.nan)
        failures = []
        spans = []
        values = logged.to_numpy(dtype=float)
        for batch in pd.unique(batches):
            train = (batches == batch) & train_qc
            targets = (batches == batch) & ~blank
            for i, feature in enumerate(logged.index):
                try:
                    model = RLOESSModel(
                        span_selection=self.span_selection,
                        span=self.span,
                        iterations=self.iterations,
                    ).fit(order[train], values[i, train])
                    result[i, targets] = model.predict(order[targets])
                    spans.append(
                        {
                            "feature": str(feature),
                            "batch": str(batch),
                            "span": model.span_,
                            "gcv": model.gcv_,
                            "neighbours": model.neighbours_,
                            "restricted_search": model.restricted_search_,
                            "rank_deficient": bool(model.model_.rank_deficient),
                        }
                    )
                except ValueError as exc:
                    failures.append(
                        {
                            "feature": str(feature),
                            "batch": str(batch),
                            "error": str(exc),
                        }
                    )
        self.diagnostics["fit_warnings"][fit_label] = failures
        self.diagnostics["selected_spans"][fit_label] = spans
        return result

    def fit_transform(
        self,
        intensity_df: pd.DataFrame,
        batch_array: np.ndarray,
        qc_mask: np.ndarray,
        order_array: np.ndarray,
        *,
        blank_mask: np.ndarray | None = None,
        fold_ids: np.ndarray | None = None,
        plan=None,
    ) -> dict[str, tuple[pd.DataFrame, pd.DataFrame | None]]:
        """Protect the application process from native-library failures."""
        if plan is not None:
            fold_ids = np.asarray(plan.fold_ids)
        if self.implementation == "r":
            return self._fit_transform(
                intensity_df,
                batch_array,
                qc_mask,
                order_array,
                blank_mask=blank_mask,
                fold_ids=fold_ids,
            )
        # Own this executor: joblib Parallel adds memmapping state to its
        # global reusable executor, so sharing that pool would corrupt the
        # later QC-SVR/SERRF execution context.
        executor = ProcessPoolExecutor(max_workers=1)
        future = executor.submit(
            _native_fit_transform,
            self,
            intensity_df,
            batch_array,
            qc_mask,
            order_array,
            blank_mask,
            fold_ids,
        )
        try:
            output, provenance, diagnostics = future.result()
        except BaseException:
            # Never reuse a process after a native error: a C error may have
            # damaged its heap even if Python received a normal exception.
            executor.shutdown(wait=False, kill_workers=True)
            raise
        executor.shutdown(wait=True)
        self.provenance = provenance
        self.diagnostics = diagnostics
        return output

    def _fit_transform(
        self,
        intensity_df: pd.DataFrame,
        batch_array: np.ndarray,
        qc_mask: np.ndarray,
        order_array: np.ndarray,
        *,
        blank_mask: np.ndarray | None = None,
        fold_ids: np.ndarray | None = None,
    ) -> dict[str, tuple[pd.DataFrame, pd.DataFrame | None]]:
        """Correct all samples and independently refit each held-out fold."""
        values = intensity_df.to_numpy(dtype=float, copy=True)
        batches = np.asarray(batch_array)
        qc = np.asarray(qc_mask, dtype=bool)
        order = np.asarray(order_array, dtype=float)
        blank = (
            np.zeros(values.shape[1], dtype=bool)
            if blank_mask is None
            else np.asarray(blank_mask, dtype=bool)
        )
        if any(
            array.shape != (values.shape[1],)
            for array in (batches, qc, order, blank)
        ):
            raise ValueError("rLOESS metadata must align with the samples.")
        if pd.isna(batches).any() or not np.isfinite(order).all():
            raise ValueError("rLOESS needs batch labels and finite orders.")
        if (qc & blank).any():
            raise ValueError("A sample cannot be both QC and Blank.")
        if np.isinf(values[:, ~blank]).any() or (values[:, ~blank] <= 0).any():
            raise ValueError("MetaNorm-rLOESS needs positive raw intensities.")
        logged_values = np.full(values.shape, np.nan)
        logged_values[:, ~blank] = np.log2(values[:, ~blank])
        logged = pd.DataFrame(
            logged_values,
            index=intensity_df.index,
            columns=intensity_df.columns,
        )
        self.diagnostics = {
            "algorithm": "MetaNorm rLOESS",
            "parameters": self.parameters,
            "fit_warnings": {},
            "selected_spans": {},
            "validation": "held-out QC; fold-local GCV, fit and centering",
        }
        if self.implementation == "python":
            self.provenance = {
                "implementation": "python",
                "method": "MetaNorm-rLOESS",
                "package": "numpy",
                "package_version": np.__version__,
                "function": (
                    "pimqc.processing.correction.rloess_kernel.fit_local"
                ),
                "parameters": self.parameters,
                "seed": self.random_state,
            }

        def correct(prediction: np.ndarray, excluded: np.ndarray) -> np.ndarray:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                center = np.nanmean(
                    logged_values[:, ~blank & ~excluded], axis=1
                )
                result = np.exp2(logged_values - prediction + center[:, None])
            result[:, blank] = values[:, blank]
            result[np.isnan(values)] = np.nan
            return result

        execution = {}
        self.diagnostics["execution"] = execution
        full = run_full_fit(
            lambda: correct(
                self._predict(logged, batches, order, qc, blank, "full"),
                np.zeros(qc.shape, dtype=bool),
            ),
            execution,
        )

        def validate():
            oof = full.copy()
            oof[:, qc] = np.nan
            folds = (
                np.full(len(qc), -1, dtype=int)
                if fold_ids is None
                else np.asarray(fold_ids)
            )
            if folds.shape != qc.shape or folds.dtype.kind not in "iu":
                raise ValueError("rLOESS fold_ids must be aligned integers.")
            if not np.any(folds >= 0):
                execution.update(
                    oof_status="unavailable", oof_seconds=0.0, folds=[]
                )
                return None

            def predict_fold(fold):
                held_out = folds == fold
                prediction = self._predict(
                    logged,
                    batches,
                    order,
                    qc & ~held_out,
                    blank,
                    f"fold_{fold}",
                )
                return correct(prediction, held_out)

            def accept_fold(fold, corrected):
                oof[:, folds == fold] = corrected[:, folds == fold]

            execute_oof_folds(
                folds,
                predict_fold,
                accept_fold=accept_fold,
                record_factory=lambda fold: {
                    "train_qc_ids": [
                        str(x)
                        for x in intensity_df.columns[qc & (folds != fold)]
                    ],
                    "held_out_ids": [
                        str(x) for x in intensity_df.columns[folds == fold]
                    ],
                },
                diagnostics=execution,
            )
            self.diagnostics["fold_assignments"] = folds.tolist()
            self.diagnostics["qc_oof_observed_coverage"] = float(
                (np.isfinite(oof[:, qc]) & np.isfinite(values[:, qc])).sum()
                / max(1, np.isfinite(values[:, qc]).sum())
            )
            return oof

        oof = run_oof_validation(validate, execution)
        frames = []
        for result in (full, oof):
            if result is None:
                frames.append(None)
                continue
            frame = pd.DataFrame(
                result, index=intensity_df.index, columns=intensity_df.columns
            )
            frame.attrs.update(intensity_df.attrs)
            frames.append(frame)
        return {"MetaNorm-rLOESS corrected": (frames[0], frames[1])}


def _native_fit_transform(
    engine: NativeMetaNormRLOESSCorrector,
    frame: pd.DataFrame,
    batches: np.ndarray,
    qc: np.ndarray,
    order: np.ndarray,
    blank: np.ndarray | None,
    folds: np.ndarray | None = None,
) -> tuple[dict, dict, dict]:
    """Run the native computation in its supervised, dedicated worker."""
    output = engine._fit_transform(
        frame, batches, qc, order, blank_mask=blank, fold_ids=folds
    )
    return output, engine.provenance, engine.diagnostics
