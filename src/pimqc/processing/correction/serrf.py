"""Batch-wise native SERRF with independently refitted QC validation.

The workflow follows the author's correlation selection, role-specific
standardization and multiplicative batch alignment. Forests use sklearn,
not ranger. The source repair and sample postprocessing rules are retained
inside the supported fitting domain; original missing values are restored.
"""

from numbers import Integral
from time import perf_counter
from typing import Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from loguru import logger
from ..forest import FastRandomForestRegressor as RandomForestRegressor

from ...constants import DEFAULT_RANDOM_SEED
from ...runtime import joblib_execution_context
from .forest_parallel import feature_worker_count
from .execution import run_full_fit, execute_oof_folds
from .serrf_r_missing import supported_serrf_features


class _PreparedContext(list):
    """Shared batch correlations with the globally supported predictor pool."""

    def __init__(
        self, batches, supported_features, repairs_by_batch_pattern=None
    ):
        """Store batch fits, supported features and pattern-specific repairs."""
        super().__init__(batches)
        self.supported_features = np.asarray(supported_features, dtype=bool)
        self.repairs_by_batch_pattern = repairs_by_batch_pattern or {}


class SERRFCorrector:
    """Native SERRF with within-batch held-out QC validation.

    Biological predictor and batch location/scale estimates use the available
    cohort, as in the original. This is transductive correction, not a model
    for unseen biological cohorts. QC folds refit selection, standardization,
    forests and response scaling without the held-out QC measurements.
    """

    def __init__(
        self,
        n_estimators: int = 500,
        cv_folds: int = 5,
        n_corr_features: int = 10,
        random_state: int = DEFAULT_RANDOM_SEED,
        fold_seed: Optional[int] = None,
        n_jobs: int = -1,
        joblib_backend: str = "loky",
        joblib_batch_size: Union[str, int] = "auto",
        cv_strategy: str = "random",
        *,
        min_training_qc: int = 4,
        min_samples_split: int = 5,
    ) -> None:
        """Configure forests and validation.

        ``cv_strategy='random'`` preserves the production splitter. The
        optional ``'blocked'`` strategy sorts QC observations by injection
        order within each batch before assigning contiguous folds.
        """
        if (
            n_estimators < 1
            or (cv_folds != 0 and cv_folds < 2)
            or n_corr_features < 0
        ):
            raise ValueError(
                "Require n_estimators >= 1, cv_folds >= 2 and "
                "n_corr_features >= 0."
            )
        if n_jobs == 0 or n_jobs < -1:
            raise ValueError("n_jobs must be -1 or a positive integer.")
        if cv_strategy not in {"random", "blocked"}:
            raise ValueError("cv_strategy must be random or blocked.")
        if (
            isinstance(min_training_qc, bool)
            or not isinstance(min_training_qc, Integral)
            or min_training_qc < 3
        ):
            raise ValueError(
                "min_training_qc must be an integer of at least 3."
            )
        if (
            isinstance(min_samples_split, bool)
            or not isinstance(min_samples_split, Integral)
            or min_samples_split < 2
        ):
            raise ValueError(
                "min_samples_split must be an integer of at least 2."
            )
        if min_training_qc == 3 and min_samples_split > 3:
            raise ValueError(
                "Three-QC SERRF requires min_samples_split = 2 or 3 "
                "to permit a tree split."
            )
        self.min_training_qc = int(min_training_qc)
        self.min_samples_split = int(min_samples_split)
        self.n_estimators = n_estimators
        self.cv_folds = cv_folds
        self.cv_strategy = cv_strategy
        self.n_corr_features = n_corr_features
        self.random_state = random_state
        # ``random_state`` controls forest/model randomness.  Fold assignment
        # is an independent concern; retain the old value when callers do not
        # provide a dedicated fold seed.
        self.fold_seed = (
            int(random_state) if fold_seed is None else int(fold_seed)
        )
        self.n_jobs = n_jobs
        self.joblib_backend = str(joblib_backend).lower()
        if self.joblib_backend not in {"loky", "threading"}:
            raise ValueError("joblib_backend must be loky or threading.")
        self.joblib_batch_size = joblib_batch_size

    @staticmethod
    def _correlation(values: np.ndarray) -> np.ndarray:
        """Pairwise Spearman correlation on positive finite observations."""
        clean = np.where(np.isfinite(values), values, np.nan)
        frame = pd.DataFrame(clean)
        # pandas 3.0 may expose the correlation buffer as read-only. The
        # missing-predictor policy below updates rows and columns in place.
        corr = frame.corr(method="spearman", min_periods=3).to_numpy(copy=True)
        # R cor(..., use="everything") propagates a missing predictor's
        # correlations. order() nevertheless retains these variables last.
        missing = ~np.isfinite(clean).all(axis=0)
        corr[missing, :] = np.nan
        corr[:, missing] = np.nan
        return corr

    def _select_predictors(self, feature, qc_corr, sample_corr, supported=None):
        pool = (
            np.arange(len(qc_corr))
            if supported is None
            else np.flatnonzero(supported)
        )
        count = min(self.n_corr_features, len(pool) - 1)
        if count <= 0:
            return np.empty(0, dtype=int)
        ranks = []
        for scores in (qc_corr[:, feature], sample_corr[:, feature]):
            ranks.append(pool[np.argsort(-np.abs(scores[pool]), kind="stable")])
        for cutoff in range(count, len(pool) + 1):
            chosen = ranks[0][:cutoff]
            chosen = chosen[
                np.isin(chosen, ranks[1][:cutoff]) & (chosen != feature)
            ]
            if len(chosen) >= count:
                return chosen
        return pool[pool != feature]

    @staticmethod
    def _final_role_repair(result, role_masks, rng):
        """Match source role-specific NA and shared-negative replacement."""
        for role_mask in role_masks:
            missing = role_mask & ~np.isfinite(result)
            finite = result[role_mask & np.isfinite(result)]
            if missing.any() and finite.size >= 2:
                result[missing] = rng.normal(
                    np.min(finite), np.std(finite, ddof=1) * 0.1, missing.sum()
                )
            positive = result[role_mask & np.isfinite(result) & (result > 0)]
            negative = role_mask & np.isfinite(result) & (result < 0)
            if negative.any() and positive.size:
                result[negative] = rng.random() * np.min(positive)

    @staticmethod
    def _alignment_factor(ratio, baseline, aligned):
        """Recover the same positive constant factor required by R OOF."""
        ratio = np.asarray(ratio, dtype=float)
        baseline = np.asarray(baseline, dtype=float)
        aligned = np.asarray(aligned, dtype=float)
        good = (
            np.isfinite(baseline)
            & (baseline > 0)
            & np.isfinite(ratio)
            & (ratio > 0)
            & np.isfinite(aligned)
            & (aligned > 0)
        )
        if good.sum() < 2:
            return np.nan
        factors = aligned[good] / ratio[good]
        factor = np.median(factors)
        if (
            not np.isfinite(factor)
            or factor <= 0
            or np.any(np.abs(factors / factor - 1) > 1e-7)
        ):
            return np.nan
        return float(factor)

    def _repair_inputs(self, values, batch_masks, fit_mask, training_qc=None):
        """Source-style random repairs, fitted without held-out QC.

        The Shiny source calls ``serrfR(train, target, ...)`` and therefore
        presents QC columns before Sample columns inside each batch.  Keep
        that role order while drawing temporary repairs; the public matrix
        remains in its original acquisition order.  ``training_qc`` is
        optional for compatibility with low-level callers and old fixtures.
        """
        if training_qc is None:
            training_qc = getattr(self, "_repair_training_qc", None)
        repaired = values.copy()
        rng = np.random.default_rng(self.random_state)
        for feature in range(values.shape[1]):
            for in_batch in batch_masks:
                if training_qc is None:
                    indices = np.flatnonzero(in_batch & fit_mask)
                else:
                    train_indices = np.flatnonzero(
                        in_batch
                        & fit_mask
                        & np.asarray(training_qc, dtype=bool)
                    )
                    target_indices = np.flatnonzero(
                        in_batch
                        & fit_mask
                        & ~np.asarray(training_qc, dtype=bool)
                    )
                    indices = np.concatenate((train_indices, target_indices))
                x = repaired[indices, feature].copy()
                finite = np.isfinite(x)
                if not finite.any():
                    continue
                minimum = np.min(x[finite])
                zeros = x == 0
                if zeros.any():
                    x[zeros] = rng.normal(
                        minimum + 1, 0.1 * (minimum + 0.1), zeros.sum()
                    )
                finite = np.isfinite(x)
                missing = ~finite
                if missing.any():
                    minimum = np.min(x[finite])
                    x[missing] = rng.normal(
                        0.5 * minimum + 1, 0.1 * (minimum + 0.1), missing.sum()
                    )
                repaired[indices, feature] = x
        return repaired

    @staticmethod
    def _boxplot_outliers(values):
        """Tukey hinges used by R boxplot.stats, including small even n."""
        x = np.sort(values[np.isfinite(values)])
        if len(x) < 2:
            return np.zeros(values.shape, dtype=bool)
        half = (len(x) + 1) // 2
        lower = np.median(x[:half])
        upper = np.median(x[-half:])
        width = upper - lower
        return (values < lower - 3 * width) | (values > upper + 3 * width)

    @staticmethod
    def _scale_fit(
        values: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Estimate predictor scale using only the supplied training role."""
        clean = np.where(np.isfinite(values), values, np.nan)
        means = pd.DataFrame(clean).mean().to_numpy()
        scales = pd.DataFrame(clean).std(ddof=1).to_numpy()
        good = np.isfinite(means) & np.isfinite(scales) & (scales > 0)
        return means, scales, good

    @staticmethod
    def _transform(
        values: np.ndarray, means: np.ndarray, scales: np.ndarray
    ) -> np.ndarray:
        """Map missing predictors to their training-role mean."""
        clean = np.where(np.isfinite(values), values, means)
        return (clean - means) / scales

    @staticmethod
    def _ratio(
        values: np.ndarray, baseline: np.ndarray, anchor: float
    ) -> np.ndarray:
        """Return missing when no positive finite denominator is available."""
        result = np.full_like(values, np.nan, dtype=float)
        valid = np.isfinite(values) & np.isfinite(baseline) & (baseline != 0)
        result[valid] = values[valid] / baseline[valid] * anchor
        return result

    def _fit_feature_pass(
        self,
        feature: int,
        values: np.ndarray,
        orders: np.ndarray,
        qc_mask: np.ndarray,
        sample_mask: np.ndarray,
        training_qc: np.ndarray,
        contexts: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
        diagnostics: dict,
        repaired_values: np.ndarray | None = None,
    ) -> np.ndarray:
        """Fit all batches using one full-data or fold-specific QC set."""
        original_y = values[:, feature]
        result = np.full_like(original_y, np.nan, dtype=float)
        invalid_baseline = np.zeros(original_y.size, dtype=bool)
        original_valid = np.isfinite(original_y) & (original_y > 0)
        supported = getattr(contexts, "supported_features", None)
        if supported is not None and not supported[feature]:
            diagnostics["unsupported_feature_batch_fits"] += len(contexts)
            return result
        # Global anchors and predictor repairs use exactly the batches where
        # this response has enough original training observations.
        active_batches = [
            (in_batch & training_qc & original_valid).sum()
            >= self.min_training_qc
            for in_batch, _, _ in contexts
        ]
        active = np.zeros(len(original_y), dtype=bool)
        for enabled, (in_batch, _, _) in zip(active_batches, contexts):
            if enabled:
                active |= in_batch
        working = values if repaired_values is None else repaired_values
        # Each R source invocation contains one response-support batch group.
        # Reuse that group's repairs rather than drawing over excluded batches.
        working = getattr(contexts, "repairs_by_batch_pattern", {}).get(
            tuple(active_batches), working
        )
        y = working[:, feature]
        valid_y = np.isfinite(y) & (y > 0)
        global_train = training_qc & valid_y & active
        active_samples = sample_mask & active
        active_qc = qc_mask & active
        training_ratios = []
        if global_train.sum() < 2:
            diagnostics["unsupported_feature_batch_fits"] += len(contexts)
            return result
        qc_anchor = float(np.median(y[global_train]))
        valid_samples = active_samples & valid_y
        sample_anchor = (
            float(np.median(y[valid_samples]))
            if valid_samples.any()
            else qc_anchor
        )
        for batch_position, (in_batch, qc_corr, sample_corr) in enumerate(
            contexts
        ):
            train = in_batch & global_train
            query_qc = in_batch & qc_mask
            samples = in_batch & sample_mask
            if not active_batches[batch_position]:
                diagnostics["unsupported_feature_batch_fits"] += 1
                result[query_qc] = np.nan
                continue
            selected = self._select_predictors(
                feature, qc_corr, sample_corr, supported
            )
            if self.n_corr_features == 0:
                x_train = orders[train, None]
                x_qc = orders[query_qc, None]
                x_sample = orders[samples, None]
            elif selected.size:
                predictors = working[:, selected]
                qc_mean, qc_scale, good = self._scale_fit(predictors[train])
                if samples.sum() >= 2:
                    sm_mean, sm_scale, sm_good = self._scale_fit(
                        predictors[samples]
                    )
                    good &= sm_good
                else:
                    sm_mean, sm_scale = qc_mean, qc_scale
                selected = selected[good]
                predictors = predictors[:, good]
                x_train = self._transform(
                    predictors[train], qc_mean[good], qc_scale[good]
                )
                x_qc = self._transform(
                    predictors[query_qc], qc_mean[good], qc_scale[good]
                )
                x_sample = self._transform(
                    predictors[samples], sm_mean[good], sm_scale[good]
                )
            else:
                x_train = np.empty((train.sum(), 0))
                x_qc = np.empty((query_qc.sum(), 0))
                x_sample = np.empty((samples.sum(), 0))

            center = float(np.mean(y[train]))
            response = y[train] - center
            good_samples = samples & valid_y
            # Match the author's amplitude guard in QC-heavy batches.
            if good_samples.sum() >= 2 and 2 * train.sum() >= samples.sum():
                sample_sd = float(np.std(y[good_samples], ddof=1))
                qc_sd = float(np.std(y[train], ddof=1))
                if sample_sd > 0 and qc_sd > sample_sd:
                    response = response / (qc_sd / sample_sd)
            if x_train.shape[1]:
                diagnostics["forest_feature_batch_fits"] += 1
                forest = RandomForestRegressor(
                    n_estimators=self.n_estimators,
                    max_features="sqrt",
                    min_samples_split=self.min_samples_split,
                    min_samples_leaf=1,
                    random_state=self.random_state,
                    n_jobs=1,
                    bootstrap=True,
                )
                forest.fit(x_train, response)
                if "fitted_forest_batches" in diagnostics:
                    diagnostics["fitted_forest_batches"].append(batch_position)
                pred_train = forest.predict(x_train)
                query_valid = (
                    np.isfinite(working[query_qc][:, selected]).all(axis=1)
                    if selected.size
                    else np.ones(query_qc.sum(), bool)
                )
                pred_qc = np.full(query_qc.sum(), np.nan)
                if query_valid.any():
                    pred_qc[query_valid] = forest.predict(x_qc[query_valid])
                pred_sample = (
                    forest.predict(x_sample) if samples.any() else np.empty(0)
                )
            else:
                diagnostics["location_only_feature_batch_fits"] += 1
                if "no_forest_batches" in diagnostics:
                    diagnostics["no_forest_batches"].append(batch_position)
                # The source returns the batch unchanged when no covariates
                # remain.
                result[in_batch & (training_qc | sample_mask)] = y[
                    in_batch & (training_qc | sample_mask)
                ]
                continue

            train_baseline = center + pred_train
            with np.errstate(divide="ignore", invalid="ignore"):
                response_ratio = y[train] / train_baseline
            train_ratio = self._ratio(y[train], train_baseline, qc_anchor)
            valid_train = np.isfinite(train_ratio)
            train_median = (
                float(np.median(train_ratio[valid_train]))
                if valid_train.any()
                else float("nan")
            )
            qc_factor = qc_anchor / train_median
            qc_baseline = center + pred_qc
            training_ratios.append(
                (
                    train.copy(),
                    query_qc.copy(),
                    response_ratio,
                    train_baseline.copy(),
                    qc_baseline.copy(),
                )
            )
            invalid_baseline[query_qc] = ~np.isfinite(qc_baseline) | (
                qc_baseline <= 0
            )
            result[query_qc] = (
                self._ratio(y[query_qc], center + pred_qc, qc_anchor)
                * qc_factor
            )
            if good_samples.any():
                sample_center = float(np.mean(y[good_samples]))
                baseline = sample_center + pred_sample - np.mean(pred_sample)
                invalid_baseline[samples] = ~np.isfinite(baseline) | (
                    baseline <= 0
                )
                with np.errstate(divide="ignore", invalid="ignore"):
                    normalized = y[samples] / baseline * sample_anchor
                # The source falls back to raw Sample values before alignment.
                negative = normalized < 0
                normalized[negative] = y[samples][negative]
                finite = np.isfinite(normalized)
                if finite.any():
                    normalized *= sample_anchor / np.median(normalized[finite])
                result[samples] = normalized

            # Fit-domain repairs never apply to held-out QC predictions.
            fit_domain = in_batch & (training_qc | sample_mask)
            rng = np.random.default_rng(self.random_state)
            bad = fit_domain & ~np.isfinite(result)
            reference = result[fit_domain & np.isfinite(result)]
            if bad.any() and reference.size >= 2:
                result[bad] = rng.normal(
                    0, np.std(reference, ddof=1) * 0.01, bad.sum()
                )
            fit_values = result[fit_domain]
            outlier_values = fit_values[self._boxplot_outliers(fit_values)]
            sample_outliers = np.isin(result[samples], outlier_values)
            if sample_outliers.any() and outlier_values.size:
                attempt = y[samples] - (
                    pred_sample + np.mean(y[samples]) - sample_anchor
                )
                selected_attempt = attempt[sample_outliers]
                high = np.mean(outlier_values) > np.mean(fit_values)
                if (
                    high and np.mean(selected_attempt) < np.mean(outlier_values)
                ) or (
                    not high
                    and np.mean(selected_attempt) > np.mean(outlier_values)
                ):
                    indices = np.flatnonzero(samples)[sample_outliers]
                    result[indices] = selected_attempt
            negative = samples & (result < 0)
            result[negative] = y[negative]

        # Preserve QC's standardized position relative to the sample cohort.
        # Each fold recomputes this scalar with its own fitted sample output.
        mapping_samples = valid_samples & np.isfinite(result) & (result > 0)
        corrected_samples = result[mapping_samples]
        if corrected_samples.size >= 2:
            raw_sd = float(np.std(y[mapping_samples], ddof=1))
            corrected_sd = float(np.std(corrected_samples, ddof=1))
            if raw_sd > 0:
                desired_qc = (
                    np.median(corrected_samples)
                    + (qc_anchor - np.median(y[mapping_samples]))
                    / raw_sd
                    * corrected_sd
                )
                mapping_qc = global_train & np.isfinite(result) & (result > 0)
                train_median = (
                    float(np.median(result[mapping_qc]))
                    if mapping_qc.any()
                    else float("nan")
                )
                if (
                    np.isfinite(desired_qc)
                    and desired_qc > 0
                    and np.isfinite(train_median)
                    and train_median > 0
                ):
                    result[active_qc] *= desired_qc / train_median
        # Match the source's final ``normed_train``/``normed_target`` repair
        # boundary.  Training QC outputs are repaired in Full (the source
        # repairs normed_train after fitting); held-out QC outputs are not
        # repaired because they are targets in the pi-metaboqc OOF adapter.
        # Original missing/negative observations are masked again below, so
        # these temporary values never become imputations in the public frame.
        rng = np.random.default_rng(self.random_state)
        # The source repairs target and training matrices independently.  Do
        # not pool QC and Sample values when deriving the replacement scale.
        self._final_role_repair(
            result, (active_samples, training_qc & active), rng
        )
        if np.any(qc_mask & ~training_qc):
            for (
                train,
                query,
                ratio,
                baseline,
                query_baseline,
            ) in training_ratios:
                factor = self._alignment_factor(ratio, baseline, result[train])
                valid_factor = np.isfinite(factor)
                if not valid_factor:
                    result[query & ~training_qc] = np.nan
                    diagnostics["alignment_rejected_feature_batches"] = (
                        diagnostics.get("alignment_rejected_feature_batches", 0)
                        + 1
                    )
                else:
                    # Mirror the R frozen predictor: infer alignment from
                    # fitted training output, then apply only positive
                    # baselines.
                    query_indices = np.flatnonzero(query)
                    held = ~training_qc[query_indices]
                    good = (
                        held
                        & np.isfinite(query_baseline)
                        & (query_baseline > 0)
                    )
                    targets = query_indices[good]
                    result[targets] = y[targets] / query_baseline[good] * factor
        diagnostics["invalid_baseline_predictions"] += int(
            invalid_baseline.sum()
        )
        diagnostics["invalid_qc_baseline_predictions"] += int(
            (invalid_baseline & qc_mask).sum()
        )
        diagnostics["invalid_sample_baseline_predictions"] += int(
            (invalid_baseline & sample_mask).sum()
        )
        diagnostics["invalid_sample_indices"].extend(
            np.flatnonzero(invalid_baseline & sample_mask).tolist()
        )
        result[~np.isfinite(original_y) | (original_y < 0)] = np.nan
        held_out = qc_mask & ~training_qc
        result[held_out & invalid_baseline] = np.nan
        return result

    def _process_single_feature(
        self,
        feature: int,
        values: np.ndarray,
        orders: np.ndarray,
        qc_mask: np.ndarray,
        sample_mask: np.ndarray,
        blank_mask: np.ndarray,
        folds: np.ndarray,
        prepare_pass,
        *,
        full_only: bool = False,
        full_result=None,
    ) -> tuple[int, np.ndarray, np.ndarray, dict]:
        """Refit every estimated operation before predicting held-out QCs."""
        diagnostics = {
            stage: {
                "forest_feature_batch_fits": 0,
                "location_only_feature_batch_fits": 0,
                "unsupported_feature_batch_fits": 0,
                "invalid_baseline_predictions": 0,
                "invalid_qc_baseline_predictions": 0,
                "invalid_sample_baseline_predictions": 0,
                "invalid_sample_indices": [],
            }
            for stage in ("full", "oof")
        }
        diagnostics["full"]["no_forest_batches"] = []
        diagnostics["full"]["fitted_forest_batches"] = []
        execution = {}

        def fit_full():
            context, repaired = prepare_pass(-1)
            return self._fit_feature_pass(
                feature,
                values,
                orders,
                qc_mask,
                sample_mask,
                qc_mask,
                context,
                diagnostics["full"],
                repaired,
            )

        if full_result is None:
            full = run_full_fit(fit_full, execution)
        else:
            _, full, _, diagnostics = full_result
            execution = diagnostics["execution"]
        y = values[:, feature]
        full[blank_mask] = y[blank_mask]
        oof = full.copy()
        oof[qc_mask] = np.nan
        if full_only:
            execution.update(
                oof_status="unavailable", oof_seconds=0.0, folds=[]
            )
            diagnostics["execution"] = execution
            return feature, full, oof, diagnostics

        def predict_fold(fold):
            held_out = qc_mask & (folds == fold)
            context, repaired = prepare_pass(fold)
            return self._fit_feature_pass(
                feature,
                values,
                orders,
                qc_mask,
                sample_mask,
                qc_mask & ~held_out,
                context,
                diagnostics["oof"],
                repaired,
            )

        def accept_fold(fold, prediction):
            valid = qc_mask & (folds == fold) & np.isfinite(y) & (y > 0)
            oof[valid] = prediction[valid]

        execute_oof_folds(
            folds, predict_fold, accept_fold=accept_fold, diagnostics=execution
        )
        diagnostics["execution"] = execution
        return feature, full, oof, diagnostics

    def fit_transform(
        self,
        intensity_df: pd.DataFrame,
        batch_array: np.ndarray,
        qc_mask: np.ndarray,
        order_array: np.ndarray,
        blank_mask: Optional[np.ndarray] = None,
        *,
        fold_ids: np.ndarray | None = None,
        plan=None,
    ) -> Dict[str, Tuple[pd.DataFrame, pd.DataFrame | None]]:
        """Return full correction and independent held-out QC correction.

        Correlations are estimated separately within each batch and QC fold.
        Missing/nonpositive responses remain missing and are omitted
        from validation. Each feature needs min_training_qc original positive
        QCs per batch.
        """
        if plan is not None:
            fold_ids = np.asarray(plan.fold_ids)
        logger.info("Fitting batch-wise native SERRF with refitted QC folds...")
        values = intensity_df.T.to_numpy(dtype=float, copy=True)
        n_samples, n_features = values.shape
        batches = np.asarray(batch_array)
        orders = np.asarray(order_array, dtype=float)
        qc_mask = np.asarray(qc_mask)
        if qc_mask.dtype != np.bool_:
            raise ValueError("qc_mask must be boolean.")
        if blank_mask is None:
            blank_mask = np.zeros(n_samples, dtype=bool)
        blank_mask = np.asarray(blank_mask)
        if blank_mask.dtype != np.bool_:
            raise ValueError("blank_mask must be boolean.")
        if any(
            array.shape != (n_samples,)
            for array in (batches, orders, qc_mask, blank_mask)
        ):
            raise ValueError("Batch, order and masks must match sample count.")
        if pd.isna(batches).any() or not np.isfinite(orders).all():
            raise ValueError("Batch labels and injection orders must be valid.")
        if np.any(qc_mask & blank_mask):
            raise ValueError("QC and blank masks cannot overlap.")
        if qc_mask.sum() < 3:
            raise ValueError("SERRF requires at least three QCs.")
        sample_mask = ~(qc_mask | blank_mask)
        # Fold construction belongs to the shared correction runner.  A
        # direct adapter call without an explicit plan is Full-only.
        folds = (
            np.full(n_samples, -1, dtype=int)
            if fold_ids is None
            else np.asarray(fold_ids)
        )
        if folds.shape != (n_samples,) or folds.dtype.kind not in "iu":
            raise ValueError(
                "SERRF fold_ids must be an aligned integer vector."
            )
        validation_enabled = bool(np.any(folds >= 0))
        batch_masks = [batches == batch for batch in pd.unique(batches)]
        sample_corrs = [
            self._correlation(values[in_batch & sample_mask])
            if (in_batch & sample_mask).sum() >= 3
            else self._correlation(values[in_batch & qc_mask])
            for in_batch in batch_masks
        ]
        prepared = {}
        preparation_errors = {}
        pool_diagnostics = {}

        def prepare_pass(fold):
            if fold in preparation_errors:
                raise RuntimeError(preparation_errors[fold])
            if fold in prepared:
                return prepared[fold]
            train = qc_mask if fold < 0 else qc_mask & (folds != fold)
            supported, support_record = supported_serrf_features(
                intensity_df,
                batches,
                train | sample_mask,
                0,
            )
            pool_diagnostics[str(fold)] = support_record
            context = []
            for in_batch, sample_corr in zip(batch_masks, sample_corrs):
                qc_corr = self._correlation(values[in_batch & train])
                if (in_batch & sample_mask).sum() < 3:
                    sample_corr = qc_corr
                context.append((in_batch, qc_corr, sample_corr))
            # Keep the historical three-argument hook available for tests and
            # downstream adapters while supplying the source role order.
            original_positive = np.isfinite(values) & (values > 0)
            support_patterns = np.column_stack(
                [
                    original_positive[in_batch & train].sum(axis=0)
                    >= self.min_training_qc
                    for in_batch in batch_masks
                ]
            )
            repairs_by_pattern = {}
            self._repair_training_qc = train
            try:
                for pattern in dict.fromkeys(
                    map(tuple, support_patterns[supported])
                ):
                    if not any(pattern):
                        continue
                    active_masks = [
                        mask
                        for enabled, mask in zip(pattern, batch_masks)
                        if enabled
                    ]
                    active = np.logical_or.reduce(active_masks)
                    repaired = values.copy()
                    repaired[:, supported] = self._repair_inputs(
                        values[:, supported],
                        active_masks,
                        (train | sample_mask) & active,
                    )
                    repairs_by_pattern[pattern] = repaired
            finally:
                self._repair_training_qc = None
            support_record["response_support_batch_groups"] = len(
                repairs_by_pattern
            )
            prepared[fold] = (
                _PreparedContext(context, supported, repairs_by_pattern),
                values,
            )
            return prepared[fold]

        # Construct shared contexts on the calling thread. Workers only read
        # them, so correlation/repair work is neither repeated nor raced.
        # Separate phases preserve Full output and measure real wall time
        # when OOF preparation or a particular fold fails.
        with joblib_execution_context(self.joblib_backend):
            workers = feature_worker_count(self.n_jobs, n_features)
            with Parallel(
                n_jobs=workers,
                batch_size=self.joblib_batch_size,
            ) as parallel:
                full_started = perf_counter()
                prepare_pass(-1)
                full_results = parallel(
                    delayed(self._process_single_feature)(
                        feature,
                        values,
                        orders,
                        qc_mask,
                        sample_mask,
                        blank_mask,
                        folds,
                        prepare_pass,
                        full_only=True,
                    )
                    for feature in range(n_features)
                )
                full_seconds = perf_counter() - full_started
                oof_started = perf_counter()
                for fold in np.unique(folds[folds >= 0]):
                    try:
                        prepare_pass(int(fold))
                    except Exception as exc:
                        preparation_errors[int(fold)] = (
                            f"{type(exc).__name__}: {exc}"
                        )
                if np.any(folds >= 0):
                    results = parallel(
                        delayed(self._process_single_feature)(
                            feature,
                            values,
                            orders,
                            qc_mask,
                            sample_mask,
                            blank_mask,
                            folds,
                            prepare_pass,
                            full_result=full_results[feature],
                        )
                        for feature in range(n_features)
                    )
                else:
                    results = full_results
                oof_seconds = (
                    perf_counter() - oof_started if validation_enabled else 0.0
                )
        full_values = np.empty_like(values)
        oof_values = np.empty_like(values)
        for feature, full, oof, _ in results:
            full_values[:, feature] = full
            oof_values[:, feature] = oof
        full_frame = pd.DataFrame(
            full_values.T,
            index=intensity_df.index,
            columns=intensity_df.columns,
        )
        oof_frame = pd.DataFrame(
            oof_values.T,
            index=intensity_df.index,
            columns=intensity_df.columns,
        )
        executions = [item[3]["execution"] for item in results]
        oof_states = {item["oof_status"] for item in executions}
        execution = {
            "full_status": "ok",
            "oof_status": next(iter(oof_states))
            if len(oof_states) == 1
            else "partial",
            "full_seconds": full_seconds,
            "oof_seconds": oof_seconds,
            "worker_full_seconds": sum(
                item["full_seconds"] for item in executions
            ),
            "worker_oof_seconds": sum(
                item["oof_seconds"] for item in executions
            ),
            "scope": (
                "phase wall time including shared QC preparation and feature "
                "dispatch; excludes shared Sample correlations and output "
                "assembly"
            ),
            "worker_time_scope": (
                "cumulative per-feature fit time; not wall time"
            ),
            "failed_feature_folds": [
                {"feature": str(intensity_df.index[feature]), **fold}
                for feature, _, _, diagnostic in results
                for fold in diagnostic["execution"]["folds"]
                if fold["status"] == "failed"
            ],
        }
        self.diagnostics = {
            "workflow": "batch-wise role-scaled native SERRF",
            "input_support_by_pass": pool_diagnostics,
            "alignment_contract": (
                "globally supported predictor pool; anchors and repairs "
                "restricted to response-eligible batches; retained predictor "
                "query mask"
            ),
            "random_repair_contract": (
                "adapted input repairs start at the model seed per support "
                "pattern; one shared negative replacement draw per response "
                "and role; forest and post-fit RNG streams are engine specific"
            ),
            "oof_alignment_factor_guard": (
                "at least two positive training ratios and constant factor "
                "within 1e-7"
            ),
            "cv_strategy": self.cv_strategy,
            "parallelism": {
                "level": "features",
                "n_jobs": self.n_jobs,
                "effective_workers": workers,
                "forest_n_jobs": 1,
                "backend": self.joblib_backend,
                "batch_size": self.joblib_batch_size,
            },
            "execution": execution,
            "timing_seconds": {
                "full_fit": execution["full_seconds"],
                "oof": execution["oof_seconds"],
            },
            "forest": (
                "sklearn; sqrt mtry; "
                f"min_samples_split={self.min_samples_split}"
            ),
            "min_training_qc": self.min_training_qc,
            "min_samples_split": self.min_samples_split,
            "python_estimator": (
                "pimqc.processing.forest.FastRandomForestRegressor"
            ),
            "full_no_forest_blocks": [
                {
                    "feature": str(intensity_df.index[feature]),
                    "batch": str(batches[batch_masks[position]][0]),
                }
                for feature, _, _, diagnostic in results
                for position in diagnostic["full"]["no_forest_batches"]
            ],
            "full_forest_fit_counts_by_batch": {
                str(batch): sum(
                    position in diagnostic["full"]["fitted_forest_batches"]
                    for _, _, _, diagnostic in results
                )
                for position, batch in enumerate(pd.unique(batches))
            },
            "validation": (
                "within-batch held-out QCs; fold-refitted selection, scaling "
                "and forests; biological cohort remains transductive"
            ),
            "fold_assignments": folds.tolist(),
            "effective_folds_by_batch": {
                str(batches[in_batch][0]): int(
                    np.unique(folds[in_batch & (folds >= 0)]).size
                )
                for in_batch in batch_masks
            },
            "qc_oof_value_coverage": float(
                np.isfinite(oof_values[qc_mask]).sum()
                / max(1, oof_values[qc_mask].size)
            ),
            "qc_oof_coverage_denominator": "all QC intensity cells",
            "qc_oof_eligible_value_coverage": float(
                (
                    np.isfinite(oof_values[qc_mask])
                    & (oof_values[qc_mask] > 0)
                    & np.isfinite(values[qc_mask])
                    & (values[qc_mask] > 0)
                ).sum()
                / max(
                    1,
                    (
                        np.isfinite(values[qc_mask]) & (values[qc_mask] > 0)
                    ).sum(),
                )
            ),
            "fit_counts": {
                stage: {
                    key: sum(item[3][stage][key] for item in results)
                    for key in (
                        "forest_feature_batch_fits",
                        "location_only_feature_batch_fits",
                        "unsupported_feature_batch_fits",
                        "invalid_baseline_predictions",
                        "invalid_qc_baseline_predictions",
                        "invalid_sample_baseline_predictions",
                    )
                }
                for stage in ("full", "oof")
            },
            "fit_count_interpretation": (
                "OOF counts sum fold refits; baseline counts include all "
                "QC and sample predictions used for fold scaling"
            ),
            "invalid_sample_baseline_cells": [
                {
                    "feature": str(intensity_df.index[feature]),
                    "sample": str(intensity_df.columns[sample]),
                }
                for feature, _, _, diagnostic in results
                for sample in diagnostic["full"]["invalid_sample_indices"]
            ],
            "differences_from_author": [
                "sklearn forest and configured seed/tree count",
                "source-style internal repairs, role-specific final repairs, "
                "and Sample-only outlier replacement",
                "NumPy and R RNG streams differ for the same integer seed",
                "source-style unchanged output when no predictors are "
                "available",
                "Blank values pass through unchanged; original NA positions "
                "restored",
            ],
        }
        full_counts = self.diagnostics["fit_counts"]["full"]
        failed_samples = full_counts["invalid_sample_baseline_predictions"]
        failed_qcs = full_counts["invalid_qc_baseline_predictions"]
        unsupported = full_counts["unsupported_feature_batch_fits"]
        location_only = full_counts["location_only_feature_batch_fits"]
        coverage = self.diagnostics["qc_oof_eligible_value_coverage"]
        degraded = (
            failed_samples
            or failed_qcs
            or unsupported
            or location_only
            or (validation_enabled and coverage < 1)
        )
        self.diagnostics["status"] = "degraded" if degraded else "ok"
        if degraded:
            logger.warning(
                "SERRF correction is degraded: {} sample and {} QC values "
                "have invalid baselines (source Full repairs retained); "
                "{} unsupported and {} location-only feature/batch fits; "
                "eligible held-out QC coverage is {:.1%}.",
                failed_samples,
                failed_qcs,
                unsupported,
                location_only,
                coverage,
            )
        full_frame.attrs["serrf_diagnostics"] = self.diagnostics
        oof_frame.attrs["serrf_diagnostics"] = self.diagnostics
        return {
            "SERRF": (full_frame, oof_frame if validation_enabled else None)
        }
