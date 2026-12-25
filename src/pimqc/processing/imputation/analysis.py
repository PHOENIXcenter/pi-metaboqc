"""Cell-level imputation, observed-value benchmarks, and method selection.

Original gaps with documented censoring use the configured left-tail method.
Supported reconstruction targets share corrected donors across batches within
each analytical role. Feature-based routing accepts historical feature labels.
"""

from typing import Any, Callable, Dict, Optional
from pathlib import Path
import time
from dataclasses import replace

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.impute import KNNImputer

from ...config import resolve_stage_config
from ...config.schema import normalize_imputation_route_options
from ...constants import DEFAULT_RANDOM_SEED
from ...config.schema import IMPUTATION_WEIGHTS
from ...core import DatasetProcessor, MetaboDataset
from ...core.routes import (
    R_ROUTE,
    S_ROUTE,
    ROUTE_DEFINITIONS,
    normalize_route_labels,
    routes_from_metadata,
)
from ...plotting.payloads import ImputationPlotPayload, snapshot_dataset
from ...runtime import log_execution_time
from ...statistics import metrics as su
from ...statistics import sample_structure as structure_stats
from ...statistics import selection as selection_utils
from ...statistics.weights import (
    resolve_score_weights,
    score_weight_provenance,
    weighted_component_scores,
)
from ...statistics.sensitivity import build_scorecard
from ..audit import ImputationAuditPayload
from ..numeric_domain import ImputationFitError, repair_imputed_log_values
from ..r_backend import RBackendUnavailable
from ..stage import StageResult
from ..fit import FullFitResult
from .bpca import BayesianPCAImputer
from .completion import complete_delivery, eligible_predictions, role_median
from .lls import impute_lls
from .holdout_diagnostics import final_holdout_diagnostics
from .methods import IMPUTATION_METHODS, RECOVERABLE_IMPUTATION_ERRORS
from .masking import plan_reconstruction_mask
from .qrilc import impute_qrilc, prepare_qrilc_columns
from .rf import impute_rf
from .routing import analytical_blocks, donor_blocks, plan_cell_routing
from .runner import ImputationStageRunner


class MissingValueImputer(DatasetProcessor):
    """Missing value imputation engine with hybrid stratified evaluation."""

    _RUNTIME_CONFIG_KEYS = frozenset(
        {
            "mar_method",
            "auto_methods",
            "mnar_method",
            "r_route_method",
            "s_route_method",
            "mnar_fraction",
            "knn_neighbors",
            "lls_neighbors",
            "bpca_components",
            "bpca_max_iter",
            "bpca_tol",
            "rf_n_estimators",
            "rf_max_iter",
            "rf_n_jobs",
            "sim_mask_ratio",
            "mask_strategy",
            "mask_seed",
            "mask_sensitivity",
            "mask_sensitivity_ratios",
            "mask_sensitivity_seeds",
            "mask_sensitivity_scopes",
            "mask_sensitivity_strategies",
            "imputation_policy",
            "censoring_evidence",
            "completion_policy",
            "candidate_completion_policy",
            "r_route_implementation",
            "s_route_implementation",
            "completion_min_observed",
            "completion_qc_pool_column",
            "global_seed",
            "implementation",
            "score_weights",
        }
    )

    def __init__(
        self,
        data: MetaboDataset,
        pipeline_params: Optional[Dict[str, Any]] = None,
        mar_method: Optional[str] = None,
        mnar_method: Optional[str] = None,
        mnar_fraction: Optional[float] = None,
        knn_neighbors: Optional[int] = None,
        lls_neighbors: Optional[int] = None,
        bpca_components: Optional[int] = None,
        bpca_max_iter: Optional[int] = None,
        bpca_tol: Optional[float] = None,
        sim_mask_ratio: Optional[float] = None,
        global_seed: Optional[int] = None,
        implementation: Optional[str] = None,
        score_weights: Optional[Dict[str, float]] = None,
        *,
        auto_methods: Optional[list[str]] = None,
        r_route_method: Optional[str] = None,
        s_route_method: Optional[str] = None,
        mask_strategy: Optional[str] = None,
        mask_seed: Optional[int] = None,
        mask_sensitivity: Optional[bool] = None,
        mask_sensitivity_ratios: Optional[list[float]] = None,
        mask_sensitivity_seeds: Optional[list[int]] = None,
        mask_sensitivity_scopes: Optional[list[str]] = None,
        mask_sensitivity_strategies: Optional[list[str]] = None,
        imputation_policy: Optional[str] = None,
        censoring_evidence: Optional[list[dict[str, str]]] = None,
        completion_policy: Optional[str] = None,
        completion_min_observed: Optional[int] = None,
        completion_qc_pool_column: Optional[str] = None,
        candidate_completion_policy: Optional[str] = None,
        r_route_implementation: Optional[str] = None,
        s_route_implementation: Optional[str] = None,
        rf_n_estimators: Optional[int] = None,
        rf_max_iter: Optional[int] = None,
        rf_n_jobs: Optional[int] = None,
    ) -> None:
        """Initialize the missing-value imputation engine.

        Args:
            data: Explicit dataset to impute.
            pipeline_params: Global configuration dictionary.
            mar_method: Legacy alias for ``r_route_method``.
            mnar_method: Legacy alias for ``s_route_method``.
            r_route_method: Reconstruction-route method or ``Auto``.
            auto_methods: Ordered AUTO benchmark pool, using defaults if
                omitted.
            s_route_method: Special-handling method, normally QRILC.
            mnar_fraction: Legacy name for the S-route LOD multiplier.
            knn_neighbors: Number of neighbors for the KNN algorithm.
            lls_neighbors: Number of neighbors for the LLS algorithm.
            bpca_components: Number of principal components for BPCA.
            bpca_max_iter: Maximum BPCA EM/Bayesian update steps.
            bpca_tol: BPCA precision-change convergence threshold.
            rf_n_estimators: Trees per RF target and iteration.
            rf_max_iter: Maximum missForest-style iterations.
            rf_n_jobs: Tree workers per target forest for Python or R RF.
            sim_mask_ratio: Ratio for simulated masking during evaluation.
            implementation: ``python`` or optional original-package ``r``.
                The R path supports reconstruction BPCA/RF/Auto and censoring
                QRILC.
            r_route_implementation: Override the reconstruction backend.
            s_route_implementation: Override the censoring backend
                independently.
            candidate_completion_policy: Score masks with complete or retain
                delivery. Auto follows the historical evaluation setting.
            completion_qc_pool_column: Separate QC reconstruction donors by
                pool while combining corrected injections across batches.
        """
        super().__init__(data)

        imp_configs = resolve_stage_config(
            pipeline_params,
            "MissingValueImputer",
            {
                "mar_method": "Auto",
                "mnar_method": "QRILC",
                "mnar_fraction": 0.5,
                "knn_neighbors": 5,
                "lls_neighbors": 15,
                "bpca_components": 2,
                "bpca_max_iter": 100,
                "bpca_tol": 1e-4,
                "rf_n_estimators": 100,
                "rf_max_iter": 10,
                "rf_n_jobs": 1,
                "sim_mask_ratio": 0.05,
                "mask_strategy": "random",
                "mask_seed": None,
                "imputation_policy": "role_aware",
                "censoring_evidence": [],
                "implementation": "python",
                "score_weights": None,
            },
            normalize_imputation_route_options(
                {
                    "mar_method": mar_method,
                    "auto_methods": auto_methods,
                    "mnar_method": mnar_method,
                    "r_route_method": r_route_method,
                    "s_route_method": s_route_method,
                    "mnar_fraction": mnar_fraction,
                    "knn_neighbors": knn_neighbors,
                    "lls_neighbors": lls_neighbors,
                    "bpca_components": bpca_components,
                    "bpca_max_iter": bpca_max_iter,
                    "bpca_tol": bpca_tol,
                    "rf_n_estimators": rf_n_estimators,
                    "rf_max_iter": rf_max_iter,
                    "rf_n_jobs": rf_n_jobs,
                    "sim_mask_ratio": sim_mask_ratio,
                    "mask_strategy": mask_strategy,
                    "mask_seed": mask_seed,
                    "mask_sensitivity": mask_sensitivity,
                    "mask_sensitivity_ratios": mask_sensitivity_ratios,
                    "mask_sensitivity_seeds": mask_sensitivity_seeds,
                    "mask_sensitivity_scopes": mask_sensitivity_scopes,
                    "mask_sensitivity_strategies": mask_sensitivity_strategies,
                    "imputation_policy": imputation_policy,
                    "censoring_evidence": censoring_evidence,
                    "completion_policy": completion_policy,
                    "candidate_completion_policy": candidate_completion_policy,
                    "r_route_implementation": r_route_implementation,
                    "s_route_implementation": s_route_implementation,
                    "completion_min_observed": completion_min_observed,
                    "completion_qc_pool_column": completion_qc_pool_column,
                    "global_seed": global_seed,
                    "implementation": implementation,
                    "score_weights": score_weights,
                }
            ),
        )

        if imp_configs["auto_methods"] is None:
            imp_configs["auto_methods"] = [
                "KNN",
                "Median",
                "LLS",
                "BPCA",
                "MinProb",
                "QRILC",
            ]
        self.config.update(imp_configs)
        # A direct API request can still bundle the experiment with the fit.
        # TOML switches are dispatched by the pipeline or notebook.
        self._mask_requested_at_construction = bool(mask_sensitivity)

    @property
    def _complete_delivery(self):
        policy = self.config.get("completion_policy", "auto")
        return policy == "complete" or (
            policy == "auto"
            and self.config["imputation_policy"] == "role_aware"
        )

    @property
    def _candidate_complete_delivery(self):
        """Resolve delivery for masked candidates separately from final
        fitting.
        """
        policy = self.config["candidate_completion_policy"]
        if policy == "auto":
            return self.config["completion_policy"] != "retain"
        return policy == "complete"

    @property
    def _allow_partial_fit(self):
        """Choose partial kernel output according to the work being
        performed.
        """
        if getattr(self, "_imputation_phase", None) in {
            "evaluation_mar",
            "mask_sensitivity",
        }:
            return self._candidate_complete_delivery
        return self.config["completion_policy"] != "retain"

    def _reset_evaluation_state(self) -> None:
        """Clear transient state created while evaluating reconstruction
        candidates.
        """
        self._evaluation_mask = None
        self._evaluation_route_targets = None
        self._masked_delivery_plan = None

    def _validate_implementation(self) -> None:
        """Validate the stage preference and reconstruction policy."""
        implementation = str(
            self.config.get("implementation", "python")
        ).lower()
        if implementation not in {"python", "r"}:
            raise ValueError("implementation must be either 'python' or 'r'.")
        self.config["implementation"] = implementation
        if (
            self.config["imputation_policy"] != "legacy_routes"
            and IMPUTATION_METHODS.resolve(self.config["mar_method"]).key
            == "PERSEUS"
        ):
            raise ValueError(
                "Perseus as r_route_method requires "
                "imputation_policy='legacy_routes'."
            )

    def _method_implementation(
        self, method: str, *, censoring: bool = False
    ) -> str:
        """Use the route preference for a dual implementation and Python
        otherwise.
        """
        key = IMPUTATION_METHODS.canonicalize(method, strict=False)
        route = (
            "s_route_implementation" if censoring else "r_route_implementation"
        )
        requested = self.config[route] or self.config["implementation"]
        return requested if key in {"BPCA", "QRILC", "RF"} else "python"

    def _impute_by_r(
        self,
        df_log: pd.DataFrame,
        *,
        method: str,
        global_seed: int,
    ) -> pd.DataFrame:
        """Call the original R method on log-scale data, without fallback."""
        if not df_log.isna().any().any():
            return df_log.copy(deep=True)
        from ..r_backend import run_r_method

        qrilc_output = None
        if method == "BPCA":
            parameters = {
                "n_components": self.config.get("bpca_components", 2),
                "max_iter": self.config.get("bpca_max_iter", 100),
                "threshold": self.config.get("bpca_tol", 1e-4),
            }
        elif method == "QRILC":
            qrilc_output, supported = prepare_qrilc_columns(
                df_log,
                constant_extension=not self._allow_partial_fit,
            )
            df_log = df_log.loc[:, supported]
            if not df_log.isna().any().any():
                return qrilc_output
            parameters = {"tune_sigma": 1.0}
        elif method == "RF":
            parameters = {
                "n_estimators": self.config["rf_n_estimators"],
                "max_iter": self.config["rf_max_iter"],
                "n_jobs": self.config["rf_n_jobs"],
            }
        else:
            raise ValueError(f"Unsupported R imputation method: {method}.")
        result, provenance = run_r_method(
            method,
            df_log,
            seed=global_seed,
            allow_partial_predictions=self._allow_partial_fit,
            **parameters,
        )
        if method == "RF" and not provenance.get("diagnostics", {}).get(
            "fit_executed", True
        ):
            # The caller records support diagnostics; no original R fit ran.
            return result
        roles = []
        if len(self.qc_data.columns.intersection(df_log.columns)):
            roles.append("QC")
        if len(self.actual_data.columns.intersection(df_log.columns)):
            roles.append("Sample")
        self._implementation_provenance.append(
            {
                **provenance,
                "phase": self._imputation_phase,
                "sample_roles": roles,
                "input_transform": "log2(x + 1); zero treated as missing",
                "output_transform": "exp2(x) - 1",
                "feature_count": len(df_log.index),
                "sample_count": len(df_log.columns),
            }
        )
        if qrilc_output is not None:
            qrilc_output.loc[:, result.columns] = result
            return qrilc_output
        return result

    # =========================================================================
    # Imputation-related Metrics
    # =========================================================================
    def calc_imp_quality_metrics(
        self, raw_obj: pd.DataFrame, imp_obj: pd.DataFrame
    ) -> dict[str, Any]:
        """
        Calculate post-imputation distribution QA metrics for the passport.

        Computes Jensen-Shannon and Wasserstein distances for final QC and
        sample
        matrices separately. These values are retained as post-imputation QA
        diagnostics; AUTO selection instead uses masked-value metrics.

        Returns:
        Contains the quantified post-imputation QA metrics.

        """
        metrics = {
            "JSD": {"QC": {}, "Sample": {}},
            "Wasserstein": {"QC": {}, "Sample": {}},
            "JSD_Score": {"QC": {}, "Sample": {}},
            "Wasserstein_Score": {"QC": {}, "Sample": {}},
        }
        raw_log = np.log2(raw_obj.astype(float).replace({0: np.nan}) + 1.0)
        imp_log = np.log2(imp_obj.astype(float) + 1.0)

        sample_type = imp_obj.attrs.get("sample_type", "Sample Type")
        roles = imp_obj.attrs.get("sample_dict", {})
        qc_mask = imp_obj.columns.get_level_values(sample_type) == roles.get(
            "QC sample", "QC"
        )
        sample_mask = imp_obj.columns.get_level_values(
            sample_type
        ) == roles.get("Actual sample", "Sample")
        qc_cols = imp_obj.columns[qc_mask].intersection(raw_log.columns)
        sam_cols = imp_obj.columns[sample_mask].intersection(raw_log.columns)

        for grp, cols in [("QC", qc_cols), ("Sample", sam_cols)]:
            if cols.empty:
                continue

            r_slice = raw_log[cols].values.flatten()
            i_slice = imp_log[cols].values.flatten()

            # Data Before Imputation (All)
            obs = r_slice[~np.isnan(r_slice)]

            # Data After Imputation (All)
            imp_all = i_slice[~np.isnan(i_slice)]

            # Imputed Data (Patches only)
            mask_missing = np.isnan(r_slice)
            imp_only = i_slice[mask_missing]
            imp_only = imp_only[~np.isnan(imp_only)]

            if len(obs) > 0 and len(imp_all) > 0:
                dist_1 = su.calc_distribution_distance_metrics(obs, imp_all)
                jsd_val = su.finite_or_nan(dist_1.get("jsd"))
                wd_val = su.finite_or_nan(dist_1.get("wasserstein_normalized"))
                metrics["JSD"][grp]["Before vs After (All)"] = jsd_val
                metrics["Wasserstein"][grp]["Before vs After (All)"] = wd_val
                if np.isfinite(jsd_val):
                    metrics["JSD_Score"][grp]["Before vs After (All)"] = float(
                        np.clip(1.0 - jsd_val, 0.0, 1.0)
                    )
                if np.isfinite(wd_val):
                    metrics["Wasserstein_Score"][grp][
                        "Before vs After (All)"
                    ] = float(1.0 / (1.0 + max(wd_val, 0.0)))

            if len(obs) > 0 and len(imp_only) > 0:
                dist_2 = su.calc_distribution_distance_metrics(obs, imp_only)
                jsd_val = su.finite_or_nan(dist_2.get("jsd"))
                wd_val = su.finite_or_nan(dist_2.get("wasserstein_normalized"))
                metrics["JSD"][grp]["Before vs Imputed Only"] = jsd_val
                metrics["Wasserstein"][grp]["Before vs Imputed Only"] = wd_val
                if np.isfinite(jsd_val):
                    metrics["JSD_Score"][grp]["Before vs Imputed Only"] = float(
                        np.clip(1.0 - jsd_val, 0.0, 1.0)
                    )
                if np.isfinite(wd_val):
                    metrics["Wasserstein_Score"][grp][
                        "Before vs Imputed Only"
                    ] = float(1.0 / (1.0 + max(wd_val, 0.0)))

        return metrics

    # =========================================================================
    # Core Algorithms (Log2 Space)
    # =========================================================================
    @staticmethod
    def impute_by_constant(
        df_log: pd.DataFrame, fraction: float = 1.0, imp_mode: str = "row"
    ) -> pd.DataFrame:
        """Imputes missing values using a constant LOD heuristic.

        Args:
            df: The dataset (typically log-transformed).
            fraction: The heuristic multiplier (e.g., 0.5 for half-minimum).
            imp_mode: "row" (feature-wise), "column" (sample-wise), or "global".
            is_log2: If True, executes fractional math in linear space safely.

        Returns:
            Dataframe with constant imputation applied.
        """
        imp_mode = imp_mode.lower()
        if imp_mode in ("row", "row-wise", "row min"):
            raw_mins = df_log.min(axis=1)
        elif imp_mode in ("column", "column-wise", "column min"):
            raw_mins = df_log.min(axis=0)
        else:  # elif imp_mode in ("global", "global min"):
            raw_mins = df_log.min().min()

        linear_mins = np.exp2(raw_mins) - 1.0
        target_mins = np.log2((linear_mins * fraction) + 1.0)

        # Broadcast the computed minimums to fill NaNs
        if imp_mode in ("row", "row-wise", "row min"):
            return df_log.apply(lambda x: x.fillna(target_mins[x.name]), axis=1)
        else:
            return df_log.fillna(target_mins)

    @staticmethod
    def impute_by_qrilc(
        df_log: pd.DataFrame,
        tune_sigma: float = 1.0,
        global_seed: int = DEFAULT_RANDOM_SEED,
        constant_extension: bool = True,
    ) -> pd.DataFrame:
        """Impute missing values using QRILC logic for left-censored data.

        This follows the imputeLCMD::impute.QRILC orientation: for each sample
        column, fit observed sample quantiles against theoretical normal
        quantiles, then draw missing values from the left tail of the estimated
        censored distribution. The project matrix stores features in rows and
        samples in columns, matching imputeLCMD's input orientation.

        Ref:
            Missing value imputation approach for mass spectrometry-based
            metabolomics data (Scientific reports, 2018)
        The kernel preserves signed draws. The production stage applies its
        documented positive-output policy after reconstruction.

        """
        return impute_qrilc(
            df_log,
            tune_sigma=tune_sigma,
            seed=global_seed,
            constant_extension=constant_extension,
        )

    @staticmethod
    def impute_by_knn(
        df_log: pd.DataFrame, n_neighbors: int = 5
    ) -> pd.DataFrame:
        """Impute missing values using K-Nearest Neighbors algorithm."""
        # ``KNNImputer`` drops columns that are entirely missing.  Because the
        # matrix is transposed before fitting, those columns correspond to
        # all-missing features in the input and would otherwise make the
        # returned array one row shorter than ``df_log.index``.  Keep those
        # features in the working matrix and use the neutral log-space value
        # (zero) when no observed value is available for them.
        all_missing = df_log.isna().all(axis=1)
        fit_df = df_log.copy()
        if all_missing.any():
            fit_df.loc[all_missing, :] = 0.0

        # Scale neighbor count for isolated small groups.
        n_samples = fit_df.shape[1]
        safe_k = min(n_neighbors, n_samples - 1)

        if safe_k < 1:
            # Fallback to feature median if insufficient neighbors (e.g., n=1)
            return df_log.apply(lambda x: x.fillna(x.median()), axis=1).fillna(
                0.0
            )

        imputer = KNNImputer(n_neighbors=safe_k, weights="distance")
        arr_imp = imputer.fit_transform(fit_df.T).T
        arr_imp = np.where(df_log.isna().to_numpy(), arr_imp, df_log.to_numpy())

        return pd.DataFrame(arr_imp, index=df_log.index, columns=df_log.columns)

    @staticmethod
    def impute_by_lls(
        df_log: pd.DataFrame, n_neighbors: int = 15
    ) -> pd.DataFrame:
        """Fit LLS with complete references or a corrected iterative fit."""
        return impute_lls(df_log, n_neighbors=n_neighbors)

    @staticmethod
    def impute_by_bpca(
        df_log: pd.DataFrame,
        n_components: int = 2,
        max_iter: int = 100,
        threshold: float = 1e-4,
    ) -> pd.DataFrame:
        """Impute missing values using Bayesian PCA in log2 space.

        pcaMethods treats rows as observations and columns as variables. The
        project matrix stores features in rows and samples in columns, so this
        wrapper transposes the matrix before fitting BPCA and restores the
        original orientation afterward. Feature means are removed before the
        model is initialized. Observed entries and signed reconstructions are
        preserved: the Gaussian BPCA model has no positivity constraint.
        """
        if df_log.empty or not df_log.isna().any().any():
            return df_log.copy()

        arr = df_log.to_numpy(dtype=float)
        safe_components = max(
            1, min(int(n_components), arr.shape[0], arr.shape[1])
        )
        imputer = BayesianPCAImputer(
            n_components=safe_components,
            max_iter=max_iter,
            threshold=threshold,
        )

        # BPCA returns an imputed observation-by-variable matrix.
        arr_imp = imputer.fit_transform(arr.T).T

        return pd.DataFrame(arr_imp, index=df_log.index, columns=df_log.columns)

    @staticmethod
    def impute_by_rf(
        df_log: pd.DataFrame,
        n_estimators: int = 100,
        max_iter: int = 10,
        global_seed: int = DEFAULT_RANDOM_SEED,
        n_jobs: int = 1,
    ) -> pd.DataFrame:
        """Use the numerical missForest loop and sklearn RF."""
        return impute_rf(
            df_log,
            n_estimators=n_estimators,
            max_iter=max_iter,
            global_seed=global_seed,
            n_jobs=n_jobs,
        )

    @staticmethod
    def impute_by_minprob(
        df_log: pd.DataFrame,
        global_seed: int = DEFAULT_RANDOM_SEED,
    ) -> pd.DataFrame:
        """Draw using imputeLCMD::impute.MinProb(q=.01, tune.sigma=1).

        R and NumPy use different random number streams. The sample quantiles,
        feature selection, sample SDs and pooled width follow the R routine.
        """
        result = df_log.copy()
        feature_sds = (
            df_log.loc[df_log.notna().mean(axis=1) > 0.5]
            .std(axis=1, ddof=1)
            .dropna()
        )
        if feature_sds.empty:
            raise ImputationFitError(
                "MinProb needs a sample SD from a feature observed in more "
                "than half of the samples."
            )
        sigma = float(feature_sds.median())
        centers = df_log.quantile(0.01, interpolation="linear")
        rng = np.random.default_rng(global_seed)
        for column, center in centers.items():
            missing = df_log[column].isna()
            if np.isfinite(center) and missing.any():
                result.loc[missing, column] = rng.normal(
                    center, sigma, int(missing.sum())
                )
        return result

    @staticmethod
    def impute_by_perseus(
        df_log: pd.DataFrame,
        global_seed: int = DEFAULT_RANDOM_SEED,
    ) -> pd.DataFrame:
        """Impute using a normal distribution to simulate values below LOD.

        This method adopts a left-shifted Gaussian distribution (Perseus style)
        without hard clipping, preserving the natural variance of the unobserved
        low-abundance tail.
        """
        rng = np.random.default_rng(global_seed)
        res_df = df_log.copy()
        for col in res_df.columns:
            s = res_df[col]
            if s.isna().sum() == 0:
                continue

            valid = s.dropna()
            m, sd = valid.mean(), valid.std()

            # Shift the distribution leftward to simulate the missing tail
            # standard parameters: shift by -1.8 std, width of 0.3 std
            shift_mean = m - 1.8 * sd
            shift_std = max(0.3 * sd, 0.01)

            # Draw random values simulating noise below the detection limit
            drawn = rng.normal(
                loc=shift_mean, scale=shift_std, size=s.isna().sum()
            )

            res_df.loc[s.isna(), col] = drawn

        return res_df

    def _record_rf_fit(self, fitted: pd.DataFrame) -> None:
        """Keep per-fit RF support, convergence and provenance diagnostics."""
        details = fitted.attrs.get("rf")
        if details is None:
            return
        record = {
            **details,
            "phase": getattr(self, "_imputation_phase", "direct"),
            "sample_roles": sorted(
                set(
                    fitted.columns.get_level_values(
                        self.dataset.schema.sample_type
                    )
                )
            ),
            "batches": sorted(
                set(
                    map(
                        str,
                        fitted.columns.get_level_values(
                            self.dataset.schema.batch
                        ),
                    )
                )
            ),
        }
        self.__dict__.setdefault("_rf_fit_records", []).append(record)
        if details.get("implementation") == "python" and details.get(
            "forest_fits", 0
        ):
            self.__dict__.setdefault("_implementation_provenance", []).append(
                {
                    **record,
                    "function": (
                        "pimqc.processing.imputation.rf.impute_numeric_rf"
                    ),
                    "input_transform": "log2(x + 1); zero treated as missing",
                    "output_transform": "exp2(x) - 1",
                    "implementation_identity": (
                        "numeric missForest-style loop with sklearn RF"
                    ),
                }
            )

    def _reconstruction_blocks(self, columns):
        return donor_blocks(
            columns,
            self.dataset.schema,
            self.config["completion_qc_pool_column"],
        )

    def _apply_isolated(
        self,
        df_slice: pd.DataFrame,
        imp_func: Callable[..., pd.DataFrame],
        **kwargs: object,
    ) -> pd.DataFrame:
        """Fit corrected samples across batches within each analytical role and
        QC pool.
        """
        bpca = imp_func == self.impute_by_bpca or (
            imp_func == self._impute_by_r and kwargs.get("method") == "BPCA"
        )

        def fit_block(frame):
            if not bpca:
                return imp_func(frame, **kwargs)
            # Wholly unobserved axes carry no model evidence. Restore them
            # before the caller applies its selected delivery policy.
            domain = frame.loc[
                frame.notna().any(axis=1), frame.notna().any(axis=0)
            ]
            if domain.empty or not domain.isna().any().any():
                return frame.copy()
            fitted = imp_func(domain, **kwargs)
            return fitted.reindex(index=frame.index, columns=frame.columns)

        result = df_slice.copy()
        for role, pool, positions in self._reconstruction_blocks(
            df_slice.columns
        ):
            block = df_slice.iloc[:, positions]
            # Empty features have no training support and stay missing.
            populated = block.loc[block.notna().any(axis=1)]
            if not populated.empty and populated.isna().any().any():
                try:
                    fitted = fit_block(populated)
                    self._record_rf_fit(fitted)
                except RECOVERABLE_IMPUTATION_ERRORS as error:
                    if not self._allow_partial_fit:
                        raise
                    self._block_fit_failures.append(
                        {
                            "batch": "all batches",
                            "role": role,
                            "qc_pool": pool,
                            "reason": str(error),
                        }
                    )
                    continue
                eligible_predictions(fitted, populated, populated.isna())
                result.loc[populated.index, populated.columns] = fitted
                lls = fitted.attrs.get("lls")
                if lls is not None:
                    self.__dict__.setdefault("_lls_fit_records", []).append(
                        {
                            "batch": "all batches",
                            "role": role,
                            "qc_pool": pool,
                            "phase": getattr(
                                self, "_imputation_phase", "direct"
                            ),
                            **lls,
                        }
                    )
        return result

    def _repair_output(
        self,
        output: pd.DataFrame,
        training: pd.DataFrame,
        *,
        target_mask: pd.DataFrame | None = None,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Apply the same train-only positive-output policy in every phase."""
        labels = np.arange(len(training.columns))
        for _, _, positions in self._reconstruction_blocks(training.columns):
            labels[positions] = positions[0]
        return repair_imputed_log_values(
            output,
            training,
            role_labels=labels,
            target_mask=target_mask,
        )

    def _run_mar_method(
        self,
        training: pd.DataFrame,
        method: str,
        seed: int,
    ) -> pd.DataFrame:
        """Run a raw algorithm without the production output policy."""
        key = IMPUTATION_METHODS.resolve(method).key
        if key == "MEDIAN":
            return role_median(
                training,
                self.dataset.schema,
                minimum=1,
                qc_pool_column=self.config["completion_qc_pool_column"],
            )
        if self._method_implementation(key) == "r":
            return self._apply_isolated(
                training, self._impute_by_r, method=key, global_seed=seed
            )
        methods = {
            "MINPROB": (self.impute_by_minprob, {"global_seed": seed}),
            "PERSEUS": (self.impute_by_perseus, {"global_seed": seed}),
            "KNN": (
                self.impute_by_knn,
                {"n_neighbors": self.config.get("knn_neighbors", 5)},
            ),
            "LLS": (
                self.impute_by_lls,
                {"n_neighbors": self.config.get("lls_neighbors", 15)},
            ),
            "BPCA": (
                self.impute_by_bpca,
                {
                    "n_components": self.config.get("bpca_components", 2),
                    "max_iter": self.config.get("bpca_max_iter", 100),
                    "threshold": self.config.get("bpca_tol", 1e-4),
                },
            ),
            "RF": (
                self.impute_by_rf,
                {
                    "n_estimators": self.config["rf_n_estimators"],
                    "max_iter": self.config["rf_max_iter"],
                    "global_seed": seed,
                    "n_jobs": self.config["rf_n_jobs"],
                },
            ),
            "QRILC": (
                self.impute_by_qrilc,
                {
                    "global_seed": seed,
                    "constant_extension": not self._allow_partial_fit,
                },
            ),
        }
        function, kwargs = methods[key]
        return self._apply_isolated(training, function, **kwargs)

    def _correction_missing_mask(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Identify algorithm-induced gaps without relabeling features."""
        mask = pd.DataFrame(False, index=frame.index, columns=frame.columns)
        records = self.dataset.feature_metadata.get(
            "correction_missing_samples"
        )
        if records is None:
            return mask
        sample_ids = frame.columns.get_level_values(
            self.dataset.schema.sample_id
        )
        for feature, samples in records.items():
            if feature in mask.index and isinstance(samples, (tuple, list)):
                mask.loc[feature, :] = sample_ids.isin(samples)
        return mask & frame.isna()

    def _fill_documented_censoring(
        self, training, targets, method, fraction, seed
    ):
        """Fit the original batch/role block and commit only documented gaps."""
        output = training.copy()
        phase = getattr(self, "_imputation_phase", "final_mnar")
        if phase == "evaluation_mar":
            phase = "evaluation_mnar"
        for (batch, role), positions in analytical_blocks(
            training.columns, self.dataset.schema
        ).items():
            block = training.iloc[:, positions]
            target = targets.iloc[:, positions]
            if not target.to_numpy().any():
                continue
            record = {
                "phase": phase,
                "batch": str(batch),
                "role": role,
                "method": method,
            }
            # Unsupported features must not inflate a sample's censored
            # fraction.
            # Original R also requires at least one observation on every input
            # axis.
            fit = block.loc[block.notna().any(axis=1)]
            try:
                if method.upper() == "QRILC":
                    fit = fit.loc[:, fit.notna().any(axis=0)]
                    if (
                        self._method_implementation(method, censoring=True)
                        == "r"
                    ):
                        predicted = self._impute_by_r(
                            fit, method="QRILC", global_seed=seed
                        )
                    else:
                        predicted = self.impute_by_qrilc(
                            fit,
                            global_seed=seed,
                            constant_extension=not self._allow_partial_fit,
                        )
                else:
                    predicted = self.impute_by_constant(fit, fraction, method)
                eligible_predictions(predicted, fit, fit.isna())
                predicted = predicted.reindex(
                    index=block.index, columns=block.columns
                )
                if self._allow_partial_fit:
                    valid = eligible_predictions(predicted, block, target)
                    domain = {
                        "target_count": int(target.to_numpy().sum()),
                        "predicted_count": int(valid.to_numpy().sum()),
                    }
                    target = valid
                else:
                    predicted, domain = self._repair_output(
                        predicted, block, target_mask=target
                    )
            except RECOVERABLE_IMPUTATION_ERRORS as error:
                if not self._allow_partial_fit:
                    raise
                self._numerical_domain_records.append(
                    {
                        **record,
                        "reason": str(error),
                        "target_count": int(target.to_numpy().sum()),
                        "predicted_count": 0,
                    }
                )
                continue
            self._numerical_domain_records.append({**record, **domain})
            output.loc[:, block.columns] = block.where(~target, predicted)
        return output

    # =========================================================================
    # Evaluation Logic (Hybrid Masking & Stratified NRMSE)
    # =========================================================================

    @staticmethod
    def generate_gmm_noise_mask(
        df_log: pd.DataFrame,
        mask_ratio: float,
        noise_factor: float = 1.5,
        global_seed: int = DEFAULT_RANDOM_SEED,
        batch_array: Optional[np.ndarray] = None,
    ) -> pd.DataFrame:
        """Generate a batch-aware low-intensity stress mask for an analytical
        matrix.
        """
        batches = (
            np.repeat("all", df_log.shape[1])
            if batch_array is None
            else batch_array
        )
        mask, _ = plan_reconstruction_mask(
            df_log,
            batches,
            np.repeat("Subject", df_log.shape[1]),
            mask_ratio,
            global_seed,
            "gmm_low_abundance",
            noise_factor,
        )
        return mask

    def _plan_evaluation_mask(
        self,
        frame,
        ratio,
        global_seed,
        batch_array,
        *,
        record_cells=True,
    ):
        columns = frame.columns
        batch_key = self.config.get("batch", "Batch")
        if batch_array is None:
            batch_array = columns.get_level_values(batch_key)
        types = columns.get_level_values(
            self.config.get("sample_type", "Sample Type")
        )
        labels = self.config.get("sample_dict", {})
        roles = np.select(
            [
                types == labels.get("Actual sample", "Sample"),
                types == labels.get("QC sample", "QC"),
            ],
            ["Subject", "QC"],
            default="excluded",
        )
        seed = self.config.get("mask_seed")
        group_field = self.dataset.schema.biological_group
        groups = (
            columns.get_level_values(group_field)
            if self.config["imputation_policy"] != "legacy_routes"
            and group_field in columns.names
            else None
        )
        mask, summary = plan_reconstruction_mask(
            frame,
            batch_array,
            roles,
            ratio,
            global_seed if seed is None else seed,
            self.config["mask_strategy"],
            subject_groups=groups,
            min_train_observed=self.config["completion_min_observed"],
            min_complete_references=self.config["lls_neighbors"],
        )
        summary["model_seed"] = int(global_seed)
        self._mask_summary = summary
        if not record_cells:
            return mask
        matrix = frame.to_numpy(dtype=float)
        held_out = mask.to_numpy()
        row, col = np.where(
            (held_out | ~np.isfinite(matrix)) & (roles != "excluded")[None, :]
        )
        self._mask_entries = pd.DataFrame(
            {
                "feature": frame.index.take(row),
                "sample": columns.get_level_values(
                    self.dataset.schema.sample_id
                ).take(col),
                "batch": np.asarray(batch_array)[col],
                "role": roles[col],
                "status": np.where(
                    held_out[row, col], "held_out", "input_missing"
                ),
            }
        )
        return mask

    @staticmethod
    def compute_stratified_nrmse(
        df_true: pd.DataFrame,
        df_imp: pd.DataFrame,
        mask_df: pd.DataFrame,
        lod_q: float = 0.25,
    ) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
        """Calculate NRMSE by feature-median abundance strata.

        Masked observations inherit the median of their source feature. The
        ``lod_q`` quantile of those feature medians separates the low and high
        strata; it is an evaluation cutoff, not an analytical detection limit.
        """
        frames = (df_true, df_imp, mask_df)
        if not all(isinstance(frame, pd.DataFrame) for frame in frames):
            raise TypeError(
                "df_true, df_imp, and mask_df must be pandas DataFrames."
            )
        if df_true.shape != df_imp.shape or df_true.shape != mask_df.shape:
            raise ValueError(
                "df_true, df_imp, and mask_df must have identical shapes."
            )
        if not df_true.index.equals(df_imp.index) or not df_true.index.equals(
            mask_df.index
        ):
            raise ValueError(
                "df_true, df_imp, and mask_df must have identical row indexes."
            )
        if not df_true.columns.equals(
            df_imp.columns
        ) or not df_true.columns.equals(mask_df.columns):
            raise ValueError(
                "df_true, df_imp, and mask_df must have identical column "
                "indexes."
            )
        if not all(
            pd.api.types.is_bool_dtype(dtype) for dtype in mask_df.dtypes
        ):
            raise TypeError("mask_df must contain boolean values.")
        if mask_df.isna().to_numpy().any():
            raise ValueError("mask_df must not contain missing values.")
        feat_meds = df_true.median(axis=1)
        lod_val = feat_meds.quantile(lod_q)

        # Pandas gives a zero-column frame a float array even for bool masks.
        held_out = mask_df.to_numpy(dtype=bool)
        t_all = df_true.values[held_out]
        p_all = df_imp.values[held_out]
        med_all = np.tile(feat_meds.values[:, None], (1, df_true.shape[1]))[
            held_out
        ]

        low_m, hi_m = (med_all <= lod_val), (med_all > lod_val)

        def _get_nrmse(t: np.ndarray, p: np.ndarray) -> float:
            if len(t) < 2 or (np.max(t) - np.min(t)) < 1e-9:
                return np.nan
            rmse = np.sqrt(np.mean((t - p) ** 2))
            return float(rmse / (np.max(t) - np.min(t)))

        # Compile the metrics dictionary
        metrics = {
            "NRMSE_Total": _get_nrmse(t_all, p_all),
            "NRMSE_Low": _get_nrmse(t_all[low_m], p_all[low_m]),
            "NRMSE_High": _get_nrmse(t_all[hi_m], p_all[hi_m]),
            "Count_Low": int(np.sum(low_m)),
            "Count_High": int(np.sum(hi_m)),
            "Threshold": float(lod_val),
            "Threshold_Quantile": float(lod_q),
        }

        # Return exactly 3 objects to match the unpacking logic
        return metrics, t_all, p_all

    @staticmethod
    def _low_value_reference_impute(masked_df: pd.DataFrame) -> pd.DataFrame:
        """Fill missing entries with one-half of the global observed minimum."""
        observed = masked_df.to_numpy(dtype=float)
        observed = observed[np.isfinite(observed)]
        if observed.size == 0:
            fill_value = 0.0
        else:
            linear_observed = np.exp2(observed) - 1.0
            positive_values = linear_observed[
                np.isfinite(linear_observed) & (linear_observed > 0)
            ]
            if positive_values.size == 0:
                fill_value = float(np.nanmin(observed))
            else:
                fill_value = float(
                    np.log2(np.nanmin(positive_values) * 0.5 + 1.0)
                )
        return masked_df.fillna(fill_value)

    @staticmethod
    def _reference_improvement_score(reference: object, value: object) -> float:
        """Score improvement over a lower-is-better reference metric."""
        score = su.relative_change_lower_better(reference, value)
        return (
            float(np.clip(score, 0.0, 1.0))
            if np.isfinite(score)
            else float("nan")
        )

    def _prepare_masked_delivery(self, training, seed, validation_mask=None):
        """Plan one shared completion route for an artificial holdout."""
        schema = self.dataset.schema
        raw = np.expm1(training * np.log(2.0))
        metadata = self.dataset.feature_metadata.loc[training.index]
        routes = self._missingness_labels().loc[training.index]
        quality = (
            normalize_route_labels(metadata["quality_route"])
            if "quality_route" in metadata
            else routes
        )
        routing = plan_cell_routing(
            raw,
            schema,
            metadata,
            quality,
            routes,
            self._correction_missing_mask(raw),
            self.config["imputation_policy"],
            self.config["censoring_evidence"],
            self.config["mnar_method"],
            qc_pool_column=self.config["completion_qc_pool_column"],
        )
        if validation_mask is not None:
            held_out = (
                validation_mask.reindex(
                    index=raw.index,
                    columns=raw.columns,
                    fill_value=False,
                )
                & raw.isna()
            )
            routing.reconstruction |= held_out
            routing.left_censored &= ~held_out
            routing.retained_na &= ~held_out
            if held_out.to_numpy().any():
                samples = raw.columns.get_level_values(schema.sample_id)
                rows = raw.index.get_indexer(routing.entries["feature"])
                columns = samples.get_indexer(routing.entries["sample"])
                validation_entries = held_out.to_numpy()[rows, columns]
                routing.entries.loc[validation_entries, "origin"] = "validation"
                routing.entries.loc[validation_entries, "action"] = (
                    "reconstruction"
                )
                routing.entries.loc[validation_entries, "reason"] = (
                    "masked_validation_target"
                )
                routing.entries.loc[validation_entries, "evidence_source"] = ""
                routing.entries.loc[validation_entries, "method"] = ""
            counts = routing.entries["action"].value_counts()
            actions = ("reconstruction", "left_censored", "retained_na")
            routing.summary["counts"] = {
                action: int(counts.get(action, 0)) for action in actions
            }
            routing.summary["retained_target_na_count"] = int(
                routing.summary["counts"]["retained_na"]
            )
            routing.summary["reconstruction_feature_count"] = int(
                routing.reconstruction.any(axis=1).sum()
            )
            routing.summary["by_role"] = {
                role: {
                    action: int(
                        (
                            routing.entries.loc[
                                routing.entries["role"].eq(role), "action"
                            ]
                            == action
                        ).sum()
                    )
                    for action in actions
                }
                for role in ("QC", "Subject")
            }
            if "reason_counts" in routing.summary:
                routing.summary["reason_counts"] = (
                    routing.entries["reason"].value_counts().to_dict()
                )
        base = training
        if routing.left_censored.to_numpy().any():
            # These cells follow their documented censoring rule in every arm.
            base = self._fill_documented_censoring(
                training,
                routing.left_censored,
                self.config["mnar_method"],
                self.config["mnar_fraction"],
                seed,
            )
        return raw, routing, base

    def _deliver_masked_candidate(self, proposed, training, mask, method, plan):
        """Apply the production completion and exclusion rules before reading
        any held-out truth.
        """
        raw, shared_routes, base = plan
        routing = replace(
            shared_routes,
            entries=shared_routes.entries.copy(),
            summary=dict(shared_routes.summary),
        )
        primary = eligible_predictions(
            proposed, training, routing.reconstruction
        )
        censored = routing.left_censored & base.notna()
        output = np.expm1(base.mask(primary, proposed) * np.log(2.0))
        methods = pd.DataFrame("", index=raw.index, columns=raw.columns)
        methods = methods.mask(primary, method).mask(
            censored, self.config["mnar_method"]
        )
        final = complete_delivery(
            raw,
            output,
            routing,
            self.dataset.schema,
            self.config["completion_min_observed"],
            self.config["completion_qc_pool_column"],
            methods,
            method,
            self.config["mnar_method"],
            allow_empty=True,
        )
        delivered = (np.log1p(final) / np.log(2.0)).reindex(
            index=training.index, columns=training.columns
        )
        # Preserve observed training values exactly on the log scale too.
        retained = delivered.notna()
        delivered = delivered.mask(retained & training.notna(), training)
        valid = mask & retained
        native = valid & (primary | censored)
        h = mask.to_numpy(dtype=bool)
        source = np.where(
            native.to_numpy()[h],
            "native",
            np.where(valid.to_numpy()[h], "fallback", "unresolved"),
        )
        completion = routing.summary["completion"]
        domain = {
            "target_count": int(h.sum()),
            "predicted_count": int(valid.to_numpy().sum()),
            "native_count": int((source == "native").sum()),
            "fallback_count": int((source == "fallback").sum()),
            "unresolved_count": int((source == "unresolved").sum()),
            "excluded_features": len(completion["excluded_features"]),
            "excluded_samples": len(completion["excluded_samples"]),
            "retained_features": len(final.index),
            "retained_samples": len(final.columns),
            "fallback_method": "Observed median or documented censoring bound",
            "block_failures": list(getattr(self, "_block_fit_failures", [])),
        }
        return delivered, source, domain

    def _evaluate_imputation_candidate(
        self,
        df_log: pd.DataFrame,
        idx_mar: pd.Index,
        target_cols: pd.Index,
        method: str,
        ratio: float = 0.05,
        global_seed: int = DEFAULT_RANDOM_SEED,
        batch_array: Optional[np.ndarray] = None,
    ) -> tuple:
        """Evaluate one R-route candidate on an artificial mask."""
        mar_data = df_log.loc[idx_mar, target_cols].astype(float)
        mar_data.attrs["is_logged"] = True

        mask = getattr(self, "_evaluation_mask", None)
        if mask is None:
            mask = self._plan_evaluation_mask(
                mar_data, ratio, global_seed, batch_array
            )

        masked_df = mar_data.copy()
        masked_df[mask] = np.nan

        method_key = str(method).replace(" ", "").replace("-", "").upper()
        provenance_start = len(getattr(self, "_implementation_provenance", []))
        if method_key in (
            "HALFGLOBALMIN",
            "HALFGLOBALMINREFERENCE",
            "LOWVALUEREF",
        ):
            imp_res = self._low_value_reference_impute(masked_df)
        else:
            try:
                imp_res = self._run_mar_method(masked_df, method, global_seed)
            except RECOVERABLE_IMPUTATION_ERRORS as error:
                if not self._candidate_complete_delivery:
                    raise
                self.__dict__.setdefault("_block_fit_failures", []).append(
                    {"reason": str(error)}
                )
                imp_res = masked_df.copy()
        route_targets = getattr(self, "_evaluation_route_targets", None)
        target_mask = (
            masked_df.isna() if route_targets is None else mask | route_targets
        )
        if self._candidate_complete_delivery:
            plan = getattr(self, "_masked_delivery_plan", None)
            if plan is None:
                plan = self._prepare_masked_delivery(
                    masked_df,
                    global_seed,
                    validation_mask=mask,
                )
            imp_res, source, domain = self._deliver_masked_candidate(
                imp_res,
                masked_df,
                mask,
                method,
                plan,
            )
        else:
            floor = imp_res.to_numpy()[mask.to_numpy()] <= 0
            imp_res, domain = self._repair_output(
                imp_res, masked_df, target_mask=target_mask
            )
            source = np.where(floor, "fallback", "native")
            n = len(source)
            domain.update(
                target_count=n,
                predicted_count=n,
                native_count=int((source == "native").sum()),
                fallback_count=int((source == "fallback").sum()),
                unresolved_count=0,
            )
            imp_res = imp_res.mask(masked_df.isna() & ~target_mask)
        imp_res.attrs["is_logged"] = True

        eval_met, t_vals, p_vals = self.compute_stratified_nrmse(
            mar_data, imp_res, mask
        )
        if len(t_vals) < 2:
            eval_met["reason"] = (
                "Total NRMSE requires at least two held-out cells; obtained "
                f"{len(t_vals)}."
            )
        elif not np.isfinite(eval_met["NRMSE_Total"]):
            eval_met["reason"] = (
                "Total NRMSE is undefined because the held-out truth range "
                "is below 1e-9."
            )
        roles = self.config.get("sample_dict", {})
        types = mar_data.columns.get_level_values(
            self.config.get("sample_type", "Sample Type")
        )
        subject_columns = mar_data.columns[
            types == roles.get("Actual sample", "Sample")
        ]
        qc_columns = mar_data.columns[types == roles.get("QC sample", "QC")]
        for role, cols in (("Subject", subject_columns), ("QC", qc_columns)):
            role_metrics, _, _ = self.compute_stratified_nrmse(
                mar_data[cols], imp_res[cols], mask[cols]
            )
            eval_met[f"Masked_{role}_Count"] = int(mask[cols].to_numpy().sum())
            eval_met[f"Masked_{role}_NRMSE"] = role_metrics["NRMSE_Total"]
        if self._candidate_complete_delivery:
            # Keep the historical export field on the same full-mask
            # denominator.
            eval_met["Retained_NRMSE"] = eval_met["NRMSE_Total"]
            eval_met["numerical_domain"] = domain
            eval_met["prediction_source"] = source
            eval_met["masked_count"] = domain["target_count"]
            eval_met["implementation"] = self._method_implementation(method)
            eval_met["implementation_provenance"] = list(
                getattr(self, "_implementation_provenance", [])[
                    provenance_start:
                ]
            )
            if domain["predicted_count"] < domain["target_count"]:
                eval_met["status"] = "unsupported_holdout"
                eval_met["reason"] = (
                    f"Final matrix retains {domain['predicted_count']}/"
                    f"{domain['target_count']} held-out cells; "
                    f"{domain['excluded_features']} features and "
                    f"{domain['excluded_samples']} samples excluded."
                )
                return eval_met, t_vals, p_vals
            kept_rows = imp_res.notna().any(axis=1)
            kept_cols = imp_res.notna().any(axis=0)
            mar_data = mar_data.loc[kept_rows, kept_cols]
            imp_res = imp_res.loc[kept_rows, kept_cols]
            subject_columns = subject_columns.intersection(
                imp_res.columns, sort=False
            )
        dist_metrics = su.calc_distribution_distance_metrics(t_vals, p_vals)
        structure_diagnostics = (
            structure_stats.calc_sample_structure_diagnostics(
                raw_obj=mar_data,
                transformed_obj=imp_res,
                sample_cols=subject_columns,
                max_features=5000,
                seed=global_seed,
            )
        )
        structure_metrics = structure_diagnostics["metrics"]
        eval_met["holdout_sample_structure"] = structure_diagnostics
        eval_met.update(
            {
                "status": "ok",
                "implementation": self._method_implementation(method),
                "implementation_provenance": list(
                    getattr(self, "_implementation_provenance", [])[
                        provenance_start:
                    ]
                ),
                "numerical_domain": domain,
                "prediction_source": source,
                "masked_count": int(mask.to_numpy().sum()),
                "JSD_Total": dist_metrics["jsd"],
                "Wasserstein_Total": dist_metrics["wasserstein"],
                "Wasserstein_Normalized": dist_metrics[
                    "wasserstein_normalized"
                ],
                "Sample_Structure_Score": structure_metrics[
                    "sample_structure_composite_preservation"
                ],
                "Trustworthiness": structure_metrics[
                    "sample_structure_trustworthiness"
                ],
                "Distance_Rank_Preservation": structure_metrics[
                    "sample_structure_rank_preservation"
                ],
                "Distance_Scale_Preservation": structure_metrics[
                    "sample_structure_scale_preservation"
                ],
            }
        )
        return eval_met, t_vals, p_vals

    @staticmethod
    def _score_imputation_candidates(
        cache: dict[str, tuple[dict[str, float], np.ndarray, np.ndarray]],
        reference_metrics: dict[str, float],
        score_weights: Optional[Dict[str, float]] = None,
    ) -> pd.DataFrame:
        """Score R-route candidates against a half-global-min reference."""
        rows = []
        for method, (metrics, _, _) in cache.items():
            rows.append(
                {
                    "method": method,
                    "status": metrics.get("status", "ok"),
                    "eligible_for_auto": metrics.get("eligible_for_auto", True),
                    "ineligibility_reason": metrics.get("reason"),
                    "nrmse_total": metrics.get("NRMSE_Total"),
                    "nrmse_low": metrics.get("NRMSE_Low"),
                    "jsd_total": metrics.get("JSD_Total"),
                    "wasserstein_normalized": metrics.get(
                        "Wasserstein_Normalized"
                    ),
                    "sample_structure_score": metrics.get(
                        "Sample_Structure_Score"
                    ),
                }
            )
        score_df = pd.DataFrame(rows)
        if score_df.empty:
            return score_df

        ref_nrmse_total = reference_metrics.get("NRMSE_Total")
        # NRMSE_Low is retained in the candidate record for diagnostics, but
        # it is deliberately excluded from the production AUTO score.  The
        # low-abundance cutoff is an analysis convention. The default
        # random mask samples within strata subject to training support.
        # AUTO therefore uses one
        # reconstruction endpoint, the common-cell NRMSE_Total.
        ref_jsd = reference_metrics.get("JSD_Total")
        ref_wasserstein = reference_metrics.get("Wasserstein_Normalized")

        score_df["nrmse_total_score"] = score_df["nrmse_total"].apply(
            lambda value: MissingValueImputer._reference_improvement_score(
                ref_nrmse_total, value
            )
        )
        score_df["jsd_score"] = score_df["jsd_total"].apply(
            lambda value: MissingValueImputer._reference_improvement_score(
                ref_jsd, value
            )
        )
        score_df["wasserstein_score"] = score_df[
            "wasserstein_normalized"
        ].apply(
            lambda value: MissingValueImputer._reference_improvement_score(
                ref_wasserstein, value
            )
        )

        reconstruction_scores = []
        distribution_scores = []
        top_weights = (
            score_weights
            if score_weights is not None
            else dict(IMPUTATION_WEIGHTS)
        )
        resolve_score_weights(
            top_weights, ("reconstruction", "distribution", "sample_structure")
        )

        def planned_mean(parts: list[tuple[object, float, bool]]) -> float:
            """Do not reward candidate-specific missing metric values."""
            denominator = sum(weight for _, weight, active in parts if active)
            if denominator == 0:
                return float("nan")
            numerator = sum(
                (float(value) if np.isfinite(su.finite_or_nan(value)) else 0)
                * weight
                for value, weight, active in parts
                if active
            )
            return numerator / denominator

        active_total = np.isfinite(su.finite_or_nan(ref_nrmse_total))
        active_jsd = np.isfinite(su.finite_or_nan(ref_jsd))
        active_wd = np.isfinite(su.finite_or_nan(ref_wasserstein))
        active_structure = np.isfinite(
            su.finite_or_nan(reference_metrics.get("Sample_Structure_Score"))
        )
        for row in score_df.itertuples():
            reconstruction_score = planned_mean(
                [(row.nrmse_total_score, 1.0, active_total)]
            )
            distribution_score = planned_mean(
                [
                    (row.jsd_score, 0.50, active_jsd),
                    (row.wasserstein_score, 0.50, active_wd),
                ]
            )
            reconstruction_scores.append(reconstruction_score)
            distribution_scores.append(distribution_score)

        score_df["reconstruction_score"] = reconstruction_scores
        score_df["distribution_preservation_score"] = distribution_scores
        score_df["sample_structure_score"] = pd.to_numeric(
            score_df["sample_structure_score"], errors="coerce"
        )
        component_frame = score_df.rename(
            columns={
                "reconstruction_score": "reconstruction",
                "distribution_preservation_score": "distribution",
                "sample_structure_score": "sample_structure",
            }
        )
        supported = {
            "reconstruction": bool(active_total),
            "distribution": bool(active_jsd or active_wd),
            "sample_structure": bool(active_structure),
        }
        eligible = score_df["status"].eq("ok")
        score_df["auto_score"] = weighted_component_scores(
            component_frame,
            top_weights,
            supported_components=supported,
        ).where(eligible)
        if (
            any(supported.values())
            and eligible.any()
            and score_df["auto_score"].isna().all()
        ):
            raise ValueError(
                "No positive imputation weight applies to input-supported "
                "metrics."
            )
        score_df.attrs["scorecard"] = build_scorecard(
            component_frame,
            stage="imputation",
            profile="reconstruction_benchmark",
            weights=top_weights,
            supported_components=supported,
            eligible_mask=eligible & score_df["eligible_for_auto"],
            tie_breakers=(("nrmse_total", True), ("method", True)),
            metadata={
                "reference_metrics": {
                    key: value
                    for key, value in reference_metrics.items()
                    if key != "holdout_sample_structure"
                }
            },
        )
        score_df.attrs["score_weight_provenance"] = score_weight_provenance(
            score_weights,
            ("reconstruction", "distribution", "sample_structure"),
            defaults=dict(IMPUTATION_WEIGHTS),
        )
        # Keep failed evaluations in the audit snapshot, while the production
        # candidate table retains its successful-evaluations-only contract.
        return score_df.loc[eligible].copy()

    def _select_best_imputation_method(
        self,
        df_log: pd.DataFrame,
        idx_mar: pd.Index,
        target_cols: pd.Index,
        ratio: float = 0.05,
        global_seed: int = DEFAULT_RANDOM_SEED,
        batch_array: Optional[np.ndarray] = None,
        *,
        evaluation_mask: Optional[pd.DataFrame] = None,
        require_eligible: bool = True,
    ) -> tuple:
        """Select a candidate and always clear transient evaluation state."""
        try:
            return self._select_best_imputation_method_impl(
                df_log,
                idx_mar,
                target_cols,
                ratio,
                global_seed,
                batch_array,
                evaluation_mask=evaluation_mask,
                require_eligible=require_eligible,
            )
        finally:
            self._reset_evaluation_state()

    def _select_best_imputation_method_impl(
        self,
        df_log: pd.DataFrame,
        idx_mar: pd.Index,
        target_cols: pd.Index,
        ratio: float = 0.05,
        global_seed: int = DEFAULT_RANDOM_SEED,
        batch_array: Optional[np.ndarray] = None,
        *,
        evaluation_mask: Optional[pd.DataFrame] = None,
        require_eligible: bool = True,
    ) -> tuple:
        """Select an R-route imputer from masked-reconstruction benchmarks."""
        candidates = self.config["auto_methods"]
        candidates = [
            name
            for name in candidates
            if IMPUTATION_METHODS.resolve(name).supports_auto
        ]
        self._implementation_provenance = getattr(
            self, "_implementation_provenance", []
        )
        cache = {}
        self._evaluation_mask = (
            evaluation_mask
            if evaluation_mask is not None
            else self._plan_evaluation_mask(
                df_log.loc[idx_mar, target_cols],
                ratio,
                global_seed,
                batch_array,
            )
        )
        self._masked_delivery_plan = None
        if self._candidate_complete_delivery:
            hidden_training = df_log.loc[idx_mar, target_cols].mask(
                self._evaluation_mask
            )
            self._masked_delivery_plan = self._prepare_masked_delivery(
                hidden_training,
                global_seed,
                validation_mask=self._evaluation_mask,
            )
        reference_metrics, _, _ = self._evaluate_imputation_candidate(
            df_log=df_log,
            idx_mar=idx_mar,
            target_cols=target_cols,
            method="HalfGlobalMinReference",
            ratio=ratio,
            global_seed=global_seed,
            batch_array=batch_array,
        )

        fit_log = (
            logger.debug
            if getattr(self, "_imputation_phase", None) == "mask_sensitivity"
            else logger.info
        )
        for cand in candidates:
            fit_log(f'Simulating "{cand}" on the R-route subset...')
            provenance_start = len(self._implementation_provenance)
            self._block_fit_failures = []
            try:
                emet, tv, pv = self._evaluate_imputation_candidate(
                    df_log=df_log,
                    idx_mar=idx_mar,
                    target_cols=target_cols,
                    method=cand,
                    ratio=ratio,
                    global_seed=global_seed,
                    batch_array=batch_array,
                )
            except RECOVERABLE_IMPUTATION_ERRORS + (
                RBackendUnavailable,
            ) as error:
                logger.warning(
                    "Imputation candidate {} failed (mask {:.0%}, seed {}): {}",
                    cand,
                    ratio,
                    self.config.get("mask_seed"),
                    error,
                )
                emet = {
                    "status": "failed",
                    "reason": str(error),
                    "implementation": self._method_implementation(cand),
                    "implementation_provenance": list(
                        self._implementation_provenance[provenance_start:]
                    ),
                }
                held_out = self._evaluation_mask.to_numpy()
                tv = df_log.loc[idx_mar, target_cols].to_numpy()[held_out]
                pv = np.full(len(tv), np.nan)
                emet.update(
                    masked_count=len(tv),
                    numerical_domain={
                        "target_count": len(tv),
                        "predicted_count": 0,
                        "native_count": 0,
                        "fallback_count": 0,
                        "unresolved_count": len(tv),
                    },
                    prediction_source=np.repeat("unresolved", len(tv)),
                )
            emet["benchmark_role"] = "production"
            emet["eligible_for_auto"] = True
            cache[cand] = (emet, tv, pv)
        self._evaluation_mask = None
        self._evaluation_route_targets = None
        self._masked_delivery_plan = None

        score_df = self._score_imputation_candidates(
            cache,
            reference_metrics,
            score_weights=self.config.get("score_weights"),
        )
        self._imputation_scorecard = score_df.attrs.get("scorecard")
        self._imputation_score_weight_provenance = score_df.attrs.get(
            "score_weight_provenance",
            score_weight_provenance(
                self.config.get("score_weights"),
                ("reconstruction", "distribution", "sample_structure"),
                defaults=dict(IMPUTATION_WEIGHTS),
            ),
        )
        if not score_df.empty and score_df["auto_score"].notna().any():
            score_df = selection_utils.rank_candidates(
                score_df,
                score_column="auto_score",
                tie_breakers=(("nrmse_total", True), ("method", True)),
            )
            self._ranked_imputation_methods = score_df.loc[
                score_df["eligible_for_auto"], "method"
            ].tolist()
            for row in score_df.itertuples():
                metrics = cache[row.method][0]
                metrics["Reconstruction_Score"] = su.finite_or_nan(
                    row.reconstruction_score
                )
                metrics["Distribution_Preservation_Score"] = su.finite_or_nan(
                    row.distribution_preservation_score
                )
                metrics["JSD_Score"] = su.finite_or_nan(row.jsd_score)
                metrics["Wasserstein_Score"] = su.finite_or_nan(
                    row.wasserstein_score
                )
                metrics["Sample_Structure_Score"] = su.finite_or_nan(
                    row.sample_structure_score
                )
                metrics["Auto_Score"] = su.finite_or_nan(row.auto_score)
                metrics["Low_Value_Reference_NRMSE_Total"] = su.finite_or_nan(
                    reference_metrics.get("NRMSE_Total")
                )
                metrics["Low_Value_Reference_NRMSE_Low"] = su.finite_or_nan(
                    reference_metrics.get("NRMSE_Low")
                )
                metrics["Low_Value_Reference_JSD_Total"] = su.finite_or_nan(
                    reference_metrics.get("JSD_Total")
                )
                metrics["Low_Value_Reference_Wasserstein_Normalized"] = (
                    su.finite_or_nan(
                        reference_metrics.get("Wasserstein_Normalized")
                    )
                )
        else:
            # No input-supported evaluation metric: use a transparent stable
            # order, still requiring successful final numerical-domain checks.
            order = ["Median", "KNN", "LLS", "BPCA", "RF", "MinProb", "QRILC"]
            self._ranked_imputation_methods = [
                method
                for method in order
                if method in cache
                and cache[method][0].get("status", "ok") == "ok"
                and cache[method][0]["eligible_for_auto"]
            ]
            self.config["auto_evaluation_status"] = "input_unsupported"

        if not self._ranked_imputation_methods:
            if not require_eligible:
                return None, cache
            raise ValueError("All AUTO imputation candidates failed.")
        selected_method = self._ranked_imputation_methods[0]
        best_score = cache[selected_method][0].get("Auto_Score", float("nan"))
        fit_log(
            f"R-route algorithm selected: {selected_method} "
            f"(score={best_score:.3f})"
        )
        return selected_method, cache

    @property
    def imputation_metrics(self) -> Dict[str, Any]:
        """Extracts key parameters and performance metrics from imputation.

        Returns:
            dict: A structured dictionary of imputation metadata for reporting.
        """
        requested_method = self.config.get("requested_method", "auto")
        selected_method = self.config.get("selected_method", "Unknown")
        selected_label = self.config.get("selected_label", selected_method)
        mnar_meth = self.config.get("mnar_method", "row")
        mnar_frac = self.config.get("mnar_fraction", 0.5)

        status = self.config.get("imputation_status", "Pending")
        routing = getattr(self, "_cell_routing", None)
        route_metrics = routing.summary if routing is not None else {}
        needs_censoring = route_metrics.get("counts", {}).get("left_censored")
        if (
            not needs_censoring
            or mnar_frac is None
            or str(mnar_meth).upper() in {"QRILC", "NOT REQUIRED"}
        ):
            reported_mnar_frac = None
        else:
            reported_mnar_frac = float(mnar_frac)

        def _safe_round(val: object) -> float:
            if pd.isna(val):
                return float("nan")
            return round(float(val), 4)

        raw_results = self.config.get("candidate_results", {})
        candidate_results = []
        candidate_metric_keys = (
            "nrmse_low",
            "nrmse_high",
            "nrmse_total",
            "retained_nrmse",
            "masked_qc_count",
            "masked_subject_count",
            "masked_qc_nrmse",
            "masked_subject_nrmse",
            "jsd_total",
            "wasserstein_total",
            "wasserstein_normalized",
            "reconstruction_score",
            "distribution_preservation_score",
            "jsd_score",
            "wasserstein_score",
            "sample_structure_score",
            "trustworthiness",
            "distance_rank_preservation",
            "distance_scale_preservation",
            "auto_score",
        )
        for method, metrics in raw_results.items():
            metrics = metrics if isinstance(metrics, dict) else {}
            record = {
                "method": method,
                "holdout_diagnostics": metrics.get("holdout_diagnostics", {}),
                "implementation": metrics.get("implementation", "python"),
                "implementation_provenance": metrics.get(
                    "implementation_provenance", []
                ),
                "selected": method == selected_method,
                "benchmark_role": metrics.get("benchmark_role", "production"),
                "eligible_for_auto": metrics.get("eligible_for_auto", True),
                "status": metrics.get("status", "ok"),
                "reason": metrics.get("reason"),
                "numerical_domain": metrics.get("numerical_domain", {}),
                "final_numerical_domain": metrics.get(
                    "final_numerical_domain", {}
                ),
            }
            record.update(
                {
                    metric: _safe_round(metrics.get(metric))
                    for metric in candidate_metric_keys
                }
            )
            candidate_results.append(record)

        is_auto = bool(self.config.get("is_auto", False))
        selected_score = next(
            (
                record["auto_score"]
                for record in candidate_results
                if record["selected"]
            ),
            None,
        )
        valid_scores = sorted(
            (
                score
                for record in candidate_results
                if (score := record.get("auto_score")) is not None
                and np.isfinite(score)
                and record["status"] == "ok"
                and record["eligible_for_auto"]
            ),
            reverse=True,
        )
        selection_margin = (
            valid_scores[0] - valid_scores[1]
            if is_auto and len(valid_scores) > 1
            else None
        )

        role_aware = self.config["imputation_policy"] != "legacy_routes"
        metadata = self.dataset.feature_metadata
        if role_aware and "quality_route" in metadata:
            quality_routes = normalize_route_labels(metadata["quality_route"])
        else:
            quality_routes = self._missingness_labels()
        quality_counts = (
            quality_routes.value_counts()
            if role_aware or status != "Skipped"
            else {}
        )
        regular_count = int(quality_counts.get(R_ROUTE, 0))
        rescue_count = int(quality_counts.get(S_ROUTE, 0))

        # Retrieve the unified QA metrics (JSD) from the data passport
        qa_metrics = self.config.get("imputation_qa_metrics", {})
        censoring_backend = self._method_implementation(
            mnar_meth, censoring=True
        )
        reconstruction_backend = self._method_implementation(selected_method)
        if selected_method in {"Not required", "Unknown"}:
            reconstruction_backend = (
                censoring_backend
                if needs_censoring
                else self._method_implementation(requested_method)
            )
        replay_config = None
        if selected_method in {
            "KNN",
            "Median",
            "LLS",
            "BPCA",
            "MinProb",
            "QRILC",
            "Perseus",
            "RF",
        }:
            replay_config = {
                key: self.config[key]
                for key in sorted(self._RUNTIME_CONFIG_KEYS)
                if key in self.config and self.config[key] is not None
            }
            replay_config.update(
                mar_method=selected_method,
                r_route_implementation=reconstruction_backend,
                s_route_implementation=censoring_backend,
                candidate_completion_policy="complete"
                if self._candidate_complete_delivery
                else "retain",
                global_seed=self.config.get("global_seed", DEFAULT_RANDOM_SEED),
            )

        metrics = {
            "imputation_status": status,
            "evaluation_mask": getattr(self, "_mask_summary", {}),
            "strategies": {
                "s_route_method": (
                    mnar_meth if needs_censoring else "Not required"
                ),
                "s_route_fraction": reported_mnar_frac,
                "mnar_method": (
                    mnar_meth if needs_censoring else "Not required"
                ),
                "mnar_fraction": reported_mnar_frac,
            },
            "selection": {
                "route": "reconstruction" if role_aware else R_ROUTE,
                "requested_implementation": self.config.get(
                    "implementation", "python"
                ),
                "implementation": reconstruction_backend,
                "mnar_implementation": censoring_backend,
                "s_route_implementation": censoring_backend,
                "candidate_completion_policy": "complete"
                if self._candidate_complete_delivery
                else "retain",
                "delivery_policy": "complete"
                if self._complete_delivery
                else "retain",
                "replay_config": replay_config,
                "implementation_provenance": list(
                    getattr(self, "_implementation_provenance", [])
                ),
                "lls_fits": list(getattr(self, "_lls_fit_records", [])),
                "rf_fits": list(getattr(self, "_rf_fit_records", [])),
                "requested_method": requested_method,
                "selected_method": selected_method,
                "selected_label": selected_label,
                "is_auto": is_auto,
                "selected_score": selected_score,
                "selection_margin": selection_margin,
                "candidate_results": candidate_results,
                "scorecard": getattr(self, "_imputation_scorecard", None),
                "score_weight_provenance": getattr(
                    self,
                    "_imputation_score_weight_provenance",
                    score_weight_provenance(
                        self.config.get("score_weights"),
                        ("reconstruction", "distribution", "sample_structure"),
                        defaults=dict(IMPUTATION_WEIGHTS),
                    ),
                ),
                "evaluation_status": self.config.get(
                    "auto_evaluation_status", "evaluated"
                ),
                "benchmark_available": self.config.get(
                    "imputation_benchmark_available", False
                ),
            },
            "feature_distribution": {
                "r_route_count": regular_count,
                "s_route_count": rescue_count,
                "mar_count": regular_count,
                "mnar_count": rescue_count,
            },
            "qa_metrics": qa_metrics,
            "numerical_domain": list(
                getattr(self, "_numerical_domain_records", [])
            ),
            "missingness_routing": {
                "route_definitions": dict(ROUTE_DEFINITIONS),
                "feature_labels_unchanged": True,
                "correction_route": "reconstruction when supported",
                **route_metrics,
            },
            "skip_reason": self.config.get("imputation_skip_reason"),
        }

        return metrics

    def _missingness_labels(self) -> pd.Series:
        """Read canonical operational routes, accepting legacy data labels."""
        return routes_from_metadata(self.dataset.feature_metadata)

    def _fit_retaining_missing(
        self,
        ranked,
        cache,
        is_auto,
        training,
        targets,
        seed,
        output,
        current_evaluation,
    ):
        """Apply the historical whole-candidate numerical output policy."""
        for candidate in ranked:
            provenance_start = len(self._implementation_provenance)
            try:
                proposed = self._run_mar_method(training, candidate, seed)
                proposed, domain = self._repair_output(
                    proposed, training, target_mask=targets
                )
            except RECOVERABLE_IMPUTATION_ERRORS as error:
                if not is_auto:
                    raise
                metrics = cache[candidate][0]
                metrics.update(status="final_fit_failed", reason=str(error))
                if self._imputation_scorecard is not None:
                    for frozen in self._imputation_scorecard["candidates"]:
                        if frozen["method"] == candidate:
                            frozen["eligible"] = False
                    self._imputation_scorecard["metadata"].setdefault(
                        "final_fit_failures", {}
                    )[candidate] = str(error)
                metrics.setdefault("implementation_provenance", []).extend(
                    self._implementation_provenance[provenance_start:]
                )
                logger.warning(
                    "Final {} fit failed. Trying next candidate: {}",
                    candidate,
                    error,
                )
                continue
            evaluation, truth, predictions = (
                cache[candidate] if cache else current_evaluation
            )
            self._numerical_domain_records.append(
                {"phase": "final_mar", "method": candidate, **domain}
            )
            if cache:
                evaluation["final_numerical_domain"] = domain
            evaluation.setdefault("implementation_provenance", []).extend(
                self._implementation_provenance[provenance_start:]
            )
            previous = output.loc[training.index, training.columns]
            output.loc[training.index, training.columns] = previous.where(
                ~targets, proposed
            )
            return candidate, evaluation, truth, predictions
        raise ValueError(
            "All eligible AUTO imputation candidates failed final "
            "output validation. Fixed S-route fills were not changed."
        )

    def transform_imputation(
        self, *, evaluate: bool = True
    ) -> StageResult[MetaboDataset]:
        """Perform imputation without writing files or rendering figures."""
        self._implementation_provenance = []
        self._lls_fit_records = []
        self._rf_fit_records = []
        self._numerical_domain_records = []
        self._reset_evaluation_state()
        self._ranked_imputation_methods = []
        self._block_fit_failures = []
        self._imputation_scorecard = None
        self._mask_summary = {}
        self._mask_entries = pd.DataFrame()
        self._imputation_phase = "final_mnar"
        self._validate_implementation()
        if (
            not evaluate
            and str(self.config.get("mar_method", "AUTO")).upper() == "AUTO"
        ):
            raise ValueError(
                "Final-only imputation requires an explicit method"
            )
        # =====================================================================
        # Parameter Extraction
        # =====================================================================
        # StageRunner resolves defaults, TOML settings, and call-time notebook
        # overrides before this calculation-only method is reached.
        _mnar = self.config.get("mnar_method", "QRILC")
        _frac = self.config.get("mnar_fraction", 0.5)
        requested_mar = self.config.get("mar_method", "Auto")
        _mar = requested_mar
        _knn_k = self.config.get("knn_neighbors", 5)
        _lls_k = self.config.get("lls_neighbors", 15)
        _bpca_k = self.config.get("bpca_components", 2)
        _bpca_max_iter = self.config.get("bpca_max_iter", 100)
        _bpca_tol = self.config.get("bpca_tol", 1e-4)
        _ratio = self.config.get("sim_mask_ratio", 0.05)

        _seed = self.config.get("global_seed", DEFAULT_RANDOM_SEED)
        schema = self.dataset.schema
        types = self.frame.columns.get_level_values(schema.sample_type)
        target_cols = self.frame.columns[
            types.isin([schema.roles.actual, schema.roles.qc])
        ]
        target_matrix = self.frame.loc[:, target_cols].replace(0, np.nan)
        completion_qc_pool = self.config["completion_qc_pool_column"]
        if self._complete_delivery and not len(target_cols):
            raise ValueError(
                "Complete imputation requires at least one QC or Subject "
                "sample."
            )
        if (
            completion_qc_pool is not None
            and completion_qc_pool not in self.dataset.sample_metadata.columns
        ):
            raise ValueError(
                "The imputation QC pool column must be present in sample "
                "metadata."
            )
        missingness = self._missingness_labels()
        routed_metadata = self.dataset.feature_metadata.copy(deep=True)
        if (
            self.config["imputation_policy"] == "legacy_routes"
            or "missingness_type" in routed_metadata
        ):
            routed_metadata["imputation_route"] = missingness
        observed = target_matrix.to_numpy(dtype=float)
        if np.isinf(observed).any() or (observed < 0).any():
            raise ValueError(
                "Imputation requires finite, nonnegative observed "
                "intensities; missing observations may be NaN."
            )
        if self.dataset.context.is_logged or self.dataset.context.is_scaled:
            raise ValueError("Imputation requires unlogged, unscaled data.")
        quality_routes = (
            normalize_route_labels(routed_metadata["quality_route"])
            if "quality_route" in routed_metadata
            else missingness
        )
        routing = plan_cell_routing(
            target_matrix,
            schema,
            routed_metadata,
            quality_routes,
            missingness,
            self._correction_missing_mask(target_matrix),
            self.config["imputation_policy"],
            self.config["censoring_evidence"],
            _mnar,
            qc_pool_column=self.config["completion_qc_pool_column"],
        )
        self._cell_routing = routing
        if self._complete_delivery:
            routing.summary["completion"] = {
                "policy": "complete",
                "excluded_features": [],
                "excluded_samples": [],
                "original_gap_count": 0,
                "delivery_counts": {},
            }
        if "correction_missing_samples" in routed_metadata:
            unresolved = (
                routing.entries.loc[
                    routing.entries.origin.eq("correction")
                    & routing.entries.action.eq("retained_na")
                ]
                .groupby("feature", sort=False)["sample"]
                .agg(tuple)
            )
            routed_metadata["correction_missing_samples"] = [
                unresolved.get(feature, ()) for feature in routed_metadata.index
            ]
        context_updates = {
            "pipeline_stage": "Imputation",
            "extra_attrs": {
                **self.dataset.context.extra_attrs,
                "value_scale": "raw_positive",
            },
        }

        if not target_matrix.isna().any().any():
            logger.info(
                "No missing values detected in target samples. "
                "Bypassing imputation and propagating the matrix unchanged."
            )
            self.config.update(
                {
                    "pipeline_stage": "Imputation",
                    "imputation_status": "Skipped",
                    "imputation_skip_reason": (
                        "No missing values detected in target samples."
                    ),
                    "selected_method": "Not required",
                    "selected_label": "Not required",
                    "requested_method": requested_mar,
                    "is_auto": False,
                    "candidate_results": {},
                    "imputation_qa_metrics": {},
                }
            )
            imputed_dataset = self._to_dataset(
                self.frame,
                context_updates=context_updates,
                feature_metadata=routed_metadata,
            )

            logger.success(
                "Missing value imputation skipped: no missing values found."
            )
            return StageResult(
                data=imputed_dataset,
                audit=ImputationAuditPayload(
                    metric_values=self.imputation_metrics,
                    candidate_results={},
                    requested_method=requested_mar,
                    selected_method="Not required",
                    selected_label="Not required",
                    is_auto=False,
                    mar_feature_count=0,
                    has_candidate_cache=False,
                    skipped=True,
                    route_entries=routing.entries,
                    plot_payload=None,
                ),
            )

        batch_col = self.config.get("batch", "Batch")
        batch_array = target_cols.get_level_values(batch_col).values

        mnar_info = (
            f"{_mnar}"
            if (str(_mnar).upper() == "QRILC")
            else (f"{_mnar} (LOD={_frac}x)")
        )

        mar_spec = IMPUTATION_METHODS.resolve(_mar)
        if mar_spec.key == "AUTO":
            candidates = self.config["auto_methods"]
            mar_info = f"Auto ({', '.join(candidates)})"
        elif mar_spec.key == "KNN":
            mar_info = f"KNN (K={_knn_k})"
        elif mar_spec.key == "LLS":
            mar_info = f"LLS (K={_lls_k})"
        elif mar_spec.key == "BPCA":
            mar_info = f"BPCA (PCs={_bpca_k}, MaxIter={_bpca_max_iter})"
        elif mar_spec.key == "RF":
            mar_info = (
                f"RF (trees={self.config['rf_n_estimators']}, "
                f"MaxIter={self.config['rf_max_iter']})"
            )
        else:
            mar_info = f"{_mar}"

        logger.info(
            "Imputation policy {}: {} reconstruction targets ({}), {} "
            "left-censored "
            "targets ({}), {} retained NA. Evaluation mask: {} at {:.1%}.",
            self.config["imputation_policy"],
            routing.summary["counts"]["reconstruction"],
            mar_info,
            routing.summary["counts"]["left_censored"],
            mnar_info,
            routing.summary["counts"]["retained_na"],
            self.config["mask_strategy"],
            _ratio,
        )

        df_log = np.log1p(
            self.frame.astype(float).replace({0: np.nan})
        ) / np.log(2.0)
        training_log = df_log.copy(deep=True)
        delivered_methods = pd.DataFrame(
            "", index=df_log.index, columns=target_cols
        )
        mnar_targets = routing.left_censored
        mar_targets = routing.reconstruction
        role_aware = self.config["imputation_policy"] != "legacy_routes"

        # =====================================================================
        # S-route: Localized LOD Imputation or QRILC
        # =====================================================================
        feature_metadata = self.dataset.feature_metadata
        idx_mnar = feature_metadata.index[missingness == S_ROUTE].intersection(
            df_log.index
        )

        if role_aware:
            if mnar_targets.to_numpy().any():
                df_log.loc[:, target_cols] = self._fill_documented_censoring(
                    training_log.loc[:, target_cols],
                    mnar_targets,
                    _mnar,
                    _frac,
                    _seed,
                )
                delivered_methods = delivered_methods.mask(
                    mnar_targets & df_log.loc[:, target_cols].notna(),
                    _mnar,
                )
        elif mnar_targets.loc[idx_mnar, target_cols].to_numpy().any():
            logger.info(
                f"Applying {_mnar} to {len(idx_mnar)} S-route features."
            )

            mnar_training = training_log.loc[idx_mnar, target_cols]
            # QRILC fits each sample's distribution across all features.
            # Keep original missingness; R-route fills are not evidence.
            qrilc_training = training_log.loc[:, target_cols]
            if self._method_implementation(_mnar, censoring=True) == "r":
                mnar_imp = self._impute_by_r(
                    qrilc_training,
                    method="QRILC",
                    global_seed=_seed,
                )
            elif str(_mnar).upper() == "QRILC":
                mnar_imp = MissingValueImputer.impute_by_qrilc(
                    df_log=qrilc_training, global_seed=_seed
                )
            else:
                mnar_imp = MissingValueImputer.impute_by_constant(
                    df_log=mnar_training,
                    fraction=_frac,
                    imp_mode=_mnar,
                )

            mnar_imp = mnar_imp.loc[idx_mnar, target_cols]
            mnar_mask = mnar_targets.loc[idx_mnar, target_cols]
            try:
                mnar_imp, domain = self._repair_output(
                    mnar_imp, mnar_training, target_mask=mnar_mask
                )
            except ValueError as error:
                raise ValueError(
                    f"Fixed S-route failed output validation: {error}"
                ) from error
            self._numerical_domain_records.append(
                {"phase": "final_mnar", "method": _mnar, **domain}
            )
            df_log.loc[idx_mnar, target_cols] = mnar_training.where(
                ~mnar_mask, mnar_imp
            )
        else:
            logger.info("S-route index empty. Bypassing special handling.")

        # =====================================================================
        # R-route: Candidate Evaluation and Imputation
        # =====================================================================
        if role_aware:
            # Complete, observed features can also act as predictors and
            # benchmark ground truth.
            observed_features = target_matrix.notna().any(axis=1)
            fit_rows = (
                df_log.index
                if self._complete_delivery
                else df_log.index[observed_features]
            )
            idx_mar = (
                fit_rows if mar_targets.to_numpy().any() else df_log.index[:0]
            )
        else:
            idx_mar = feature_metadata.index[
                missingness == R_ROUTE
            ].intersection(df_log.index)
            idx_mar = idx_mar.union(
                mar_targets.index[mar_targets.any(axis=1)], sort=False
            )
        cache, eval_met, t_vals, p_vals = {}, {}, [], []
        is_auto = mar_spec.key == "AUTO"

        if len(idx_mar) > 0:
            self._imputation_phase = "evaluation_mar"
            evaluation_rows = idx_mar
            if role_aware:
                evaluation_rows = (
                    df_log.index
                    if self._candidate_complete_delivery
                    else df_log.index[observed_features]
                )
            self._evaluation_route_targets = mar_targets.loc[
                evaluation_rows, target_cols
            ]
            if is_auto:
                _mar, cache = self._select_best_imputation_method(
                    training_log,
                    evaluation_rows,
                    target_cols,
                    _ratio,
                    _seed,
                    batch_array,
                    **(
                        {"require_eligible": False}
                        if self._complete_delivery
                        else {}
                    ),
                )
                if _mar is not None:
                    eval_met, t_vals, p_vals = cache[_mar]
                else:
                    self.config["auto_evaluation_status"] = (
                        "no_eligible_candidate"
                    )
            else:
                # Explicit methods may still fit even when optional artificial
                # masking diagnostics fail. AUTO retains its strict exclusion.
                try:
                    if not evaluate:
                        eval_met = {
                            "status": "not_evaluated",
                            "implementation": self._method_implementation(_mar),
                            "eligible_for_auto": False,
                            "benchmark_role": "explicit_only",
                        }
                        t_vals, p_vals = np.array([]), np.array([])
                    else:
                        eval_met, t_vals, p_vals = (
                            self._evaluate_imputation_candidate(
                                training_log,
                                evaluation_rows,
                                target_cols,
                                _mar,
                                _ratio,
                                _seed,
                                batch_array,
                            )
                        )
                except RECOVERABLE_IMPUTATION_ERRORS as error:
                    logger.warning(
                        f"Fixed-method validation failed for {_mar}: {error};"
                        " attempting final fit."
                    )
                    eval_met = {
                        "status": "evaluation_failed",
                        "reason": str(error),
                        "implementation": self._method_implementation(_mar),
                        "Auto_Score": float("nan"),
                    }
                    t_vals, p_vals = np.array([]), np.array([])
                    self._evaluation_mask = None
                    self._evaluation_route_targets = None

            self._imputation_phase = "final_mar"
            logger.info(
                "Fitting {} on original observations for {} reconstruction "
                "targets.",
                _mar,
                routing.summary["counts"]["reconstruction"],
            )
            mar_slice = training_log.loc[idx_mar, target_cols]
            mar_mask = mar_targets.loc[idx_mar, target_cols]
            ranked = self._ranked_imputation_methods or [_mar]
            primary_method = ranked[0] if ranked else None
            if self._complete_delivery:
                remaining = mar_mask.copy()
                selected = _mar
                if selected is not None:
                    candidate = selected
                    self._block_fit_failures = []
                    provenance_start = len(self._implementation_provenance)
                    try:
                        proposed = self._run_mar_method(
                            mar_slice, candidate, _seed
                        )
                        valid = eligible_predictions(
                            proposed, mar_slice, remaining
                        )
                    except RECOVERABLE_IMPUTATION_ERRORS as error:
                        valid = remaining & False
                        self._block_fit_failures.append({"reason": str(error)})
                    attempted = int(remaining.to_numpy().sum())
                    contributed = int(valid.to_numpy().sum())
                    domain = {
                        "target_count": attempted,
                        "predicted_count": contributed,
                        "block_failures": self._block_fit_failures,
                    }
                    self._numerical_domain_records.append(
                        {"phase": "final_mar", "method": candidate, **domain}
                    )
                    if candidate in cache:
                        metrics = cache[candidate][0]
                        metrics["final_numerical_domain"] = domain
                        metrics.setdefault(
                            "implementation_provenance", []
                        ).extend(
                            self._implementation_provenance[provenance_start:]
                        )
                    if contributed:
                        existing = df_log.loc[idx_mar, target_cols]
                        df_log.loc[idx_mar, target_cols] = existing.where(
                            ~valid, proposed
                        )
                        methods = delivered_methods.loc[idx_mar, target_cols]
                        delivered_methods.loc[idx_mar, target_cols] = (
                            methods.mask(valid, candidate)
                        )
                _mar = selected or "No eligible primary method"
                if selected in cache:
                    eval_met, t_vals, p_vals = cache[selected]
            else:
                _mar, eval_met, t_vals, p_vals = self._fit_retaining_missing(
                    ranked if is_auto else [_mar],
                    cache,
                    is_auto,
                    mar_slice,
                    mar_mask,
                    _seed,
                    df_log,
                    (eval_met, t_vals, p_vals),
                )

        # =====================================================================
        # Matrix Reconstruction and Passport Update
        # =====================================================================
        final_log = df_log

        if not self._complete_delivery and not final_log.loc[
            :, target_cols
        ].isna().equals(routing.retained_na):
            raise ValueError(
                "Imputation could not fill all target values. Check feature "
                "coverage and sample roles; no completed result was produced."
            )
        with np.errstate(over="ignore", invalid="ignore"):
            res_val = np.expm1(final_log * np.log(2.0))
        # Preserve actual observations exactly, not a log/exp round trip.
        observed_mask = self.frame.notna() & self.frame.gt(0)
        res_val = res_val.where(~observed_mask, self.frame)
        passthrough = self.frame.columns[~self.frame.columns.isin(target_cols)]
        res_val.loc[:, passthrough] = self.frame.loc[:, passthrough]
        if self._complete_delivery:
            completed = complete_delivery(
                target_matrix,
                res_val,
                routing,
                schema,
                self.config["completion_min_observed"],
                completion_qc_pool,
                delivered_methods,
                primary_method if len(idx_mar) else None,
                _mnar,
            )
            target_cols = completed.columns
            output_cols = res_val.columns[
                res_val.columns.isin(target_cols.union(passthrough))
            ]
            res_val = res_val.loc[completed.index, output_cols].copy()
            res_val.loc[:, target_cols] = completed
            target_values = completed.to_numpy(dtype=float)
        else:
            target_values = res_val.loc[:, target_cols].to_numpy(dtype=float)
            target_values = target_values[~routing.retained_na.to_numpy()]
        if not np.isfinite(target_values).all() or (target_values <= 0).any():
            implementation = self.config.get("implementation", "python")
            raise ValueError(
                f"{implementation} imputation produced nonfinite or "
                "nonpositive intensities after the output policy."
            )
        imputed_frame = pd.DataFrame(res_val).copy(deep=True)
        imputed_frame.attrs.update(self.config)

        display_mar_method = IMPUTATION_METHODS.display_name(_mar)
        if not len(idx_mar):
            _mar = "Not required"
            display_mar_method = "Not required"
            is_auto = False

        eval_source = (
            cache if cache else {display_mar_method: (eval_met, t_vals, p_vals)}
        )
        if not len(idx_mar):
            eval_source = {}
        diagnostics = {}
        if not self._mask_entries.empty:
            withheld = self._mask_entries.loc[
                self._mask_entries.status.eq("held_out")
            ]
            diagnostics = final_holdout_diagnostics(
                eval_source, withheld.feature, withheld["sample"]
            )
        cand_mets = {}
        for m_name, (m_eval, _, _) in eval_source.items():
            cand_mets[m_name] = {
                "holdout_diagnostics": diagnostics.get(m_name, {}),
                "benchmark_role": m_eval.get("benchmark_role", "production"),
                "eligible_for_auto": m_eval.get("eligible_for_auto", True),
                "implementation": m_eval.get(
                    "implementation", self._method_implementation(m_name)
                ),
                "implementation_provenance": m_eval.get(
                    "implementation_provenance", []
                ),
                "status": m_eval.get("status", "ok"),
                "reason": m_eval.get("reason"),
                "numerical_domain": m_eval.get("numerical_domain", {}),
                "final_numerical_domain": m_eval.get(
                    "final_numerical_domain", {}
                ),
                "nrmse_low": m_eval.get("NRMSE_Low", float("nan")),
                "nrmse_high": m_eval.get("NRMSE_High", float("nan")),
                "nrmse_total": m_eval.get("NRMSE_Total", float("nan")),
                "retained_nrmse": m_eval.get(
                    "Retained_NRMSE", m_eval.get("NRMSE_Total")
                ),
                "masked_qc_count": m_eval.get("Masked_QC_Count"),
                "masked_subject_count": m_eval.get("Masked_Subject_Count"),
                "masked_qc_nrmse": m_eval.get("Masked_QC_NRMSE"),
                "masked_subject_nrmse": m_eval.get("Masked_Subject_NRMSE"),
                "jsd_total": m_eval.get("JSD_Total", float("nan")),
                "wasserstein_total": m_eval.get(
                    "Wasserstein_Total", float("nan")
                ),
                "wasserstein_normalized": m_eval.get(
                    "Wasserstein_Normalized", float("nan")
                ),
                "reconstruction_score": m_eval.get(
                    "Reconstruction_Score", float("nan")
                ),
                "distribution_preservation_score": m_eval.get(
                    "Distribution_Preservation_Score", float("nan")
                ),
                "jsd_score": m_eval.get("JSD_Score", float("nan")),
                "wasserstein_score": m_eval.get(
                    "Wasserstein_Score", float("nan")
                ),
                "sample_structure_score": m_eval.get(
                    "Sample_Structure_Score", float("nan")
                ),
                "trustworthiness": m_eval.get("Trustworthiness", float("nan")),
                "distance_rank_preservation": m_eval.get(
                    "Distance_Rank_Preservation", float("nan")
                ),
                "distance_scale_preservation": m_eval.get(
                    "Distance_Scale_Preservation", float("nan")
                ),
                "auto_score": m_eval.get("Auto_Score", float("nan")),
            }
        self.config.update(
            {
                "pipeline_stage": "Imputation",
                "imputation_status": "Partial"
                if routing.summary["retained_target_na_count"]
                else "Completed",
                "imputation_skip_reason": None,
                "selected_method": _mar,
                "selected_label": display_mar_method,
                "requested_method": requested_mar,
                "is_auto": is_auto,
                "mnar_method": _mnar,
                "mnar_fraction": _frac,
                "candidate_results": cand_mets,
            }
        )

        # =====================================================================
        # Quality Metrics and Result Assembly
        # =====================================================================
        logger.info("Calculating imputation-related metrics...")
        comparable_raw = self.frame.loc[
            imputed_frame.index, imputed_frame.columns
        ]
        qa_metrics = (
            self.calc_imp_quality_metrics(
                raw_obj=comparable_raw, imp_obj=imputed_frame
            )
            if evaluate
            else {}
        )
        self.config["imputation_qa_metrics"] = qa_metrics

        imputed_dataset = self._to_dataset(
            imputed_frame,
            context_updates=context_updates,
            feature_metadata=routed_metadata,
        )

        benchmark_results = (
            (cache if cache else {_mar: (eval_met, t_vals, p_vals)})
            if len(idx_mar) > 0
            else {}
        )
        selected_benchmark = benchmark_results.get(_mar)
        routing.summary["fit_feature_count"] = len(idx_mar)
        if not self._mask_entries.empty:
            routing.summary["masked_feature_count"] = int(
                self._mask_entries.loc[
                    self._mask_entries.status.eq("held_out"), "feature"
                ].nunique()
            )
        routing.entries["method"] = routing.entries["action"].map(
            {
                "reconstruction": display_mar_method,
                "left_censored": _mnar,
                "retained_na": "Not applied",
            }
        )
        self.config["imputation_benchmark_available"] = bool(
            selected_benchmark is not None
            and selected_benchmark[0].get("status", "ok") == "ok"
            and len(selected_benchmark[1]) > 0
            and len(selected_benchmark[2]) > 0
        )
        return StageResult(
            data=imputed_dataset,
            audit=ImputationAuditPayload(
                metric_values=self.imputation_metrics,
                candidate_results=benchmark_results,
                selected_method=_mar,
                selected_label=display_mar_method,
                requested_method=requested_mar,
                is_auto=is_auto,
                mar_feature_count=(
                    routing.summary["reconstruction_feature_count"]
                    if role_aware
                    else len(idx_mar)
                ),
                has_candidate_cache=bool(cache),
                skipped=False,
                mask_entries=self._mask_entries,
                route_entries=routing.entries,
                plot_payload=ImputationPlotPayload(
                    scorecard=self._imputation_scorecard or {},
                    missingness_routing=routing.summary,
                    evaluation_mask=self._mask_summary,
                    raw_data=snapshot_dataset(
                        self.dataset.with_intensity(comparable_raw)
                    ),
                    imputed_data=snapshot_dataset(imputed_dataset),
                    sample_structure=structure_stats.calc_sample_structure_diagnostics(
                        raw_obj=comparable_raw,
                        transformed_obj=imputed_frame,
                        seed=int(_seed),
                    ),
                    global_seed=int(
                        self.config.get("global_seed", DEFAULT_RANDOM_SEED)
                    ),
                )
                if evaluate
                else None,
            ),
        )

    def fit_full(self) -> FullFitResult:
        """Final explicit imputation with the production routing/completion
        rules.

        No artificial mask, accuracy evaluation, or plot diagnostics are run.
        """
        started = time.perf_counter()
        result = self.transform_imputation(evaluate=False)
        frame = result.data.annotated_frame()
        seconds = time.perf_counter() - started
        return FullFitResult(
            frame,
            seconds,
            result.audit.selected_method,
            result.audit.metrics["selection"]["implementation"],
            {
                "effective_config": dict(self.config),
                "stage_audit": result.audit,
                "provenance": list(self._implementation_provenance),
                "rf_fits": list(self._rf_fit_records),
                "timing_scope": (
                    "required routing, final imputation and completion; no "
                    "masking/scoring"
                ),
            },
        )

    @log_execution_time
    def run_mask_sensitivity(
        self,
        result: StageResult[MetaboDataset],
        output_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Evaluate additional masks using the Step 04 inputs of this imputer.

        Pass the result of this instance's latest run_imputation. The sweep
        refits the candidates on each new shared mask and preserves the
        production fit. Repeated calls on that result reuse its sweep.
        output_dir is the Step 05 directory used by run_imputation.
        """
        from .sensitivity import export_mask_sensitivity, run_mask_sensitivity
        from ...plotting.base import BasePlotter
        from ...plotting.imputation.mask_sensitivity import (
            save_mask_sensitivity,
        )

        audit = result.require_audit(ImputationAuditPayload)
        routing = getattr(self, "_cell_routing", None)
        if routing is None or routing.entries is not audit.route_entries:
            raise ValueError(
                "Pass the latest imputation result from this Step 04 imputer."
            )
        payload = result.mask_sensitivity
        if payload is None:
            payload = run_mask_sensitivity(self, result)
            result.mask_sensitivity = payload
        if output_dir is not None:
            directory = Path(output_dir)
            artifacts = payload.get("artifacts", {})
            target = (directory / "Mask_Sensitivity").resolve()
            if not {"dashboard_svg", "dashboard_pdf"}.issubset(
                artifacts
            ) or not all(
                Path(path).is_file() and Path(path).parent == target
                for path in artifacts.values()
            ):
                export_mask_sensitivity(payload, directory)
                save_mask_sensitivity(payload, directory)
            BasePlotter.preview_saved_dashboard(
                payload["artifacts"]["dashboard_svg"]
            )
        return payload

    @log_execution_time
    def run_imputation(
        self,
        output_dir: str | None = None,
        **runtime_overrides: object,
    ) -> StageResult[MetaboDataset]:
        """Return the structured missing-value imputation stage result.

        Keyword settings use the same names as the imputation configuration,
        such as ``r_route_method``, ``s_route_method``, ``knn_neighbors``,
        ``bpca_components``, ``sim_mask_ratio``, and ``global_seed``. They
        take precedence over TOML settings and built-in defaults for this
        processor instance.

        Historical ``mar_method``/``mnar_method`` remain accepted aliases;
        saved configuration uses these legacy keys for compatibility.
        """
        runner = ImputationStageRunner(
            processor=self,
            output_dir=output_dir,
            runtime_overrides=runtime_overrides,
            allowed_override_keys=self._RUNTIME_CONFIG_KEYS,
        )
        result = runner.run()
        if runtime_overrides.get(
            "mask_sensitivity", self._mask_requested_at_construction
        ):
            self.run_mask_sensitivity(result, output_dir=output_dir)
        logger.success("Missing value imputation completed successfully.")
        return result
