"""Normalization transformations, candidate evaluation, and selection.

DataNormalizer applies robust-log, TIC, median, PQN, MDFC, quantile, or
VSN transformations and evaluates AUTO candidates with QC RLE, variance,
structure, and sample-preservation metrics. It exports the selected normalized
matrix and its traceable candidate metrics for downstream reporting.
"""

import os
import time
import warnings
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import scipy.stats as stats
from joblib import Parallel, delayed
from loguru import logger
from scipy.spatial.distance import pdist

from ...config import resolve_stage_config
from ...constants import DEFAULT_RANDOM_SEED
from ...config.schema import NORMALIZATION_WEIGHTS
from ...core import DatasetProcessor, MetaboDataset
from ...runtime import joblib_execution_context, log_execution_time
from ...statistics import metrics as su
from ...statistics import sample_structure as structure_stats
from ...statistics import selection as selection_utils
from ...statistics.weights import (
    resolve_score_weights,
    score_weight_provenance,
    weighted_component_scores,
)
from ...statistics.sensitivity import build_scorecard
from ..stage import StageResult
from ..fit import FullFitResult
from ..numeric_domain import inspect_numeric_domain
from .methods import NORMALIZATION_METHODS
from .runner import NormalizationStageRunner
from .vsn import fit_vsn, prepare_vsn_input


# =============================================================================
# Normalization Processor
# =============================================================================
class DataNormalizer(DatasetProcessor):
    """Normalization engine for global sample-wise preprocessing."""

    _RUNTIME_CONFIG_KEYS = frozenset(
        {
            "norm_method",
            "auto_methods",
            "global_seed",
            "n_jobs",
            "implementation",
            "score_weights",
            "qc_pool_column",
        }
    )
    _AUTO_CANDIDATES = (
        "ROBUST_LOG_ONLY",
        "TIC",
        "MEDIAN",
        "PQN",
        "MDFC",
        "QUANTILE",
        "VSN",
    )
    _DEFAULT_EXTERNAL_LOG = {
        "ROBUST_LOG_ONLY": True,
        "TIC": True,
        "MEDIAN": True,
        "PQN": True,
        "MDFC": True,
        "QUANTILE": True,
        "VSN": False,
    }
    _AUTO_SCORE_COMPONENT_WEIGHTS = dict(NORMALIZATION_WEIGHTS)
    _AUTO_CENTERED_CHANGE_COMPONENTS = {
        "rle_alignment_change_score",
        "variance_stabilization_score",
        "qc_structure_change_score",
    }
    _AUTO_STRUCTURE_SCORE_COL = "sample_structure_score"
    _QC_DIAGNOSTIC_METRICS = (
        "rle_center_offset",
        "rle_spread",
        "qc_reference_rle_center_offset",
        "qc_reference_rle_spread",
        "heldout_qc_rle_center_offset",
        "heldout_qc_rle_spread",
        "qc_dispersion_median",
        "mean_variance_abs_rho",
        "mean_variance_abs_slope",
        "qc_structure_distance",
        "qc_pairwise_distance",
    )
    _AUTO_BASELINE_METHOD = "ROBUST_LOG_ONLY"
    _AUTO_CONSERVATIVE_ORDER = {
        "ROBUST_LOG_ONLY": 0,
        "MEDIAN": 1,
        "TIC": 2,
        "PQN": 3,
        "MDFC": 4,
        "VSN": 5,
        "QUANTILE": 6,
    }

    def __init__(
        self,
        data: MetaboDataset,
        pipeline_params: Optional[Dict[str, Any]] = None,
        norm_method: Optional[str] = None,
        global_seed: Optional[int] = None,
        n_jobs: Optional[int] = None,
        implementation: Optional[str] = None,
        score_weights: Optional[Dict[str, float]] = None,
        *,
        auto_methods: Optional[list[str]] = None,
        qc_pool_column: Optional[str] = None,
    ) -> None:
        """Initialize the data normalization engine.

        Args:
            data: Explicit dataset to normalize.
            pipeline_params: Global configuration dictionary from TOML.
            norm_method: Normalization method (e.g., 'Auto', 'VSN', 'Quantile').
            auto_methods: Ordered AUTO selection pool, using defaults if
                omitted.
            qc_pool_column: Sample metadata column identifying QC reference
                materials.
            implementation: 'python' (default) or original R VSN via 'r'.
        """
        super().__init__(data)

        norm_configs = resolve_stage_config(
            pipeline_params,
            "DataNormalizer",
            {
                "norm_method": "Auto",
                "auto_methods": None,
                "implementation": "python",
                "score_weights": None,
                "global_seed": self.config.get(
                    "global_seed", DEFAULT_RANDOM_SEED
                ),
                "n_jobs": self.config.get("n_jobs", -1),
            },
            {
                "norm_method": norm_method,
                "auto_methods": auto_methods,
                "qc_pool_column": qc_pool_column,
                "implementation": implementation,
                "score_weights": score_weights,
                "global_seed": global_seed,
                "n_jobs": n_jobs,
            },
        )
        self.config.update(norm_configs)
        if self.config.get("qc_pool_column") is None:
            self.config["qc_pool_column"] = (pipeline_params or {}).get(
                "MissingValueImputer", {}
            ).get("completion_qc_pool_column") or self.dataset.settings().get(
                "completion_qc_pool_column"
            )

    # =========================================================================
    # Lightweight Auto-normalization Metrics
    # =========================================================================
    @classmethod
    def _uses_external_log_for_method(cls, method: str) -> bool:
        """Return the fixed log-transform policy for a normalization method."""
        method_upper = NORMALIZATION_METHODS.canonicalize(
            method or "ROBUST_LOG_ONLY", strict=False
        )
        return cls._DEFAULT_EXTERNAL_LOG.get(method_upper, True)

    @classmethod
    def _calc_qc_rle_values(
        cls,
        log_df: pd.DataFrame,
        qc_cols: pd.Index,
    ) -> dict[str, float]:
        """Calculate QC-relative log expression center and spread metrics."""
        metrics = {
            "rle_center_offset": float("nan"),
            "rle_spread": float("nan"),
        }
        if len(qc_cols) < 2:
            return metrics

        qc_rle = log_df[qc_cols].sub(log_df.median(axis=1), axis=0)
        return cls._rle_summary(qc_rle)

    @staticmethod
    def _rle_summary(qc_rle: pd.DataFrame) -> dict[str, float]:
        metrics = {"rle_center_offset": np.nan, "rle_spread": np.nan}
        qc_rle = qc_rle.replace([np.inf, -np.inf], np.nan)

        qc_rle_medians = qc_rle.median(axis=0).replace(
            [np.inf, -np.inf], np.nan
        )
        qc_rle_iqrs = qc_rle.quantile(0.75, axis=0) - qc_rle.quantile(
            0.25, axis=0
        )
        qc_rle_medians = qc_rle_medians.dropna()
        qc_rle_iqrs = qc_rle_iqrs.replace([np.inf, -np.inf], np.nan).dropna()

        if not qc_rle_medians.empty:
            metrics["rle_center_offset"] = su.finite_or_nan(
                qc_rle_medians.abs().median()
            )
        if not qc_rle_iqrs.empty:
            metrics["rle_spread"] = su.finite_or_nan(qc_rle_iqrs.median())
        return metrics

    def _qc_pools(self, qc_cols):
        """Use recorded QC materials and retain acquisition order inside each
        batch.
        """
        if not len(qc_cols):
            return []
        schema = self.dataset.schema
        metadata = self.dataset.sample_metadata.loc[
            qc_cols.get_level_values(schema.sample_id)
        ].copy()
        metadata.index = pd.RangeIndex(len(qc_cols))
        metadata = metadata.sort_values(
            [schema.batch, schema.injection_order], kind="stable"
        )
        name = self.config.get("qc_pool_column")
        if name is None:
            return [qc_cols.take(metadata.index)]
        if name not in metadata or metadata[name].isna().any():
            raise ValueError(
                f"Every QC requires a value in qc_pool_column={name!r}."
            )
        return [
            qc_cols.take(part.index)
            for _, part in metadata.groupby(name, sort=False, observed=True)
        ]

    @staticmethod
    def _heldout_qc_residuals(log_df, pools):
        """Compare each QC only to same-material QCs in the other
        acquisition-order folds.
        """
        parts = []
        for pool in pools:
            n_folds = min(len(pool), 5)
            if n_folds < 2:
                continue
            fold_id = np.arange(len(pool)) % n_folds
            for fold in range(n_folds):
                reference = log_df.loc[:, pool[fold_id != fold]].median(axis=1)
                parts.append(
                    log_df.loc[:, pool[fold_id == fold]].sub(reference, axis=0)
                )
        return (
            pd.concat(parts, axis=1)
            if parts
            else pd.DataFrame(index=log_df.index)
        )

    @classmethod
    def _calc_qc_structure_values(
        cls,
        log_df: pd.DataFrame,
        qc_cols: pd.Index,
        max_features: Optional[int] = 5000,
        seed: int = DEFAULT_RANDOM_SEED,
        reference_frame: Optional[pd.DataFrame] = None,
        pools=None,
    ) -> dict[str, Any]:
        """
        Calculate multivariate QC compactness around the pooled-QC centroid.
        """
        metrics: dict[str, Any] = {
            "qc_centroid_distance": pd.Series(dtype=float),
            "qc_centroid_distance_median": float("nan"),
            "qc_centroid_distance_iqr": float("nan"),
            "qc_pairwise_distance": pd.Series(dtype=float),
            "qc_pairwise_distance_median": float("nan"),
        }
        if len(qc_cols) < 3:
            return metrics

        data_df = log_df.replace([np.inf, -np.inf], np.nan).astype(float)
        reference = data_df if reference_frame is None else reference_frame
        center = reference.median(axis=1)
        scale = 1.4826 * reference.sub(center, axis=0).abs().median(axis=1)
        panel = (
            reference.notna().sum(axis=1).ge(3)
            & np.isfinite(scale)
            & scale.gt(0)
        )
        # Select the panel on the input. Every scored distance uses the same
        # features.
        panel &= reference.loc[:, qc_cols].notna().all(axis=1)
        data_df = data_df.loc[panel]
        if data_df.empty:
            return metrics

        if max_features is not None and data_df.shape[0] > max_features:
            rng = np.random.default_rng(seed)
            keep_idx = rng.choice(
                data_df.index, size=max_features, replace=False
            )
            data_df = data_df.loc[keep_idx]

        qc_z = (
            data_df[qc_cols]
            .sub(center.reindex(data_df.index), axis=0)
            .div(scale.reindex(data_df.index), axis=0)
        )
        if qc_z.shape[0] < 2 or not np.isfinite(qc_z.to_numpy()).all():
            return metrics

        centers, pairs = [], []
        for pool in [qc_cols] if pools is None else pools:
            if len(pool) < 3:
                continue
            block = qc_z[pool]
            residual = block.sub(block.median(axis=1), axis=0)
            centers.append(np.sqrt(residual.pow(2).mean(axis=0)))
            pairs.append(
                pdist(block.T, metric="euclidean") / np.sqrt(len(block))
            )
        if not centers:
            return metrics
        distance_series = pd.concat(centers)

        if not distance_series.empty:
            metrics["qc_centroid_distance"] = distance_series
            metrics["qc_centroid_distance_median"] = su.finite_or_nan(
                distance_series.median()
            )
            metrics["qc_centroid_distance_iqr"] = su.series_iqr(distance_series)

        pairwise_dist = np.concatenate(pairs)
        if pairwise_dist.size > 0:
            metrics["qc_pairwise_distance"] = pd.Series(
                pairwise_dist,
                dtype=float,
            )
            metrics["qc_pairwise_distance_median"] = su.finite_or_nan(
                np.nanmedian(pairwise_dist)
            )
        return metrics

    @classmethod
    def _calc_qc_mean_dispersion_table(
        cls,
        log_df: pd.DataFrame,
        qc_cols: pd.Index,
    ) -> pd.DataFrame:
        """Calculate feature-wise QC mean intensity and robust dispersion."""
        qc_log = log_df[qc_cols.intersection(log_df.columns)].astype(float)
        if qc_log.shape[1] < 3:
            return pd.DataFrame(columns=["mean_intensity", "qc_dispersion"])

        feature_mean = qc_log.mean(axis=1, skipna=True)
        feature_center = qc_log.median(axis=1, skipna=True)
        feature_mad = qc_log.sub(feature_center, axis=0).abs().median(axis=1)
        feature_dispersion = feature_mad * 1.4826
        stats_df = pd.DataFrame(
            {
                "mean_intensity": feature_mean,
                "qc_dispersion": feature_dispersion,
            }
        ).replace([np.inf, -np.inf], np.nan)
        stats_df = stats_df.dropna()
        stats_df = stats_df[stats_df["qc_dispersion"] >= 0]
        return stats_df

    @classmethod
    def _calc_qc_variance_trend(
        cls,
        stats_df: pd.DataFrame,
        n_bins: int = 12,
        min_bin_size: int = 10,
    ) -> pd.DataFrame:
        """Bin QC features by mean intensity and summarize dispersion trend."""
        if stats_df.empty:
            return pd.DataFrame(
                columns=[
                    "mean_intensity",
                    "dispersion_median",
                    "dispersion_q25",
                    "dispersion_q75",
                    "n_features",
                ]
            )

        clean_df = stats_df.replace([np.inf, -np.inf], np.nan).dropna()
        if clean_df.shape[0] < max(3 * min_bin_size, 30):
            return pd.DataFrame()

        bin_count = min(n_bins, max(3, int(clean_df.shape[0] // min_bin_size)))
        if bin_count < 3:
            return pd.DataFrame()

        ordered_index = clean_df["mean_intensity"].sort_values().index
        records = []
        for bin_index in np.array_split(ordered_index.to_numpy(), bin_count):
            bin_df = clean_df.loc[bin_index]
            if bin_df.shape[0] < 3:
                continue
            records.append(
                {
                    "mean_intensity": su.finite_or_nan(
                        bin_df["mean_intensity"].median()
                    ),
                    "dispersion_median": su.finite_or_nan(
                        bin_df["qc_dispersion"].median()
                    ),
                    "dispersion_q25": su.finite_or_nan(
                        bin_df["qc_dispersion"].quantile(0.25)
                    ),
                    "dispersion_q75": su.finite_or_nan(
                        bin_df["qc_dispersion"].quantile(0.75)
                    ),
                    "n_features": int(bin_df.shape[0]),
                }
            )
        return pd.DataFrame(records)

    @classmethod
    def _calc_qc_variance_stabilization_values(
        cls,
        log_df: pd.DataFrame,
        qc_cols: pd.Index,
        pools=None,
    ) -> dict[str, Any]:
        """
        Calculate QC mean-dispersion dependence for variance stabilization.
        """
        metrics: dict[str, Any] = {
            "feature_stats": pd.DataFrame(),
            "trend": pd.DataFrame(),
            "qc_dispersion_median": float("nan"),
            "mean_variance_abs_rho": float("nan"),
            "mean_variance_abs_slope": float("nan"),
        }

        feature_stats = [
            cls._calc_qc_mean_dispersion_table(log_df, pool)
            for pool in ([qc_cols] if pools is None else pools)
            if len(pool) >= 3
        ]
        stats_df = pd.concat(feature_stats) if feature_stats else pd.DataFrame()
        if stats_df.shape[0] < 3:
            return metrics

        metrics["feature_stats"] = stats_df
        metrics["trend"] = cls._calc_qc_variance_trend(
            stats_df.reset_index(drop=True)
        )
        metrics["qc_dispersion_median"] = su.finite_or_nan(
            stats_df["qc_dispersion"].median()
        )

        rho_val = (
            stats.spearmanr(
                stats_df["mean_intensity"].to_numpy(dtype=float),
                stats_df["qc_dispersion"].to_numpy(dtype=float),
            )[0]
            if stats_df["mean_intensity"].nunique() > 1
            and stats_df["qc_dispersion"].nunique() > 1
            else float("nan")
        )
        metrics["mean_variance_abs_rho"] = abs(su.finite_or_nan(rho_val))

        slope_df = stats_df[stats_df["qc_dispersion"] > 0].copy()
        if slope_df.shape[0] >= 3:
            x_vals = slope_df["mean_intensity"].to_numpy(dtype=float)
            y_vals = np.log2(slope_df["qc_dispersion"].to_numpy(dtype=float))
            finite_mask = np.isfinite(x_vals) & np.isfinite(y_vals)
            if int(finite_mask.sum()) >= 3:
                try:
                    slope_val = stats.theilslopes(
                        y_vals[finite_mask],
                        x_vals[finite_mask],
                    )[0]
                except (ValueError, FloatingPointError):
                    slope_val = float("nan")
                metrics["mean_variance_abs_slope"] = abs(
                    su.finite_or_nan(slope_val)
                )

        return metrics

    def _sample_structure_preservation_metrics(
        self,
        norm_obj: pd.DataFrame,
        max_features: Optional[int] = 5000,
    ) -> dict[str, float]:
        """Quantify local sample structure preservation without labels."""
        return structure_stats.calc_sample_structure_preservation(
            raw_obj=self.frame,
            transformed_obj=norm_obj,
            max_features=max_features,
            seed=int(self.config.get("global_seed", DEFAULT_RANDOM_SEED)),
        )

    @staticmethod
    def _supported_change_score(score_weights, reference_values) -> float:
        """Use input-defined submetrics; lost support invalidates the group.

        Signed changes cannot replace an unavailable submetric with neutral
        zero: that could reward a candidate when the other changes are bad.
        Return NaN instead so the outer score assigns zero contribution.
        """
        planned = [
            (score, weight)
            for (score, weight), before in zip(
                score_weights, reference_values, strict=True
            )
            if np.isfinite(su.finite_or_nan(before))
        ]
        if any(not np.isfinite(score) for score, _ in planned):
            return float("nan")
        return su.fixed_weighted_mean_score(planned, clip_values=False)

    def calc_auto_norm_candidate_results(
        self,
        norm_obj: pd.DataFrame,
    ) -> dict[str, float]:
        """Calculate component scores for Auto normalization."""
        metrics = {
            "rle_center_offset_before": float("nan"),
            "rle_center_offset_after": float("nan"),
            "rle_spread_before": float("nan"),
            "rle_spread_after": float("nan"),
            "qc_dispersion_median_before": float("nan"),
            "qc_dispersion_median_after": float("nan"),
            "mean_variance_abs_rho_before": float("nan"),
            "mean_variance_abs_rho_after": float("nan"),
            "mean_variance_abs_slope_before": float("nan"),
            "mean_variance_abs_slope_after": float("nan"),
            "qc_structure_distance_before": float("nan"),
            "qc_structure_distance_after": float("nan"),
            "qc_pairwise_distance_before": float("nan"),
            "qc_pairwise_distance_after": float("nan"),
            "robust_distance_rank_loss": float("nan"),
            "robust_distance_relative_delta": float("nan"),
            "median_sample_log2_distance_ratio": float("nan"),
            "sample_structure_trustworthiness": float("nan"),
            "sample_structure_rank_preservation": float("nan"),
            "sample_structure_scale_shift_preservation": float("nan"),
            "sample_structure_scale_delta_preservation": float("nan"),
            "sample_structure_scale_preservation": float("nan"),
            "sample_structure_composite_preservation": float("nan"),
            "rle_alignment_change_score": float("nan"),
            "variance_stabilization_score": float("nan"),
            "qc_structure_change_score": float("nan"),
            self._AUTO_STRUCTURE_SCORE_COL: float("nan"),
        }

        # Candidate outputs retain their delivered scale for export, while
        # AUTO scoring compares all candidates through one log-like view.
        log_raw = su._extract_log2_target(self.frame)
        log_norm = su._extract_log2_target(norm_obj)
        if (
            log_raw is None
            or log_raw.empty
            or log_norm is None
            or log_norm.empty
        ):
            return metrics

        log_raw, log_norm = su.align_paired_matrices(log_raw, log_norm)
        if log_raw.empty or log_norm.empty:
            return metrics

        sample_type = self.dataset.schema.sample_type
        qc_label = self.dataset.schema.roles.qc
        raw_qc_mask = (
            self.frame.columns.get_level_values(sample_type) == qc_label
        )
        norm_qc_mask = (
            norm_obj.columns.get_level_values(sample_type) == qc_label
        )
        qc_cols = (
            self.frame.columns[raw_qc_mask]
            .intersection(norm_obj.columns[norm_qc_mask])
            .intersection(log_raw.columns)
            .intersection(log_norm.columns)
        )
        pools = self._qc_pools(qc_cols)
        usable_pools = [pool for pool in pools if len(pool) >= 2]
        metrics["rle_reference_qc_count"] = sum(
            len(pool) for pool in usable_pools
        )
        metrics["rle_reference_folds"] = max(
            (min(len(pool), 5) for pool in usable_pools), default=0
        )
        metrics["qc_reference_pool_count"] = len(pools)
        if len(qc_cols) >= 2:
            rle_before = self._calc_qc_rle_values(log_raw, qc_cols)
            rle_after = self._calc_qc_rle_values(log_norm, qc_cols)
            # Save both descriptive references alongside the held-out QC scoring
            # reference.
            for phase, frame in (("before", log_raw), ("after", log_norm)):
                within_qc = self._calc_qc_rle_values(
                    frame.loc[:, qc_cols], qc_cols
                )
                for name, value in within_qc.items():
                    metrics[f"qc_reference_{name}_{phase}"] = value
            metrics["rle_center_offset_before"] = rle_before[
                "rle_center_offset"
            ]
            metrics["rle_center_offset_after"] = rle_after["rle_center_offset"]
            metrics["rle_spread_before"] = rle_before["rle_spread"]
            metrics["rle_spread_after"] = rle_after["rle_spread"]

            heldout = {}
            for phase, frame in (("before", log_raw), ("after", log_norm)):
                residuals = self._heldout_qc_residuals(frame, usable_pools)
                heldout[phase] = self._rle_summary(residuals)
                for name, value in heldout[phase].items():
                    metrics[f"heldout_qc_{name}_{phase}"] = value
            rle_before, rle_after = heldout["before"], heldout["after"]
            metrics["rle_alignment_change_score"] = (
                self._supported_change_score(
                    [
                        (
                            su.practical_signed_change_lower_better(
                                rle_before["rle_center_offset"],
                                rle_after["rle_center_offset"],
                                min_rel_change=0.01,
                            ),
                            3.0,
                        ),
                        (
                            su.practical_signed_change_lower_better(
                                rle_before["rle_spread"],
                                rle_after["rle_spread"],
                                min_rel_change=0.01,
                            ),
                            2.0,
                        ),
                    ],
                    reference_values=[
                        rle_before["rle_center_offset"],
                        rle_before["rle_spread"],
                    ],
                )
            )

            qc_log_raw = log_raw[qc_cols].astype(float)
            qc_log_norm = log_norm[qc_cols].astype(float)
            var_before = self._calc_qc_variance_stabilization_values(
                qc_log_raw,
                qc_cols=qc_cols,
                pools=pools,
            )
            var_after = self._calc_qc_variance_stabilization_values(
                qc_log_norm,
                qc_cols=qc_cols,
                pools=pools,
            )
            metrics["qc_dispersion_median_before"] = var_before[
                "qc_dispersion_median"
            ]
            metrics["qc_dispersion_median_after"] = var_after[
                "qc_dispersion_median"
            ]
            metrics["mean_variance_abs_rho_before"] = var_before[
                "mean_variance_abs_rho"
            ]
            metrics["mean_variance_abs_rho_after"] = var_after[
                "mean_variance_abs_rho"
            ]
            metrics["mean_variance_abs_slope_before"] = var_before[
                "mean_variance_abs_slope"
            ]
            metrics["mean_variance_abs_slope_after"] = var_after[
                "mean_variance_abs_slope"
            ]
            metrics["variance_stabilization_score"] = (
                self._supported_change_score(
                    [
                        (
                            su.practical_signed_change_lower_better(
                                var_before["mean_variance_abs_rho"],
                                var_after["mean_variance_abs_rho"],
                                min_abs_change=0.01,
                                min_rel_change=0.02,
                            ),
                            1.0,
                        ),
                        (
                            su.practical_signed_change_lower_better(
                                var_before["qc_dispersion_median"],
                                var_after["qc_dispersion_median"],
                                min_abs_change=0.001,
                                min_rel_change=0.02,
                            ),
                            3.0,
                        ),
                    ],
                    reference_values=[
                        var_before["mean_variance_abs_rho"],
                        var_before["qc_dispersion_median"],
                    ],
                )
            )

        if len(qc_cols) >= 3:
            qc_structure_before = self._calc_qc_structure_values(
                log_raw,
                qc_cols=qc_cols,
                max_features=5000,
                seed=int(self.config.get("global_seed", DEFAULT_RANDOM_SEED)),
                reference_frame=log_raw,
                pools=pools,
            )
            qc_structure_after = self._calc_qc_structure_values(
                log_norm,
                qc_cols=qc_cols,
                max_features=5000,
                seed=int(self.config.get("global_seed", DEFAULT_RANDOM_SEED)),
                reference_frame=log_raw,
                pools=pools,
            )
            metrics["qc_structure_distance_before"] = qc_structure_before[
                "qc_centroid_distance_median"
            ]
            metrics["qc_structure_distance_after"] = qc_structure_after[
                "qc_centroid_distance_median"
            ]
            metrics["qc_pairwise_distance_before"] = qc_structure_before[
                "qc_pairwise_distance_median"
            ]
            metrics["qc_pairwise_distance_after"] = qc_structure_after[
                "qc_pairwise_distance_median"
            ]
            metrics["qc_structure_change_score"] = self._supported_change_score(
                [
                    (
                        su.practical_signed_change_lower_better(
                            qc_structure_before["qc_centroid_distance_median"],
                            qc_structure_after["qc_centroid_distance_median"],
                            min_abs_change=0.005,
                            min_rel_change=0.02,
                        ),
                        2.0,
                    ),
                    (
                        su.practical_signed_change_lower_better(
                            qc_structure_before["qc_pairwise_distance_median"],
                            qc_structure_after["qc_pairwise_distance_median"],
                            min_abs_change=0.005,
                            min_rel_change=0.02,
                        ),
                        1.0,
                    ),
                ],
                reference_values=[
                    qc_structure_before["qc_centroid_distance_median"],
                    qc_structure_before["qc_pairwise_distance_median"],
                ],
            )

        metrics.update(self._sample_structure_preservation_metrics(norm_obj))
        sample_structure_preservation = su.finite_or_nan(
            metrics["sample_structure_composite_preservation"]
        )
        metrics[self._AUTO_STRUCTURE_SCORE_COL] = sample_structure_preservation
        return metrics

    @classmethod
    def _score_normalization_candidates(
        cls,
        records: list[dict[str, object]],
        score_weights: Optional[Dict[str, float]] = None,
    ) -> pd.DataFrame:
        """Score candidates using weighted Auto-normalization components."""
        score_df = pd.DataFrame(records)
        if score_df.empty:
            raise ValueError("No normalization candidates were evaluated.")

        score_df["selected"] = False
        score_df["auto_score"] = np.nan
        score_df["available_metric_weight"] = 0.0

        ok_mask = score_df["status"].eq("ok")

        overall_weight_sum = pd.Series(0.0, index=score_df.index)
        has_supported_metric = pd.Series(False, index=score_df.index)
        supported = {}
        planned_weight = 0.0
        baseline_mask = ok_mask & score_df["method"].eq(
            cls._AUTO_BASELINE_METHOD
        )

        resolved_weights = resolve_score_weights(
            score_weights,
            tuple(cls._AUTO_SCORE_COMPONENT_WEIGHTS),
            defaults=cls._AUTO_SCORE_COMPONENT_WEIGHTS,
        )
        for (
            score_col,
            score_weight,
        ) in resolved_weights.items():
            score_values = pd.to_numeric(
                score_df.get(
                    score_col, pd.Series(np.nan, index=score_df.index)
                ),
                errors="coerce",
            )
            valid_score_mask = ok_mask & np.isfinite(score_values)
            # The input/log-only baseline defines applicable diagnostics.
            # A candidate cannot increase its score by losing a metric.
            applicable = (
                bool(valid_score_mask.loc[baseline_mask].any())
                if baseline_mask.any()
                else bool(valid_score_mask.any())
            )
            supported[score_col] = applicable
            if not applicable:
                continue
            planned_weight += score_weight

            if score_col in cls._AUTO_CENTERED_CHANGE_COMPONENTS:
                baseline_values = score_values.loc[baseline_mask].dropna()
                baseline_value = (
                    float(baseline_values.iloc[0])
                    if not baseline_values.empty
                    else 0.0
                )
                relative_change = (score_values - baseline_value).clip(
                    -1.0, 1.0
                )
                clipped_scores = 0.5 + 0.5 * relative_change
            else:
                clipped_scores = score_values.clip(0.0, 1.0)
            valid_mask = ok_mask & np.isfinite(clipped_scores)
            score_df.loc[valid_mask, score_col] = clipped_scores.loc[valid_mask]
            overall_weight_sum.loc[valid_mask] += score_weight
            has_supported_metric |= valid_mask

        scoreable_mask = ok_mask & has_supported_metric
        eligible_mask = score_df.get(
            "eligible_for_auto", pd.Series(True, index=score_df.index)
        ).astype(bool)
        selection_mask = scoreable_mask & eligible_mask
        if not selection_mask.any():
            raise ValueError(
                "No Auto normalization candidate produced valid metrics."
            )

        score_df["auto_score"] = weighted_component_scores(
            score_df,
            score_weights
            if score_weights is not None
            else cls._AUTO_SCORE_COMPONENT_WEIGHTS,
            supported_components=supported,
        ).where(scoreable_mask)
        structure_weight = resolved_weights[cls._AUTO_STRUCTURE_SCORE_COL]
        structure = score_df[cls._AUTO_STRUCTURE_SCORE_COL]
        score_df["sample_structure_penalty"] = (
            (1.0 - structure.fillna(0.0)) * structure_weight / planned_weight
            if supported[cls._AUTO_STRUCTURE_SCORE_COL]
            else 0.0
        )
        score_df.loc[~scoreable_mask, "sample_structure_penalty"] = np.nan
        score_df["planned_metric_weight"] = planned_weight
        for key, weight in resolved_weights.items():
            score_df[f"weight_{key}"] = weight
        score_df.attrs["score_weight_provenance"] = score_weight_provenance(
            score_weights,
            tuple(cls._AUTO_SCORE_COMPONENT_WEIGHTS),
            defaults=cls._AUTO_SCORE_COMPONENT_WEIGHTS,
        )
        score_df.loc[scoreable_mask, "available_metric_weight"] = (
            overall_weight_sum.loc[scoreable_mask]
        )
        score_df["_conservative_order"] = score_df["method"].map(
            cls._AUTO_CONSERVATIVE_ORDER
        )
        candidate_rank = selection_utils.rank_candidates(
            score_df,
            score_column="auto_score",
            tie_breakers=(("_conservative_order", True), ("method", True)),
            eligible_mask=selection_mask,
        )
        if candidate_rank.empty:
            raise ValueError(
                "No positive normalization weight applies to input-supported "
                "metrics."
            )
        selected_idx = candidate_rank.index[0]

        score_df.loc[selected_idx, "selected"] = True

        margin = selection_utils.selection_margin(candidate_rank["auto_score"])

        score_df["selection_margin"] = margin
        reasons = score_df.get(
            "error", pd.Series(None, index=score_df.index, dtype=object)
        ).copy()
        reasons.loc[ok_mask & ~has_supported_metric] = (
            "No finite input-supported normalization metric."
        )
        reasons.loc[~eligible_mask] = (
            "Scoring reference excluded by auto_methods."
        )
        score_df.attrs["scorecard"] = build_scorecard(
            score_df.assign(ineligibility_reason=reasons),
            stage="normalization",
            profile="full",
            weights=score_weights
            if score_weights is not None
            else cls._AUTO_SCORE_COMPONENT_WEIGHTS,
            supported_components=supported,
            eligible_mask=selection_mask,
            tie_breakers=(("_conservative_order", True), ("method", True)),
            metadata={
                "baseline_method": cls._AUTO_BASELINE_METHOD,
                "sample_structure_max": 1.0,
                "qc_rle_reference": "heldout_same_material",
            },
        )
        return score_df

    @classmethod
    def _summarize_auto_norm_scores(
        cls, score_df: pd.DataFrame
    ) -> pd.DataFrame:
        """Build the concise user-facing Auto normalization summary table."""
        summary_cols = [
            "method",
            "benchmark_role",
            "eligible_for_auto",
            "implementation",
            "implementation_provenance",
            "normalization_applied",
            "log_transform_applied",
            "reference_support",
            "status",
            "fit_status",
            "evaluation_status",
            "selected",
            "auto_score",
            "rle_alignment_change_score",
            "variance_stabilization_score",
            "qc_structure_change_score",
            cls._AUTO_STRUCTURE_SCORE_COL,
            "sample_structure_trustworthiness",
            "sample_structure_rank_preservation",
            "sample_structure_scale_preservation",
            "selection_margin",
            "available_metric_weight",
            "planned_metric_weight",
            "numerical_domain",
            "error",
        ]
        summary = score_df.reindex(columns=summary_cols).copy()
        summary = summary.rename(columns={"auto_score": "overall_score"})

        for col in [
            "overall_score",
            "rle_alignment_change_score",
            "variance_stabilization_score",
            "qc_structure_change_score",
            cls._AUTO_STRUCTURE_SCORE_COL,
            "sample_structure_trustworthiness",
            "sample_structure_rank_preservation",
            "sample_structure_scale_preservation",
            "selection_margin",
        ]:
            summary[col] = pd.to_numeric(summary[col], errors="coerce")

        robust_log_matches = summary.loc[
            summary["method"].eq(cls._AUTO_BASELINE_METHOD), "overall_score"
        ]
        robust_log_score = (
            su.finite_or_nan(robust_log_matches.iloc[0])
            if not robust_log_matches.empty
            else np.nan
        )
        summary["delta_vs_robust_log_only"] = (
            summary["overall_score"] - robust_log_score
        )

        ordered_cols = [
            "method",
            "benchmark_role",
            "eligible_for_auto",
            "implementation",
            "implementation_provenance",
            "normalization_applied",
            "log_transform_applied",
            "reference_support",
            "status",
            "fit_status",
            "evaluation_status",
            "selected",
            "overall_score",
            "rle_alignment_change_score",
            "variance_stabilization_score",
            "qc_structure_change_score",
            cls._AUTO_STRUCTURE_SCORE_COL,
            "sample_structure_trustworthiness",
            "sample_structure_rank_preservation",
            "sample_structure_scale_preservation",
            "delta_vs_robust_log_only",
            "selection_margin",
            "available_metric_weight",
            "planned_metric_weight",
            "numerical_domain",
            "error",
        ]
        diagnostics = [
            f"{metric}_{phase}"
            for metric in cls._QC_DIAGNOSTIC_METRICS
            for phase in ("before", "after")
        ]
        diagnostics.extend(
            [
                "sample_structure_penalty",
                "rle_reference_qc_count",
                "rle_reference_folds",
                "qc_reference_pool_count",
            ]
        )
        return pd.concat(
            [summary[ordered_cols], score_df.reindex(columns=diagnostics)],
            axis=1,
        )

    # =========================================================================
    # Mathematical Operators (Sample-wise & Global)
    # =========================================================================
    @staticmethod
    def calc_tic_normalization(df: pd.DataFrame) -> pd.DataFrame:
        """Apply Total Ion Current (TIC) normalization sample-wise."""
        col_sums = df.sum(axis="index", min_count=1)
        valid = np.isfinite(col_sums) & col_sums.gt(0)
        if not valid.any():
            raise ValueError(
                "TIC has no finite positive sample total for its reference."
            )
        if (df.notna().any(axis="index") & ~valid).any():
            raise ValueError(
                "TIC found a nonpositive or nonfinite observed sample total."
            )
        return (
            df.div(col_sums.where(valid), axis="columns")
            * col_sums[valid].median()
        )

    @staticmethod
    def calc_median_normalization(df: pd.DataFrame) -> pd.DataFrame:
        """Apply Median normalization sample-wise."""
        col_medians = df.median(axis="index").replace(0, 1)
        return df.div(col_medians, axis="columns") * col_medians.median()

    @staticmethod
    def _reference_spectrum(df, qc_cols, method, audit):
        """Record the median reference's source and observed support."""
        has_qc = qc_cols is not None and len(qc_cols) > 0
        pool = df.loc[:, qc_cols] if has_qc else df
        source = "pooled_qc" if has_qc else "all_analytical_samples"
        if not has_qc:
            logger.warning(f"No QCs for {method}. Using the all-sample median.")
        usable = pool.gt(0) & np.isfinite(pool)
        spectrum = pool.where(usable).median(axis="columns")
        if spectrum.isna().all():
            raise ValueError(
                f"{method}: {source} reference has no finite positive values."
            )
        if audit is not None:
            audit.update(
                reference_source=source,
                reference_pool_size=pool.shape[1],
                reference_observed_samples=int(usable.any(axis="index").sum()),
                reference_observed_features=int(spectrum.notna().sum()),
            )
        return spectrum

    @staticmethod
    def calc_pqn_normalization(
        df: pd.DataFrame, qc_cols: pd.Index | None = None, *, audit=None
    ) -> pd.DataFrame:
        """
        Apply Probabilistic Quotient Normalization sample-wise.

        Ref:
            Probabilistic Quotient Normalization as Robust Method to Account
            for Dilution of Complex Biological Mixtures. Application in 1H
            NMR Metabonomics (Anna Chem, 2006)
        """
        df_safe = df.replace({0: np.nan})

        ref_spectrum = DataNormalizer._reference_spectrum(
            df_safe, qc_cols, "PQN", audit
        )
        quotients = df_safe.div(ref_spectrum, axis="index")
        median_quotients = quotients.median(axis="index")

        return df_safe.div(median_quotients, axis="columns").fillna(0)

    @staticmethod
    def calc_vsn_normalization(
        df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """
        Fit sample-wise affine VSN with robust profile likelihood.

        The returned values are already on generalized log2 scale. Sample
        coefficients, the actual output offset, and optimizer diagnostics
        are retained in metadata; no extra log or empirical shift is used.

        Ref:
            Variance stabilization applied to microarray data calibration and
            to the quantification of differential expression (Bioinformatics,
            2002)
        """
        return fit_vsn(df)

    @staticmethod
    def calc_quantile_normalization(df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply Quantile normalization ensuring identically distributed.

        Ref:
            A comparison of normalization methods for high density
            oligonucleotide array data based on variance and bias
            (Bioinformatics, 2003)
        """
        origin_arr = df.to_numpy(dtype=np.float64)
        rows, cols = origin_arr.shape

        sorted_arr = np.sort(origin_arr, axis=0)
        non_nas = rows - np.isnan(sorted_arr).sum(axis=0)
        reference_count = np.count_nonzero(non_nas)
        if not reference_count:
            raise ValueError(
                "Quantile normalization has no observations for its reference."
            )

        row_means = np.zeros(rows, dtype=np.float64)
        x_target = np.linspace(0, 1, rows)

        # Build reference distribution
        for j in range(cols):
            non_na = non_nas[j]
            if non_na == 0:
                continue
            y = sorted_arr[:non_na, j]
            x = np.linspace(0, 1, non_na)
            row_means += np.interp(x_target, x, y)

        row_means /= reference_count

        # Map values to reference
        normed_arr = np.full((rows, cols), np.nan, dtype=np.float64)
        for j in range(cols):
            non_na = non_nas[j]
            if non_na < 2:
                if non_na == 1:
                    valid = ~np.isnan(origin_arr[:, j])
                    normed_arr[valid, j] = row_means[rows // 2]
                continue

            col_data = origin_arr[:, j]
            valid = ~np.isnan(col_data)
            ranks = stats.rankdata(col_data[valid], method="average")
            rank_percentiles = (ranks - 1.0) / (non_na - 1.0)
            interp_vals = np.interp(rank_percentiles, x_target, row_means)
            normed_arr[valid, j] = interp_vals

        res_df = pd.DataFrame(normed_arr, index=df.index, columns=df.columns)
        res_df.attrs.update(df.attrs)
        return res_df

    @staticmethod
    def calc_mdfc_normalization(
        df: pd.DataFrame,
        qc_cols: pd.Index,
        kde_points: int = 1000,
        n_jobs: int = -1,
        *,
        audit=None,
    ) -> pd.DataFrame:
        """Apply Maximal Density Fold Change (MDFC) normalization.

        Filters high-quality features against QC/SQC references, calculates
        the Log2 fold change, and extracts the maximal density peak via KDE.
        Accelerated via chunked joblib multi-processing to maximize CPU
        utilization.

        Ref:
            MAFFIN: metabolomics sample normalization using maximal density
            fold change with high-quality metabolic features and corrected
            signal intensities (Bioinformatics, 2022)
        """
        df_safe = df.replace({0: np.nan})

        ref_spectrum = DataNormalizer._reference_spectrum(
            df_safe, qc_cols, "MDFC", audit
        )

        # Extract strictly decoupled numpy arrays to prevent memory leak
        log2_ref = np.log2(ref_spectrum.replace({0: np.nan})).values
        data_matrix = df_safe.values
        num_samples = data_matrix.shape[1]

        # Pure function: Process a chunk to avoid IPC overhead
        def _process_mdfc_chunk(
            chunk_arr: np.ndarray, ref_arr: np.ndarray, pts: int
        ) -> tuple[np.ndarray, list[dict]]:
            """Process a chunk of samples independently."""
            out_chunk = np.empty_like(chunk_arr, dtype=np.float64)
            num_cols = chunk_arr.shape[1]
            actions = []

            for i in range(num_cols):
                sample_vals = chunk_arr[:, i]
                valid = (
                    (sample_vals > 0)
                    & np.isfinite(sample_vals)
                    & np.isfinite(ref_arr)
                )
                overlap = int(valid.sum())

                # Fallback 1: Insufficient overlapping features
                if overlap < 10:
                    out_chunk[:, i] = sample_vals
                    actions.append(
                        {
                            "action": "passthrough",
                            "reason": "insufficient_overlap",
                            "overlapping_features": overlap,
                        }
                    )
                    continue

                log_fc = np.log2(sample_vals[valid]) - ref_arr[valid]
                clean_log_fc = log_fc[np.isfinite(log_fc)]

                # Fallback 2: Zero variance or extreme data scarcity
                action, reason = "kde", "density_mode"
                if np.var(clean_log_fc) < 1e-8:
                    shift = np.median(clean_log_fc)
                    action, reason = "median_shift", "low_variance"
                else:
                    try:
                        # Kernel Density Estimation
                        kde = stats.gaussian_kde(clean_log_fc)
                        grid = np.linspace(
                            np.min(clean_log_fc), np.max(clean_log_fc), pts
                        )
                        density = kde.evaluate(grid)

                        # Fallback 3: KDE produced flat or invalid density
                        if (
                            np.max(density) == 0
                            or not np.isfinite(density).all()
                        ):
                            shift = np.median(clean_log_fc)
                            action, reason = "median_shift", "invalid_density"
                        else:
                            shift = grid[np.argmax(density)]
                    except (ValueError, np.linalg.LinAlgError):
                        # Fallback 4: KDE singular matrix failure
                        shift = np.median(clean_log_fc)
                        action, reason = "median_shift", "kde_failure"

                # Apply back-transformation
                norm_factor = 2**shift
                out_chunk[:, i] = sample_vals / norm_factor
                actions.append(
                    {
                        "action": action,
                        "reason": reason,
                        "overlapping_features": overlap,
                    }
                )

            return out_chunk, actions

        # Calculate safe threading and optimal chunking strategy
        actual_cores = (os.cpu_count() or 1) if n_jobs == -1 else n_jobs
        safe_n_jobs = max(1, int(actual_cores / 2))

        # Chunk the data matrix to balance the load across processes
        n_chunks = min(num_samples, safe_n_jobs * 4)
        if n_chunks > 0:
            chunks = np.array_split(data_matrix, n_chunks, axis=1)
        else:
            chunks = []

        logger.info(
            f"Executing chunked parallel MDFC "
            f"(backend='loky', cores={safe_n_jobs}, chunks={n_chunks})..."
        )

        # Execute parallel processing via Joblib
        with joblib_execution_context("loky"):
            normed_chunks = Parallel(n_jobs=safe_n_jobs)(
                delayed(_process_mdfc_chunk)(chunk, log2_ref, kde_points)
                for chunk in chunks
            )

        # Reconstruct the output DataFrame
        res_df = pd.DataFrame(
            np.column_stack([chunk for chunk, _ in normed_chunks]),
            index=df.index,
            columns=df.columns,
        )
        res_df.attrs.update(df.attrs)
        if audit is not None:
            actions = [
                row
                for _, chunk_actions in normed_chunks
                for row in chunk_actions
            ]
            audit["sample_actions"] = actions
            audit["scaled_samples"] = sum(
                row["action"] != "passthrough" for row in actions
            )

        return res_df.fillna(0)

    # =========================================================================
    # Normalization Method Execution
    # =========================================================================
    def _extract_ordered_target_matrix(self) -> pd.DataFrame:
        """Return QC and biological samples in the original injection order."""
        df_target = pd.concat([self.qc_data, self.actual_data], axis=1)
        ordered_cols = self.frame.columns.intersection(df_target.columns)
        df_target = df_target[ordered_cols].copy()

        if df_target.empty:
            raise ValueError("No target samples (QC/Actual) available.")
        return df_target

    def _method_implementation(self, method: str) -> str:
        """Use the stage preference for VSN and Python for the other methods."""
        return self.config["implementation"] if method == "VSN" else "python"

    def _apply_normalization_candidate(
        self,
        df_target: pd.DataFrame,
        method: str,
        apply_external_log: bool,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """
        Apply one fixed normalization strategy to an ordered target matrix.
        """
        method = NORMALIZATION_METHODS.canonicalize(
            method or "ROBUST_LOG_ONLY", strict=False
        )
        df_norm = df_target.copy()

        meta_stamps: dict[str, Any] = {
            "norm_method": method,
            "is_logged": False,
            "implementation": self._method_implementation(method),
        }

        # ---------------------------------------------------------------------
        # Category A: Linear Scale Methods and log-only baseline
        # Logic: Normalize first, then robust Log2 for variance stabilization.
        # ---------------------------------------------------------------------
        if method in ["TIC", "MEDIAN", "PQN", "MDFC", "ROBUST_LOG_ONLY"]:
            if method == "TIC":
                df_norm = self.calc_tic_normalization(df_norm)
            elif method == "MEDIAN":
                df_norm = self.calc_median_normalization(df_norm)
            elif method == "PQN":
                qc_cols = self.qc_data.columns
                support = meta_stamps["reference_support"] = {}
                df_norm = self.calc_pqn_normalization(
                    df_norm, qc_cols, audit=support
                )
            elif method == "MDFC":
                qc_cols = self.qc_data.columns
                n_cores = self.config.get("n_jobs", -1)
                support = meta_stamps["reference_support"] = {}
                df_norm = self.calc_mdfc_normalization(
                    df_norm, qc_cols=qc_cols, n_jobs=n_cores, audit=support
                )
                ids = df_target.columns.get_level_values(
                    self.dataset.schema.sample_id
                )
                for sample, action in zip(
                    ids, support["sample_actions"], strict=True
                ):
                    action["sample"] = sample

            meta_stamps["normalization_applied"] = method != "ROBUST_LOG_ONLY"
            if method == "MDFC":
                meta_stamps["normalization_applied"] = (
                    support["scaled_samples"] > 0
                )
            # Do not let robust_log2_transform silently floor a bad linear
            # prediction. Validate on the physical scale before logging.
            self._validate_candidate_domain(
                df_norm, df_target, {"value_scale": "raw_positive"}
            )
            if apply_external_log:
                df_norm = su.robust_log2_transform(df_norm)
                meta_stamps["is_logged"] = True

        # ---------------------------------------------------------------------
        # Category B: Distribution Alignment (Quantile)
        # Logic: Robust Log2 first, then align distributions.
        # ---------------------------------------------------------------------
        elif method == "QUANTILE":
            meta_stamps["normalization_applied"] = True
            self._validate_candidate_domain(
                df_norm, df_target, {"value_scale": "raw_positive"}
            )
            if apply_external_log:
                df_norm = su.robust_log2_transform(df_norm)
                meta_stamps["is_logged"] = True
            df_norm = self.calc_quantile_normalization(df_norm)

        # ---------------------------------------------------------------------
        # Category C: Variance Stabilizing Normalization (VSN)
        # Logic: Intrinsic glog; no external robust Log2.
        # ---------------------------------------------------------------------
        elif method == "VSN":
            meta_stamps["normalization_applied"] = True
            if meta_stamps["implementation"] == "r":
                from ..r_backend import run_r_method

                df_norm, provenance = run_r_method(
                    "VSN",
                    prepare_vsn_input(df_norm),
                    seed=int(self.config["global_seed"]),
                )
                df_norm = df_norm.reindex(index=df_target.index)
                meta_stamps["implementation_provenance"] = [provenance]
            else:
                df_norm, vsn_meta = self.calc_vsn_normalization(df_norm)
                meta_stamps.update(vsn_meta)
            meta_stamps["is_logged"] = True

        else:
            raise ValueError(
                f"Unsupported normalization method: {method}. "
                "Use ROBUST_LOG_ONLY for the log-only baseline."
            )

        meta_stamps["value_scale"] = (
            "vsn_glog"
            if method == "VSN"
            else "log2"
            if meta_stamps["is_logged"]
            else "raw_positive"
        )
        return df_norm, meta_stamps

    @staticmethod
    def _validate_candidate_domain(
        result: pd.DataFrame,
        reference: pd.DataFrame,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        """Check the delivered scale without clipping legitimate glog signs."""
        if not result.index.equals(reference.index) or not (
            result.columns.equals(reference.columns)
        ):
            raise ValueError("Normalization changed output identities.")
        values = result.to_numpy(dtype=float)
        observed = np.isfinite(reference.to_numpy(dtype=float))
        finite = np.isfinite(values)
        report = {
            **inspect_numeric_domain(result),
            "value_scale": metadata["value_scale"],
            "observed_reference_count": int(observed.sum()),
            "new_missing_count": int((observed & ~finite).sum()),
            "observed_coverage": (
                float(finite[observed].mean()) if observed.any() else None
            ),
            "policy": "preserve_signed_transform; require_valid_predictions",
        }
        metadata["numerical_domain"] = report
        if not observed.any() or not finite[observed].all():
            raise ValueError(
                "Normalization lost observed values or has no valid support."
            )
        if np.isinf(values).any():
            raise ValueError("Normalization produced infinite output.")
        if (
            metadata["value_scale"] == "raw_positive"
            and (values[observed] <= 0).any()
        ):
            raise ValueError("Linear normalization produced nonpositive data.")
        # An existing missing value is not evidence for a fitted zero value.
        result.iloc[:, :] = np.where(observed, values, np.nan)
        return report

    def _finalize_normalized_object(
        self,
        df_norm: pd.DataFrame,
        meta_stamps: dict[str, Any],
    ) -> pd.DataFrame:
        """
        Create a finalized normalized object and clear stale scaling stamps.
        """
        clean_obj = pd.DataFrame(df_norm).copy(deep=True)
        clean_obj.attrs.update(self.config)
        clean_obj.attrs.update(meta_stamps)

        clean_obj.attrs.pop("is_scaled", None)
        clean_obj.attrs.pop("scale_method", None)
        return clean_obj

    def _study_dispersion_delivery(self, result, reference):
        """Detect complete loss of typical variation in biological samples."""
        role = self.dataset.schema.sample_type
        mask = np.asarray(
            reference.columns.get_level_values(role)
            == self.dataset.schema.roles.actual
        )
        before = reference.loc[:, mask].to_numpy(dtype=float)
        after = result.loc[:, mask].to_numpy(dtype=float)
        supported = np.isfinite(before).sum(axis=1) >= 3
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            before_median = np.nanmedian(before, axis=1, keepdims=True)
            after_median = np.nanmedian(after, axis=1, keepdims=True)
            before_mad = np.nanmedian(np.abs(before - before_median), axis=1)
            after_mad = np.nanmedian(np.abs(after - after_median), axis=1)
        variable = supported & (before_mad > 0)
        collapsed = variable & (after_mad == 0)
        return {
            "input_variable_features": int(variable.sum()),
            "collapsed_features": int(collapsed.sum()),
            "complete_collapse": bool(
                variable.any() and collapsed[variable].all()
            ),
        }

    def _select_auto_normalization(
        self, df_target: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Evaluate fixed strategies and select the best normalization method.
        """
        logger.info(
            "Auto normalization evaluates fixed strategies on a "
            "common log-like "
            "view using QC RLE, QC variance stabilization, QC structure, and "
            "sample structure criteria."
        )

        records: list[dict[str, object]] = []
        candidate_outputs: dict[str, tuple[pd.DataFrame, dict[str, Any]]] = {}
        configured = self.config.get("auto_methods")
        candidates = (
            list(self._AUTO_CANDIDATES)
            if configured is None
            else [
                NORMALIZATION_METHODS.canonicalize(name) for name in configured
            ]
        )
        methods_to_evaluate = list(candidates)
        if self._AUTO_BASELINE_METHOD not in methods_to_evaluate:
            methods_to_evaluate.insert(0, self._AUTO_BASELINE_METHOD)

        for method in methods_to_evaluate:
            meta_stamps = {}
            fit_status = "failed"
            apply_external_log = self._uses_external_log_for_method(method)
            logger.info(
                f"Evaluating Auto normalization candidate: {method} "
                f"(log_transform={apply_external_log})."
            )
            try:
                df_norm, meta_stamps = self._apply_normalization_candidate(
                    df_target=df_target,
                    method=method,
                    apply_external_log=apply_external_log,
                )

                domain = self._validate_candidate_domain(
                    df_norm, df_target, meta_stamps
                )
                dispersion = self._study_dispersion_delivery(df_norm, df_target)
                domain["study_dispersion"] = dispersion
                if dispersion["complete_collapse"]:
                    raise ValueError(
                        "Normalization collapsed study-sample MAD to zero "
                        "for every "
                        "originally variable feature. Excluded from AUTO."
                    )
                if meta_stamps.get("vsn_converged") is False:
                    raise ValueError(
                        "VSN optimization did not converge; excluded from AUTO."
                    )
                if method == "MDFC" and not meta_stamps.get(
                    "normalization_applied"
                ):
                    raise ValueError(
                        "MDFC: insufficient feature overlap to scale any "
                        "sample."
                    )

                fit_status = "ok"
                candidate_obj = self._finalize_normalized_object(
                    df_norm, meta_stamps
                )
                candidate_obj.attrs["pipeline_stage"] = "Normalization"
                auto_metrics = self.calc_auto_norm_candidate_results(
                    candidate_obj,
                )

                record = {
                    "method": method,
                    "implementation": meta_stamps["implementation"],
                    "implementation_provenance": meta_stamps.get(
                        "implementation_provenance", []
                    ),
                    "normalization_applied": meta_stamps.get(
                        "normalization_applied", False
                    ),
                    "log_transform_applied": apply_external_log,
                    "status": "ok",
                    "fit_status": "ok",
                    "evaluation_status": "ok",
                    "error": "",
                    "numerical_domain": domain,
                    **auto_metrics,
                }
                candidate_outputs[method] = (df_norm, meta_stamps)
            except Exception as exc:
                logger.warning(
                    f"Auto normalization candidate {method} failed: {exc}"
                )
                record = {
                    "method": method,
                    "implementation": self._method_implementation(method),
                    "implementation_provenance": meta_stamps.get(
                        "implementation_provenance", []
                    ),
                    "normalization_applied": meta_stamps.get(
                        "normalization_applied", False
                    ),
                    "log_transform_applied": apply_external_log,
                    "status": "failed",
                    "fit_status": fit_status,
                    "evaluation_status": "failed"
                    if fit_status == "ok"
                    else "not_run",
                    "error": str(exc),
                    "numerical_domain": meta_stamps.get("numerical_domain"),
                }
                for metric in self._AUTO_SCORE_COMPONENT_WEIGHTS:
                    record[metric] = float("nan")

            # The selected model retains the per-sample actions separately.
            support = meta_stamps.get("reference_support", {})
            record["reference_support"] = {
                key: value
                for key, value in support.items()
                if key != "sample_actions"
            }
            record["eligible_for_auto"] = method in candidates
            record["benchmark_role"] = (
                "production" if method in candidates else "reference"
            )
            records.append(record)

        score_weight_info = score_weight_provenance(
            self.config.get("score_weights"),
            tuple(self._AUTO_SCORE_COMPONENT_WEIGHTS),
            defaults=self._AUTO_SCORE_COMPONENT_WEIGHTS,
        )
        scored_candidates = self._score_normalization_candidates(
            records,
            score_weights=self.config.get("score_weights"),
        )
        auto_summary = self._summarize_auto_norm_scores(scored_candidates)
        score_parts = []
        for _, row in auto_summary.iterrows():
            method_name = str(row["method"])
            status = str(row["status"])
            score = su.finite_or_nan(row.get("overall_score"))
            if row.get("benchmark_role") == "reference":
                score_parts.append(f"{method_name}=scoring reference")
            elif status == "ok" and np.isfinite(score):
                score_parts.append(f"{method_name}={score:.3f}")
            else:
                score_parts.append(f"{method_name}=failed")
        logger.info(
            "Auto normalization candidate scores: " + ", ".join(score_parts)
        )

        selected_row = auto_summary[auto_summary["selected"]].iloc[0]
        selected_method = str(selected_row["method"])
        selected_score = su.finite_or_nan(selected_row["overall_score"])
        selected_margin = su.finite_or_nan(selected_row.get("selection_margin"))

        if np.isfinite(selected_margin):
            logger.info(
                f"Auto normalization selected {selected_method} "
                f"(score={selected_score:.3f}, margin={selected_margin:.3f})."
            )
        else:
            logger.info(
                f"Auto normalization selected {selected_method} "
                f"(score={selected_score:.3f})."
            )

        df_norm, meta_stamps = candidate_outputs[selected_method]
        meta_stamps = dict(meta_stamps)
        meta_stamps.update(
            {
                "selection": {
                    "requested_method": "Auto",
                    "selected_method": selected_method,
                    "selected_label": selected_method,
                    "is_auto": True,
                    "auto_methods": list(candidates),
                    "qc_rle_reference": "heldout_same_material",
                    "sample_structure_max": 1.0,
                    "qc_pool_column": self.config.get("qc_pool_column"),
                    "requested_implementation": self.config.get(
                        "implementation", "python"
                    ),
                    "implementation": meta_stamps["implementation"],
                    "implementation_provenance": meta_stamps.get(
                        "implementation_provenance", []
                    ),
                    "selected_score": selected_score,
                    "selection_margin": selected_margin,
                    "candidate_results": auto_summary.to_dict(orient="records"),
                    "scorecard": scored_candidates.attrs["scorecard"],
                    "score_weight_provenance": score_weight_info,
                    "numerical_domain": meta_stamps.get("numerical_domain"),
                    "reference_support": meta_stamps.get(
                        "reference_support", {}
                    ),
                    "status": "completed",
                },
            }
        )

        return self._finalize_normalized_object(df_norm, meta_stamps)

    def fit_full(self) -> FullFitResult:
        """One explicit normalization fit/transform without plot diagnostics."""
        if str(self.config.get("norm_method", "AUTO")).upper() == "AUTO":
            raise ValueError(
                "fit_full requires an explicit normalization method"
            )
        started = time.perf_counter()
        frame = self.apply_normalization()
        seconds = time.perf_counter() - started
        selection = frame.attrs["selection"]
        return FullFitResult(
            frame,
            seconds,
            self.config["norm_method"],
            selection["implementation"],
            {
                "effective_config": dict(self.config),
                "selection": selection,
                "provenance": selection.get("implementation_provenance", []),
                "native_parameters": {
                    k: v for k, v in frame.attrs.items() if k.startswith("vsn_")
                },
                "timing_scope": (
                    "required preparation, normalization fit and transform; "
                    "no scoring/plots"
                ),
            },
        )

    def apply_normalization(self) -> pd.DataFrame:
        """Execute normalization workflow to generate a Clean_Dataset.

        Implements different execution orders:
        - ROBUST_LOG_ONLY: Robust Log only
        - TIC/Median/PQN/MDFC: Normalization -> Robust Log
        - Quantile: Robust Log -> Normalization
        - VSN: Intrinsic glog
        """
        df_target = self._extract_ordered_target_matrix()
        method = NORMALIZATION_METHODS.canonicalize(
            self.config.get("norm_method", "ROBUST_LOG_ONLY")
            or "ROBUST_LOG_ONLY",
            strict=False,
        )

        if self.dataset.context.is_logged:
            raise ValueError("Normalization input is already log-transformed.")
        if self.dataset.context.is_scaled:
            raise ValueError("Normalization input is already scaled.")

        if method == "AUTO":
            return self._select_auto_normalization(df_target)

        apply_external_log = self._uses_external_log_for_method(method)
        df_norm, meta_stamps = self._apply_normalization_candidate(
            df_target=df_target,
            method=method,
            apply_external_log=apply_external_log,
        )
        domain = self._validate_candidate_domain(
            df_norm, df_target, meta_stamps
        )
        dispersion = self._study_dispersion_delivery(df_norm, df_target)
        domain["study_dispersion"] = dispersion
        if dispersion["complete_collapse"]:
            logger.warning(
                "{} normalization collapsed study-sample MAD to zero for all "
                "variable features.",
                method,
            )
        meta_stamps["selection"] = {
            "requested_method": method,
            "selected_method": method,
            "selected_label": method,
            "is_auto": False,
            "qc_rle_reference": "heldout_same_material",
            "implementation": meta_stamps["implementation"],
            "requested_implementation": self.config["implementation"],
            "implementation_provenance": meta_stamps.get(
                "implementation_provenance", []
            ),
            "selected_score": None,
            "selection_margin": None,
            "candidate_results": [],
            "score_weight_provenance": score_weight_provenance(
                self.config.get("score_weights"),
                tuple(self._AUTO_SCORE_COMPONENT_WEIGHTS),
                defaults=self._AUTO_SCORE_COMPONENT_WEIGHTS,
            ),
            "numerical_domain": domain,
            "reference_support": meta_stamps.get("reference_support", {}),
            "status": (
                "degraded"
                if dispersion["complete_collapse"]
                or meta_stamps.get("vsn_converged") is False
                or (
                    method == "MDFC"
                    and not meta_stamps.get("normalization_applied")
                )
                else "completed"
            ),
        }
        return self._finalize_normalized_object(df_norm, meta_stamps)

    @property
    def normalization_metrics(self) -> Dict[str, Any]:
        """Extracts configuration and QA metrics from the workflow."""
        execution = {
            **self.config,
            **getattr(self, "_normalization_output_attrs", {}),
        }
        curr_stage = execution.get("pipeline_stage", "Unknown")

        selection = execution.get("selection")
        if selection is None:
            requested_method = self.config.get("norm_method", "ROBUST_LOG_ONLY")
            selection = {
                "requested_method": requested_method,
                "selected_method": requested_method,
                "selected_label": requested_method,
                "is_auto": str(requested_method).upper() == "AUTO",
                "selected_score": None,
                "selection_margin": None,
                "candidate_results": [],
            }

        metrics = {
            "current_stage": curr_stage,
            "strategies": {
                "normalization_method": execution.get(
                    "norm_method", "ROBUST_LOG_ONLY"
                ),
                "normalization_applied": execution.get(
                    "normalization_applied", False
                ),
                "log_transform_active": execution.get("is_logged", False),
            },
            "selection": selection,
            "numerical_domain": execution.get("numerical_domain", {}),
        }

        if (
            execution.get("norm_method", "ROBUST_LOG_ONLY").upper() == "VSN"
            and execution.get("implementation", "python") == "python"
        ):
            metrics["vsn_parameters"] = {
                key: value
                for key, value in execution.items()
                if key.startswith("vsn_")
            }

        return metrics

    @log_execution_time
    def run_normalization(
        self,
        output_dir: str | None = None,
        **runtime_overrides: object,
    ) -> StageResult[MetaboDataset]:
        """Return the structured normalization stage result.

        ``norm_method``, ``implementation``, ``global_seed``, or ``n_jobs`` take
        precedence over pipeline configuration and module defaults.
        """
        result = NormalizationStageRunner(
            self,
            output_dir,
            runtime_overrides=runtime_overrides,
            allowed_override_keys=self._RUNTIME_CONFIG_KEYS,
        ).run()
        logger.success("Data normalization completed successfully.")
        return result
