"""Signal-correction orchestration, candidate evaluation, and selection.

SignalCorrector prepares QC, batch, and injection-order inputs; applies a
configured correction method or evaluates AUTO candidates; and records metrics
for QC precision and sample-structure preservation. It writes corrected stage
matrices and audit artifacts while delegating numerical kernels and plotting.
"""

import warnings
import time
from typing import Any, Callable, Dict, Optional, Union

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from ...config import resolve_stage_config, validate_pipeline_params
from ...constants import DEFAULT_RANDOM_SEED
from ...config.schema import (
    CORRECTION_COMPLETE_WEIGHTS,
    CORRECTION_FULL_WEIGHTS,
)
from ...core import DatasetProcessor, MetaboDataset
from ...plotting.payloads import (
    CorrectionPlotPayload,
    snapshot_dataset,
    snapshot_plot_value,
)
from ...runtime import log_execution_time
from ...statistics import metrics as su
from ...statistics import sample_structure as structure_stats
from ...statistics import selection as selection_utils
from ...statistics.weights import (
    resolve_score_weights,
    score_weight_provenance,
    weighted_component_score,
    effective_score_weights,
)
from ...statistics.dispersion import stable_cv, stable_d_ratio
from ...statistics.sensitivity import build_scorecard
from ..audit import CorrectionAuditPayload
from ..numeric_domain import (
    apply_correction_domain,
    require_raw_correction_scale,
)
from ..stage import StageResult
from ..fit import FullFitResult
from .algorithms import (
    _format_correction_method_label,
    _normalize_correction_method,
    _parse_correction_candidate,
)
from .regression import RegressionCorrector
from .metanorm import MetanormRLOESSCorrector
from .metanorm_gam import MetanormGAMCorrector
from .tiger import TIGERCorrector
from .cubic_spline import (
    CUBIC_SPLINE,
    DEFAULT_SPAR_RANGE,
    CubicSplineCorrector,
    spline_fitting_batches,
    spline_training_policy,
)
from .qcrsc import QC_RSC, QC_RSC_MIN_QC, QCRSCCorrector
from .rloess import NativeMetaNormRLOESSCorrector
from .runner import CorrectionStageRunner
from .ruv import QCRUVCorrector
from .ruv_original import OriginalRUVIIICorrector
from .ruv_r import RUVIIIRCorrector
from .serrf import SERRFCorrector
from .serrf_r import SERRFRCorrector
from .waveica import WaveICA2Corrector
from .waveica_r import WaveICARCorrector
from .execution import CorrectionFoldPlan
from .full_blocks import summarize_full_blocks
from .oof_consistency import (
    original_oof_support,
    featurewise_oof_consistency,
    featurewise_heldout_qc_gain,
)
from .qc_validation import (
    QC_SUPPORT_POLICY,
    QCSupportPolicy,
    build_feature_batch_evaluation_support,
    build_fold_manifest,
    build_feature_batch_qc_support,
    resolve_correction_qc_options,
    resolve_qc_folds,
    serialize_inject_order,
    validate_qc_sample_envelope,
)

# Compatibility symbol for downstream monkeypatches and historical imports;
# the canonical RUV-III route below uses ``RUVIIIRCorrector`` explicitly.
RUVCorrector = QCRUVCorrector

FitPredictCallable = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]
CorrectionModel = (
    RandomForestRegressor
    | TransformedTargetRegressor
    | Pipeline
    | FitPredictCallable
)

CORRECTION_TIE_BREAKERS = (
    ("oof_consistency", False),
    ("heldout_qc_gain", False),
    ("oof_rsd_gap", True),
    ("oof_d_ratio_gap", True),
    ("runtime_seconds", True),
    ("eval_rsd", True),
    ("method", True),
)

# Candidate-wide QC counts are evaluated against the least-supported Batch.
# These minima follow the active adapter path, while feature-level missingness
# and distinct-order support remain enforced by the shared support manifest.
AUTO_METHOD_MIN_QC = {
    "MetaNorm-tGAM": 4,  # Batchwise basis dimension is capped at n_QC - 3.
    "MetaNorm-rGAM": 4,
    "TIGER": 2,  # Its internal validation must leave at least one training QC.
    "SERRF": 4,
    "RUV-III": 1,
    "QC-RUV": 1,
    "QC-RLSC": 4,
    QC_RSC: QC_RSC_MIN_QC,
    "QC-SVR": 4,
    "QC-RFSC": 4,
}

PYTHON_MIN_QC_OPTION = {
    "QC-SVR": "svr_min_qc",
    "QC-RFSC": "rfsc_min_qc",
    "SERRF": "serrf_min_qc",
}


def _auto_method_min_qc(method: str, config: dict[str, Any]) -> int:
    """Return the Full-fit minimum. Check OOF requirements on the executed
    plan.
    """
    if method == CUBIC_SPLINE and config["spline_scope"] == "batch":
        return 4
    if method == "MetaNorm-rLOESS":
        # Its GCV optimizer needs at least five neighbours at the upper span
        # bound. Fixed-span fits need five observations and four unique orders.
        return 6 if config.get("rloess_span_selection", "gcv") == "gcv" else 5
    if (
        method in PYTHON_MIN_QC_OPTION
        and config.get("implementation", "python") == "python"
    ):
        return config.get(PYTHON_MIN_QC_OPTION[method], 4)
    return AUTO_METHOD_MIN_QC.get(method, 1)


def bool_series_for_batch(
    table: pd.DataFrame, index: pd.Index, batch: object
) -> pd.Series:
    """Align a feature-Batch eligibility column to a stage matrix."""
    if batch not in table.columns:
        return pd.Series(False, index=index, dtype=bool)
    return table.reindex(index)[batch].fillna(False).astype(bool)


def support_matrix_for_plan(support_manifest, key, frame, batches):
    """Expand feature-by-Batch eligibility into the shared sample mask."""
    table = support_manifest.get(key)
    if not isinstance(table, pd.DataFrame):
        return None
    output = np.zeros(frame.shape, dtype=bool)
    for batch in pd.unique(batches):
        columns = np.flatnonzero(np.asarray(batches) == batch)
        if batch not in table.columns:
            continue
        rows = table[batch].reindex(frame.index).fillna(False).to_numpy(bool)
        output[:, columns] = rows[:, None]
    return output


# =============================================================================
# Signal-Correction Processor
# =============================================================================
def compare_cubic_spline_full(
    dataset: MetaboDataset,
    *,
    pipeline_params=None,
    **options,
) -> dict[str, FullFitResult]:
    """Measure matched Python and R Full fits on the supplied acquisition.

    Each result carries the delivered matrix, measured wall time, QC support,
    implementation provenance, spline diagnostics, and the shared timing scope.
    """
    if {"base_est", "implementation"} & options.keys():
        raise ValueError(
            "The paired comparison selects Cubic spline correction and both "
            "implementations."
        )
    comparison_params = validate_pipeline_params(pipeline_params)
    correction_params = comparison_params.get("SignalCorrector", {})
    # A shared AUTO configuration can include options belonging to other
    # methods. Explicit options still pass through normal method validation.
    for key in (
        "ruv_control_features",
        "ruv_replicate_column",
        "serrf_r_source",
        "waveica_alpha",
    ):
        correction_params.pop(key, None)
    return {
        backend: SignalCorrector(
            dataset,
            pipeline_params=comparison_params,
            base_est=CUBIC_SPLINE,
            implementation=backend,
            **options,
        ).fit_full()
        for backend in ("python", "r")
    }


class _CorrectionDataMap(dict):
    """Allow historical stage lookups without repeating a matrix in exports."""

    _aliases = {
        "RUV corrected": "RUV-III",
        "notame-spline corrected": CubicSplineCorrector.stage_name,
    }

    def __missing__(self, key):
        alias = self._aliases.get(key)
        if alias in self:
            return self[alias]
        raise KeyError(key)

    def get(self, key, default=None):
        """Return the requested value or the default for an unknown key."""
        try:
            return self[key]
        except KeyError:
            return default


class SignalCorrector(DatasetProcessor):
    """
    Quality control-based signal drift correction dispatcher.

    Orchestrates the dynamic execution routing between RegressionCorrector,
    SERRFCorrector, WaveICA2Corrector, and RUVCorrector. Extracts
    domain-specific metadata into pure mathematical arrays to preserve engine
    purity. Manages file exports, dual-mode RSD tracking, and downstream
    visualization diagnostics.
    """

    _R_METHODS = frozenset(
        {
            "MetaNorm-rLOESS",
            "WaveICA 2.0",
            "RUV-III",
            "SERRF",
            "MetaNorm-tGAM",
            "MetaNorm-rGAM",
            "TIGER",
            "QC-RLSC",
            QC_RSC,
            "QC-RFSC",
            "QC-SVR",
            CUBIC_SPLINE,
        }
    )

    def _candidate_implementation(
        self, method: str, candidate_params: dict[str, Any] | None = None
    ) -> str:
        """Use the requested backend when the method implements it."""
        return (
            "r"
            if self.config.get("implementation") == "r"
            and _normalize_correction_method(method) in self._R_METHODS
            else "python"
        )

    _RUNTIME_CONFIG_KEYS = frozenset(
        {
            "base_est",
            "auto_methods",
            "implementation",
            "score_weights_complete",
            "score_weights_full_fallback",
            "loess_span",
            "loess_degree",
            "rlsc_span_selection",
            "rlsc_span_grid",
            "rlsc_span_range",
            "rlsc_gcv_tolerance",
            "rlsc_min_qc",
            "rloess_span_selection",
            "rloess_span",
            "rloess_iterations",
            "spline_scope",
            "spline_spar",
            "spline_spar_range",
            "rf_n_tree",
            "rf_min_samples_leaf",
            "rf_min_samples_split",
            "rf_max_features",
            "rf_bootstrap",
            "rfsc_mode",
            "serrf_n_tree",
            "serrf_corr_features",
            "serrf_r_source",
            "serrf_source_mode",
            "serrf_backend",
            "serrf_batch_size",
            "svr_kernel",
            "svr_c",
            "svr_epsilon",
            "svr_gamma",
            "ruv_k",
            "ruv_control_features",
            "ruv_replicate_column",
            "waveica_components",
            "waveica_cutoff",
            "waveica_alpha",
            "waveica_levels",
            "waveica_spline_knots",
            "waveica_max_iter",
            "regression_backend",
            "regression_batch_size",
            "cv_folds",
            "qc_validation_strategy",
            "fold_seed",
            "model_seed",
            "qc_reserve_boundary_anchors",
            "min_qc_for_correction",
            "svr_min_qc",
            "rfsc_min_qc",
            "serrf_min_qc",
            "serrf_min_samples_split",
            "min_qc_for_oof",
            "min_distinct_orders",
            "inject_order_mode",
            "n_jobs",
            "global_seed",
        }
    )

    def __init__(
        self,
        data: MetaboDataset,
        pipeline_params: Optional[Dict[str, Any]] = None,
        base_est: Optional[str] = None,
        auto_methods: Optional[list[str]] = None,
        loess_span: Optional[float] = None,
        loess_degree: Optional[int] = None,
        rlsc_span_selection: Optional[str] = None,
        rlsc_span_grid: Optional[list[float]] = None,
        rlsc_span_range: Optional[list[float]] = None,
        rlsc_gcv_tolerance: Optional[float] = None,
        rlsc_min_qc: Optional[int] = None,
        rloess_span_selection: Optional[str] = None,
        rloess_span: Optional[float] = None,
        rloess_iterations: Optional[int] = None,
        spline_scope: Optional[str] = None,
        spline_spar: Optional[float] = None,
        spline_spar_range: Optional[tuple[float, float]] = None,
        rf_n_tree: Optional[int] = None,
        rf_min_samples_leaf: Optional[int] = None,
        rf_min_samples_split: Optional[int] = None,
        rf_max_features: Optional[Union[float, str]] = None,
        rf_bootstrap: Optional[bool] = None,
        rfsc_mode: Optional[str] = None,
        serrf_n_tree: Optional[int] = None,
        serrf_source_mode: Optional[str] = None,
        serrf_corr_features: Optional[int] = None,
        serrf_backend: Optional[str] = None,
        serrf_batch_size: Optional[Union[str, int]] = None,
        svr_kernel: Optional[str] = None,
        svr_c: Optional[Union[float, int]] = None,
        svr_epsilon: Optional[float] = None,
        svr_gamma: Optional[Union[str, float]] = None,
        ruv_k: Optional[int] = None,
        waveica_components: Optional[int] = None,
        waveica_cutoff: Optional[float] = None,
        waveica_levels: Optional[int] = None,
        waveica_spline_knots: Optional[int] = None,
        waveica_max_iter: Optional[int] = None,
        regression_backend: Optional[str] = None,
        regression_batch_size: Optional[Union[str, int]] = None,
        cv_folds: Optional[int] = None,
        fold_seed: Optional[int] = None,
        model_seed: Optional[int] = None,
        qc_reserve_boundary_anchors: Optional[bool] = None,
        min_qc_for_correction: Optional[int] = None,
        min_qc_for_oof: Optional[int] = None,
        min_distinct_orders: Optional[int] = None,
        inject_order_mode: Optional[str] = None,
        n_jobs: Optional[int] = None,
        global_seed: Optional[int] = None,
        implementation: Optional[str] = None,
        score_weights_complete: Optional[dict[str, float]] = None,
        score_weights_full_fallback: Optional[dict[str, float]] = None,
        serrf_r_source: Optional[str] = None,
        ruv_control_features: Optional[list[str]] = None,
        ruv_replicate_column: Optional[str] = None,
        waveica_alpha: Optional[float] = None,
        *,
        svr_min_qc: Optional[int] = None,
        rfsc_min_qc: Optional[int] = None,
        serrf_min_qc: Optional[int] = None,
        serrf_min_samples_split: Optional[int] = None,
        notame_spline_scope: Optional[str] = None,
        notame_spar: Optional[float] = None,
        notame_spar_range: Optional[tuple[float, float]] = None,
    ) -> None:
        """Initialize the signal drift correction dispatcher."""
        super().__init__(data)

        sc_configs = resolve_stage_config(
            pipeline_params,
            "SignalCorrector",
            {
                "base_est": "Auto",
                "auto_methods": None,
                "implementation": "python",
                "score_weights_complete": dict(CORRECTION_COMPLETE_WEIGHTS),
                "score_weights_full_fallback": dict(CORRECTION_FULL_WEIGHTS),
                "loess_span": 0.3,
                "loess_degree": 2,
                "rlsc_span_selection": "gcv",
                "rlsc_span_grid": [0.3, 0.5, 0.7],
                "rlsc_span_range": [0.05, 0.95],
                "rlsc_gcv_tolerance": 0.0001220703125,
                "rlsc_min_qc": 7,
                "rloess_span_selection": "gcv",
                "rloess_span": 0.75,
                "rloess_iterations": 4,
                "spline_scope": "global",
                "spline_spar": None,
                "spline_spar_range": DEFAULT_SPAR_RANGE,
                "rf_n_tree": 500,
                "rf_min_samples_leaf": 1,
                "rf_min_samples_split": None,
                "rf_max_features": 1.0,
                "rf_bootstrap": True,
                "rfsc_mode": "batch",
                "serrf_n_tree": 500,
                "serrf_source_mode": "adapted",
                "serrf_corr_features": 10,
                "serrf_r_source": None,
                "serrf_backend": "loky",
                "serrf_batch_size": "auto",
                "svr_kernel": "rbf",
                "svr_c": 1.0,
                "svr_epsilon": 0.1,
                "svr_gamma": 1.0,
                "cv_folds": 5,
                "qc_validation_strategy": "random",
                "fold_seed": None,
                "model_seed": None,
                "qc_reserve_boundary_anchors": False,
                "min_qc_for_correction": None,
                "svr_min_qc": None,
                "rfsc_min_qc": None,
                "serrf_min_qc": None,
                "serrf_min_samples_split": None,
                "min_qc_for_oof": QC_SUPPORT_POLICY.min_qc_for_oof,
                # Resolve this against min_qc_for_correction below so a
                # three-QC full-model configuration receives three distinct
                # orders by default instead of inheriting the four-QC policy.
                "min_distinct_orders": None,
                "inject_order_mode": "serialized",
                "ruv_k": 5,
                "ruv_control_features": None,
                "ruv_replicate_column": None,
                "waveica_components": 10,
                "waveica_cutoff": 0.1,
                "waveica_alpha": 0.0,
                "waveica_levels": None,
                "waveica_spline_knots": 5,
                "waveica_max_iter": 1000,
                "regression_backend": "loky",
                "regression_batch_size": "auto",
                "n_jobs": self.config.get("n_jobs", -1),
                "global_seed": self.config.get(
                    "global_seed", DEFAULT_RANDOM_SEED
                ),
            },
            {
                "base_est": base_est,
                "auto_methods": auto_methods,
                "implementation": implementation,
                "score_weights_complete": score_weights_complete,
                "score_weights_full_fallback": score_weights_full_fallback,
                "loess_span": loess_span,
                "loess_degree": loess_degree,
                "rlsc_span_selection": rlsc_span_selection,
                "rlsc_span_grid": rlsc_span_grid,
                "rlsc_span_range": rlsc_span_range,
                "rlsc_gcv_tolerance": rlsc_gcv_tolerance,
                "rlsc_min_qc": rlsc_min_qc,
                "rloess_span_selection": rloess_span_selection,
                "rloess_span": rloess_span,
                "rloess_iterations": rloess_iterations,
                "spline_scope": spline_scope,
                "spline_spar": spline_spar,
                "spline_spar_range": spline_spar_range,
                "notame_spline_scope": notame_spline_scope,
                "notame_spar": notame_spar,
                "notame_spar_range": notame_spar_range,
                "rf_n_tree": rf_n_tree,
                "rf_min_samples_leaf": rf_min_samples_leaf,
                "rf_min_samples_split": rf_min_samples_split,
                "rf_max_features": rf_max_features,
                "rf_bootstrap": rf_bootstrap,
                "rfsc_mode": rfsc_mode,
                "serrf_n_tree": serrf_n_tree,
                "serrf_source_mode": serrf_source_mode,
                "serrf_corr_features": serrf_corr_features,
                "serrf_r_source": serrf_r_source,
                "serrf_backend": serrf_backend,
                "serrf_batch_size": serrf_batch_size,
                "svr_kernel": svr_kernel,
                "svr_c": svr_c,
                "svr_epsilon": svr_epsilon,
                "svr_gamma": svr_gamma,
                "cv_folds": cv_folds,
                "fold_seed": fold_seed,
                "model_seed": model_seed,
                "qc_reserve_boundary_anchors": qc_reserve_boundary_anchors,
                "min_qc_for_correction": min_qc_for_correction,
                "svr_min_qc": svr_min_qc,
                "rfsc_min_qc": rfsc_min_qc,
                "serrf_min_qc": serrf_min_qc,
                "serrf_min_samples_split": serrf_min_samples_split,
                "min_qc_for_oof": min_qc_for_oof,
                "min_distinct_orders": min_distinct_orders,
                "inject_order_mode": inject_order_mode,
                "ruv_k": ruv_k,
                "ruv_control_features": ruv_control_features,
                "ruv_replicate_column": ruv_replicate_column,
                "waveica_components": waveica_components,
                "waveica_cutoff": waveica_cutoff,
                "waveica_alpha": waveica_alpha,
                "waveica_levels": waveica_levels,
                "waveica_spline_knots": waveica_spline_knots,
                "waveica_max_iter": waveica_max_iter,
                "regression_backend": regression_backend,
                "regression_batch_size": regression_batch_size,
                "n_jobs": n_jobs,
                "global_seed": global_seed,
            },
        )

        # Integrate unified properties into internal attributes dictionary
        self.config.update(sc_configs)
        self._refresh_runtime_config()

    def _refresh_runtime_config(self) -> None:
        """Rebuild correction policies after validated stage overrides."""
        schema = self.dataset.schema
        metadata = self.dataset.sample_metadata
        qc_counts = (
            metadata[schema.sample_type]
            .eq(schema.roles.qc)
            .groupby(metadata[schema.batch], observed=True)
            .sum()
        )
        minimum_batch_qcs = int(qc_counts.min()) if len(qc_counts) else None
        self.support_policy, self._qc_fit_options = (
            resolve_correction_qc_options(
                self.config,
                minimum_batch_qcs,
            )
        )
        self.config["qc_support_policy"] = self.support_policy.as_dict()

    # =========================================================================
    # Domain Preprocessing and Statistical Methods
    # =========================================================================
    @staticmethod
    def _metric_support(
        before,
        after,
        *,
        support_mask=None,
        require_subject=False,
        support_policy=None,
    ):
        """Apply the same per-Batch observation contract to both metrics."""
        configured_policy = support_policy
        if configured_policy is None:
            configured_policy = after.attrs.get("qc_support_policy")
        if isinstance(configured_policy, dict):
            configured_policy = QCSupportPolicy(**configured_policy)
        if configured_policy is None:
            configured_policy = QC_SUPPORT_POLICY
        type_key = before.attrs.get("sample_type", "Sample Type")
        labels = before.attrs.get("sample_dict", {})
        roles = before.columns.get_level_values(type_key)
        batch_key = before.attrs.get("batch", "Batch")
        batches = (
            before.columns.get_level_values(batch_key).to_numpy()
            if batch_key in before.columns.names
            else None
        )
        return build_feature_batch_evaluation_support(
            before,
            after,
            batches,
            np.asarray(roles == labels.get("QC sample", "QC")),
            np.asarray(roles == labels.get("Actual sample", "Sample")),
            support_mask=support_mask,
            require_subject=require_subject,
            support_policy=configured_policy,
        )

    @staticmethod
    def extract_qc_rsd_series(df_obj: pd.DataFrame) -> pd.Series:
        """Extracts the RSD series for QC samples across all features."""
        require_raw_correction_scale(df_obj, context="Correction QC-RSD")
        sample_type_col = df_obj.attrs.get("sample_type", "Sample Type")
        qc_label = df_obj.attrs.get("sample_dict", {}).get("QC sample", "QC")
        mask = df_obj.columns.get_level_values(sample_type_col) == qc_label
        evaluation_support = df_obj.attrs.get("evaluation_support_mask")
        support = SignalCorrector._metric_support(
            df_obj,
            df_obj,
            support_mask=evaluation_support,
        )["evaluation_support_mask"]
        qc_data = df_obj.where(support).loc[:, mask].to_numpy(dtype=float)
        degenerate = df_obj.attrs.get("degenerate_projection", {}).get(
            "feature_ids", []
        )
        if degenerate:
            qc_data[df_obj.index.isin(degenerate), :] = np.nan
        rsd = pd.Series(stable_cv(qc_data, axis=1), index=df_obj.index)
        return rsd.replace([np.inf, -np.inf], np.nan).dropna()

    @staticmethod
    def calculate_median_qc_rsd(df_obj: pd.DataFrame) -> float:
        """Calculates the scalar median RSD of QC samples."""
        rsd_series = SignalCorrector.extract_qc_rsd_series(df_obj)
        if rsd_series.empty:
            return float("nan")
        return float(rsd_series.median())

    @staticmethod
    def calculate_featurewise_d_ratio(
        before_obj: pd.DataFrame,
        after_obj: pd.DataFrame,
        *,
        support_mask: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        """Calculate canonical feature-wise D-ratio diagnostics.

        D-ratio is the technical QC dispersion relative to the combined
        biological and technical dispersion::

            D_i = SD(QC) / sqrt(SD(sample)**2 + SD(QC)**2)

        The returned values are percentages.  ``support_mask`` is always
        established from the original observations when supplied; therefore
        imputed or newly generated cells cannot enlarge the denominator or
        make a candidate appear better by dropping difficult observations.
        ``after_obj`` may contain missing/invalid corrected cells, in which
        case only the fixed original support is evaluated.
        """
        require_raw_correction_scale(
            before_obj, context="Correction D-ratio reference"
        )
        require_raw_correction_scale(
            after_obj, context="Correction D-ratio output"
        )
        before = before_obj.astype(float)
        after = after_obj.reindex(index=before.index, columns=before.columns)
        after = after.astype(float)
        if support_mask is None:
            support_mask = after_obj.attrs.get("evaluation_support_mask")
        metric_support = SignalCorrector._metric_support(
            before,
            after,
            support_mask=support_mask,
            require_subject=True,
            support_policy=after_obj.attrs.get("qc_support_policy"),
        )
        support = metric_support["original_support_mask"].to_numpy(dtype=bool)
        output_support = metric_support["evaluation_support_mask"].to_numpy(
            dtype=bool
        )

        sample_type_col = before.attrs.get("sample_type", "Sample Type")
        labels = before.attrs.get("sample_dict", {})
        qc_label = labels.get("QC sample", "QC")
        actual_label = labels.get("Actual sample", "Sample")
        sample_types = before.columns.get_level_values(sample_type_col)
        qc_mask = np.asarray(sample_types == qc_label, dtype=bool)
        sample_mask = np.asarray(sample_types == actual_label, dtype=bool)
        after_values = after.to_numpy(dtype=float)
        before_values = before.to_numpy(dtype=float)

        baseline = np.full(len(before.index), np.nan, dtype=float)
        current = np.full(len(before.index), np.nan, dtype=float)
        score_support = np.zeros(len(before.index), dtype=bool)
        complete_output = np.zeros(len(before.index), dtype=bool)
        degenerate = set(
            after_obj.attrs.get("degenerate_projection", {}).get(
                "feature_ids", []
            )
        )
        for row in range(len(before.index)):
            q_support = support[row] & qc_mask
            s_support = support[row] & sample_mask
            if not q_support.any() or not s_support.any():
                continue
            q_before = before_values[row, q_support]
            s_before = before_values[row, s_support]
            baseline[row] = stable_d_ratio(q_before, s_before)
            # D=0 is valid descriptive evidence, but has no relative
            # improvement denominator. No intensity-unit epsilon is used.
            score_support[row] = (
                np.isfinite(baseline[row]) and baseline[row] > 0
            )
            if before.index[row] in degenerate:
                continue
            q_after = after_values[row, output_support[row] & qc_mask]
            s_after = after_values[row, output_support[row] & sample_mask]
            current[row] = stable_d_ratio(q_after, s_after)
            complete_output[row] = np.all(~support[row] | output_support[row])

        baseline_series = pd.Series(baseline, index=before.index, dtype=float)
        current_series = pd.Series(current, index=before.index, dtype=float)
        baseline_support = pd.Series(score_support, index=before.index)
        baseline_values = baseline_series.loc[baseline_support]
        current_values = current_series.loc[baseline_support]
        if baseline_values.empty:
            score = float("nan")
            improvement = pd.Series(dtype=float)
        else:
            base = baseline_values.to_numpy(dtype=float)
            curr = current_values.to_numpy(dtype=float)
            finite_current = np.isfinite(curr) & complete_output[score_support]
            improvement_values = np.zeros_like(base, dtype=float)
            improvement_values[finite_current] = (
                base[finite_current] - curr[finite_current]
            ) / base[finite_current]
            improvement = pd.Series(
                np.clip(improvement_values, 0.0, 1.0),
                index=baseline_values.index,
                dtype=float,
            )
            score = float(improvement.mean())
        return {
            "baseline": baseline_series,
            "current": current_series,
            "improvement": improvement,
            "baseline_median": (
                float(baseline_series.median())
                if baseline_series.notna().any()
                else float("nan")
            ),
            "current_median": (
                float(current_series.median())
                if current_series.notna().any()
                else float("nan")
            ),
            "score": score,
            "support_count": int(baseline_support.sum()),
            "evaluated_count": int(
                (
                    current_series.notna().to_numpy()
                    & score_support
                    & complete_output
                ).sum()
            ),
            "support_policy": metric_support["policy"],
            "feature_batch_support": metric_support["records"],
            "degenerate_projection_features": list(degenerate),
        }

    @staticmethod
    def calculate_featurewise_qc_rsd_improvement(
        before_obj: pd.DataFrame,
        after_obj: pd.DataFrame,
    ) -> dict[str, Any]:
        """Calculate paired feature-wise QC-RSD improvement diagnostics."""
        evaluation_support = after_obj.attrs.get("evaluation_support_mask")
        mask = SignalCorrector._metric_support(
            before_obj,
            after_obj,
            support_mask=evaluation_support,
        )["original_support_mask"]
        before_obj = before_obj.where(mask)
        after_obj = after_obj.where(mask)
        before_rsd = SignalCorrector.extract_qc_rsd_series(before_obj)
        after_rsd = SignalCorrector.extract_qc_rsd_series(after_obj)
        support = before_rsd.index[np.isfinite(before_rsd) & (before_rsd > 0)]
        sample_type = before_obj.attrs.get("sample_type", "Sample Type")
        qc_label = before_obj.attrs.get("sample_dict", {}).get(
            "QC sample", "QC"
        )
        qc = before_obj.columns.get_level_values(sample_type) == qc_label
        reference = before_obj.loc[:, qc].to_numpy(dtype=float)
        candidate = after_obj.loc[:, qc].to_numpy(dtype=float)
        candidate_support = after_obj.attrs.get("evaluation_support_mask")
        if isinstance(candidate_support, pd.DataFrame):
            candidate = np.where(
                candidate_support.reindex_like(after_obj)
                .fillna(False)
                .loc[:, qc]
                .to_numpy(dtype=bool),
                candidate,
                np.nan,
            )
        required = np.isfinite(reference) & (reference > 0)
        available = np.isfinite(candidate) & (candidate > 0)
        complete = pd.Series(
            (~required | available).all(axis=1), index=before_obj.index
        )
        after_rsd = after_rsd.loc[complete.reindex(after_rsd.index)]
        # Failed feature outputs cannot improve the median by disappearing.
        # Use zero improvement for them on the fixed original feature set;
        # this is score bookkeeping only, never an imputation of the output.
        scoring_after = after_rsd.reindex(before_rsd.index).fillna(before_rsd)
        median_score = (
            float(
                np.clip(
                    su.relative_change_lower_better(
                        float(before_rsd.median()),
                        float(scoring_after.median()),
                    ),
                    0,
                    1,
                )
            )
            if not before_rsd.empty
            else float("nan")
        )
        common_idx = before_rsd.index.intersection(after_rsd.index, sort=False)
        if common_idx.empty:
            return {
                "score": 0.0 if len(support) else float("nan"),
                "median_score": median_score,
                "median": float("nan"),
                "values": pd.Series(dtype=float),
                "support_count": len(support),
                "evaluated_count": 0,
            }

        before_vals = pd.to_numeric(before_rsd.loc[common_idx], errors="coerce")
        after_vals = pd.to_numeric(after_rsd.loc[common_idx], errors="coerce")
        valid = (
            np.isfinite(before_vals.to_numpy(dtype=float))
            & np.isfinite(after_vals.to_numpy(dtype=float))
            & (before_vals.to_numpy(dtype=float) > 0)
        )
        if not np.any(valid):
            return {
                "score": float("nan"),
                "median_score": median_score,
                "median": float("nan"),
                "values": pd.Series(dtype=float),
            }

        before_vals = before_vals.iloc[np.flatnonzero(valid)]
        after_vals = after_vals.iloc[np.flatnonzero(valid)]
        signed_improvement = (before_vals - after_vals) / before_vals
        signed_improvement = signed_improvement.replace(
            [np.inf, -np.inf], np.nan
        )
        signed_improvement = signed_improvement.dropna()
        if signed_improvement.empty:
            return {
                "score": float("nan"),
                "median_score": median_score,
                "median": float("nan"),
                "values": pd.Series(dtype=float),
            }

        clipped_improvement = signed_improvement.clip(lower=0.0, upper=1.0)
        winsor_low, winsor_high = np.nanpercentile(
            clipped_improvement.to_numpy(dtype=float), [5.0, 95.0]
        )
        winsorized = clipped_improvement.clip(
            lower=winsor_low, upper=winsor_high
        )
        return {
            "score": float(winsorized.reindex(support, fill_value=0).mean()),
            "median_score": median_score,
            "median": float(
                np.nanmedian(signed_improvement.to_numpy(dtype=float))
            ),
            "values": signed_improvement,
            "support_count": len(support),
            "evaluated_count": len(signed_improvement),
        }

    @staticmethod
    def _technical_precision_score(
        median_qc_rsd_score: float,
        featurewise_qc_rsd_score: float,
        supported: tuple[bool, bool],
    ) -> float:
        """Combine the two QC-precision components on fixed support.

        The median QC-RSD and feature-wise QC-RSD improvements are two
        views of the same technical-precision objective.  Input support is
        fixed across candidates: an unavailable input metric is omitted, but
        a candidate that fails to produce that metric contributes zero.
        This keeps AUTO from rewarding a partially reported candidate.
        """
        values = (median_qc_rsd_score, featurewise_qc_rsd_score)
        weight_sum = float(sum(0.5 for use in supported if use))
        if weight_sum <= 0:
            return float("nan")
        weighted = 0.0
        for value, use in zip(values, supported):
            if not use:
                continue
            numeric = su.finite_or_nan(value)
            if np.isfinite(numeric):
                weighted += 0.5 * float(np.clip(numeric, 0.0, 1.0))
        return float(weighted / weight_sum)

    @classmethod
    def _correction_auto_score(
        cls,
        component_values: dict[str, float | None],
        supported_components: dict[str, bool],
        *,
        score_weights: dict[str, float] | None = None,
    ) -> float:
        """Combine named correction dimensions with input-fixed support."""
        if score_weights is None:
            score_weights = dict(
                CORRECTION_COMPLETE_WEIGHTS
                if "heldout_qc_gain" in component_values
                else CORRECTION_FULL_WEIGHTS
            )
        component_keys = tuple(score_weights)
        if component_keys not in {
            tuple(CORRECTION_COMPLETE_WEIGHTS),
            tuple(CORRECTION_FULL_WEIGHTS),
        }:
            # TOML and direct callers may preserve another insertion order.
            allowed = set(component_keys)
            expected = (
                CORRECTION_COMPLETE_WEIGHTS
                if "heldout_qc_gain" in allowed
                else CORRECTION_FULL_WEIGHTS
            )
            if allowed != set(expected):
                raise ValueError(
                    "Correction score weights do not match a supported profile."
                )
            score_weights = {key: score_weights[key] for key in expected}
        resolve_score_weights(
            score_weights, tuple(score_weights), require_all=True
        )
        return weighted_component_score(
            {
                key: float(
                    np.clip(su.finite_or_nan(component_values.get(key)), 0, 1)
                )
                for key in score_weights
            },
            score_weights,
            supported_components=supported_components,
        )

    @staticmethod
    def _qc_performance_score(
        technical_precision_score: float,
        d_ratio_score: float,
        *,
        qc_rsd_supported: bool,
        d_ratio_supported: bool,
    ) -> float:
        """Combine Full-fit QC-RSD improvement and D-ratio improvement
        evenly.
        """
        values = (technical_precision_score, d_ratio_score)
        supported = (qc_rsd_supported, d_ratio_supported)
        active = [
            (
                float(np.clip(su.finite_or_nan(value), 0, 1))
                if np.isfinite(su.finite_or_nan(value))
                else 0.0
            )
            for value, use in zip(values, supported)
            if use
        ]
        return float(np.mean(active)) if active else float("nan")

    @staticmethod
    def _correction_score_payload(values, weights, supported):
        """Use the same common support denominator for scores and bars.

        A missing candidate metric contributes zero; it never removes that
        component's planned weight. Only shared input support removes weight.
        """
        active = effective_score_weights(
            weights,
            supported_components={
                key: supported.get(key, False) for key in weights
            },
        )
        effective = {key: active.get(key, 0.0) for key in weights}
        components = {}
        for key, weight in effective.items():
            value = su.finite_or_nan(values.get(key))
            components[key] = {
                "score": values.get(key),
                "weight": weight,
                "contribution": weight * float(np.clip(value, 0, 1))
                if np.isfinite(value)
                else 0.0,
                "input_supported": bool(supported.get(key, False)),
            }
        return effective, components

    def _correction_feature_metadata(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Track newly missing cells without altering feature route tags."""
        metadata = self.dataset.feature_metadata.copy(deep=True)
        reference = self.frame.to_numpy(dtype=float)
        output = frame.to_numpy(dtype=float)
        newly_missing = (
            np.isfinite(reference)
            & (reference > 0)
            & (~np.isfinite(output) | (output <= 0))
        )
        columns = frame.columns
        sample_ids = (
            columns.get_level_values(self.dataset.schema.sample_id)
            if isinstance(columns, pd.MultiIndex)
            else columns
        )
        previous = metadata.get(
            "correction_missing_samples",
            pd.Series([()] * len(metadata), index=metadata.index),
        )
        records = []
        for row, feature in enumerate(frame.index):
            old = previous.get(feature, ())
            old = old if isinstance(old, (tuple, list)) else ()
            new = sample_ids[newly_missing[row]].tolist()
            records.append(tuple(dict.fromkeys((*old, *new))))
        metadata["correction_missing_samples"] = pd.Series(
            records, index=frame.index, dtype=object
        )
        return metadata

    def _calculate_qc_baseline_means(
        self,
        batch_col: str,
        sample_type_col: str,
        qc_label: str,
        *,
        center: str = "mean",
    ) -> pd.DataFrame:
        """Recover visual baselines with the same QC center as the estimator."""
        qc_df = self.frame.loc[
            :, self.frame.columns.get_level_values(sample_type_col) == qc_label
        ]
        batch_levels = qc_df.columns.get_level_values(batch_col)
        qc_df = qc_df.where(np.isfinite(qc_df) & (qc_df > 0))
        int_base = qc_df.T.groupby(batch_levels).agg(center).T

        base_int_bc = pd.DataFrame(
            index=self.frame.index, columns=self.frame.columns, dtype=float
        )
        for batch in self.frame.columns.get_level_values(batch_col).unique():
            mask = self.frame.columns.get_level_values(batch_col) == batch
            bc_block = pd.concat([int_base[batch]] * mask.sum(), axis=1)
            base_int_bc.loc[:, mask] = bc_block.values

        return base_int_bc

    def _prepare_ruv_control_features(
        self, empirical_ratio: float = 0.05, *, allow_empirical: bool = True
    ) -> pd.Index:
        """Resolve candidate control declarations for training-local selection.

        RUV controls are part of the estimator definition.  Selecting them
        from low-RSD biological features would inspect the complete sample
        matrix before the shared OOF folds are applied and would also treat
        low biological dispersion as evidence of a negative control.  The
        correction dispatcher accepts explicitly configured controls or
        declared internal-standard/ORF features. Each Full/OOF fit then
        checks support and rank using training samples, with an all-feature
        fallback for automatic declarations. The retained
        ``empirical_ratio`` remains a compatibility argument for callers of
        the old private method.  Production correction calls pass
        ``allow_empirical=False`` so OOF folds cannot be selected using the
        complete biological matrix.
        """
        requested = self.config.get("ruv_control_features")
        if requested is not None:
            controls = pd.Index(requested)
            if controls.empty or not controls.is_unique:
                raise ValueError(
                    "RUV control features must be nonempty/unique."
                )
            missing = controls.difference(self.frame.index)
            if len(missing):
                raise ValueError(
                    f"Unknown RUV control features: {list(missing)}"
                )
            logger.info(
                "RUV control features: {} explicitly configured.", len(controls)
            )
            return controls
        is_list = self.valid_internal_standards
        orf_list = self.valid_outlier_reference_features
        base_controls = set(is_list + orf_list)

        valid_ctl = self.frame.index[self.frame.index.isin(base_controls)]
        if not valid_ctl.empty:
            logger.info(
                "RUV control features: {} declared internal standards/"
                "outlier references.",
                len(valid_ctl),
            )
            return valid_ctl
        if allow_empirical:
            # Compatibility path for the private helper's historical callers.
            # The correction dispatcher never enables this branch because it
            # would leak full-matrix biological dispersion into OOF selection.
            if not self.actual_data.empty:
                actual_data = self.actual_data.astype(float)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    rsd = actual_data.std(axis=1, ddof=1) / actual_data.mean(
                        axis=1
                    )
                valid_rsd = rsd.replace([np.inf, -np.inf], np.nan).dropna()
                n_empirical = max(10, int(len(self.frame) * empirical_ratio))
                valid_ctl = valid_rsd.nsmallest(n_empirical).index.intersection(
                    self.frame.index
                )
                logger.warning(
                    "Using the legacy empirical RUV control heuristic only in "
                    "the private helper; production OOF correction disables it."
                )
        if valid_ctl.empty:
            if not allow_empirical:
                logger.info(
                    "RUV has no declared controls; each training fit will "
                    "use all eligible features."
                )
                return valid_ctl
            raise ValueError(
                "RUV requires explicit ruv_control_features or declared "
                "internal-standard/outlier-reference control features."
            )
        return valid_ctl

    def _spline_acquisition_order(self, batches, order):
        """Recover recorded coordinates if the builder offset the batch
        orders.
        """
        offsets = self.dataset.context.extra_attrs.get(
            "injection_order_offsets", {}
        )
        return np.asarray(order, dtype=float) - np.asarray(
            [offsets.get(str(b), 0.0) for b in batches]
        )

    def _spline_support(self, batches, qc, blank, order, folds):
        """Build Full/OOF training support on the spline's observed
        coordinate.
        """
        fit_order = self._spline_acquisition_order(batches, order)
        scope = self.config["spline_scope"]
        fit_batches = spline_fitting_batches(batches, fit_order, scope)
        support = build_feature_batch_qc_support(
            self.frame,
            fit_batches,
            qc,
            fit_order,
            blank_mask=blank,
            fold_ids=folds,
            support_policy=spline_training_policy(self.support_policy),
        )
        if scope == "global":
            for key in ("full_eligible", "oof_eligible"):
                table = support[key]
                support[key] = pd.DataFrame(
                    {b: table["global"] for b in pd.unique(batches)}
                )
        return support

    def _fit_correction_candidate(
        self,
        method,
        candidate_label,
        candidate_params,
        implementation,
        model_seed,
        fold_seed,
        batch_array,
        qc_mask,
        blank_mask,
        order_array,
        sample_type_col,
        support_manifest,
        fold_ids,
        plan,
        *,
        ruv_controls: pd.Index | None = None,
    ):
        """Shared production dispatch for Full-only and evaluated calls."""
        if method in {"RUV-III", "QC-RUV"}:
            if ruv_controls is None:
                ruv_controls = self._prepare_ruv_control_features(
                    allow_empirical=False
                )
            control_source = (
                "explicit"
                if self.config.get("ruv_control_features") is not None
                else "declared"
            )
        # Serialized coordinates are scoped to the estimator.  Batchwise
        # drift models use a Batch-local sequence; joint/global methods
        # use one stable sequence over the complete acquisition.  Fold
        # membership itself is independent of this choice and was built
        # from the observed injection order above.
        candidate_order = np.asarray(order_array, dtype=float)
        coordinate_scope = "observed"
        if method == CUBIC_SPLINE:
            candidate_order = self._spline_acquisition_order(
                batch_array, order_array
            )
            coordinate_scope = f"observed_{self.config['spline_scope']}"
        elif (
            str(self.config.get("inject_order_mode", "serialized")).lower()
            == "serialized"
        ):
            audit = self.config.get("inject_order_audit", {})
            is_global = method in {"RUV-III", "QC-RUV", "WaveICA 2.0"}
            is_global = is_global or (
                method == "QC-RFSC"
                and str(self.config.get("rfsc_mode", "batch"))
                == "statTarget-global"
            )
            key = (
                "serialized_order_global"
                if is_global
                else "model_order_by_batch"
            )
            candidate_order = np.asarray(audit.get(key), dtype=float)
            if candidate_order.shape != np.asarray(order_array).shape:
                raise ValueError(
                    "Serialized correction coordinate is not aligned "
                    "with the input samples."
                )
            coordinate_scope = "global" if is_global else "batch_local"
        self.config.setdefault("coordinate_scope_by_method", {})[
            candidate_label
        ] = coordinate_scope

        kernel_started = time.perf_counter()
        # Route to specific engine
        if method == CUBIC_SPLINE:
            engine = CubicSplineCorrector(
                implementation=implementation,
                scope=self.config["spline_scope"],
                spar=self.config["spline_spar"],
                spar_range=self.config["spline_spar_range"],
                support_policy=self.support_policy,
            )
            stages_output = engine.fit_transform(
                self.frame,
                batch_array,
                qc_mask,
                candidate_order,
                blank_mask=blank_mask,
                fold_ids=fold_ids,
                plan=plan,
            )
        elif method in {"MetaNorm-tGAM", "MetaNorm-rGAM", "TIGER"}:
            if method == "TIGER":
                engine = TIGERCorrector(
                    random_state=model_seed,
                    n_jobs=int(self.config.get("n_jobs", -1)),
                    implementation=implementation,
                )
            else:
                engine = MetanormGAMCorrector(
                    model=method.split("-", 1)[1],
                    random_state=model_seed,
                    n_jobs=int(self.config.get("n_jobs", -1)),
                    implementation=implementation,
                )
            stages_output = engine.fit_transform(
                intensity_df=self.frame,
                batch_array=batch_array,
                qc_mask=qc_mask,
                order_array=candidate_order,
                sample_type_array=self.frame.columns.get_level_values(
                    sample_type_col
                ).to_numpy(dtype=str),
                support_manifest=support_manifest,
                fold_ids=fold_ids,
                plan=plan,
            )
        elif method == QC_RSC:
            engine = QCRSCCorrector(implementation=implementation)
            stages_output = engine.fit_transform(
                self.frame,
                batch_array=batch_array,
                qc_mask=qc_mask,
                order_array=candidate_order,
                blank_mask=blank_mask,
                fold_ids=fold_ids,
                plan=plan,
            )
        elif method == "MetaNorm-rLOESS":
            # This is a distinct robust rLOESS workflow, not a QC-RLSC
            # option. Both language routes use the same public Full/OOF
            # contract; the R route obtains OOF through the adapter-level
            # refit wrapper around the original MetaNorm worker.
            if implementation == "python":
                engine = NativeMetaNormRLOESSCorrector(
                    implementation="python",
                    span_selection=str(
                        self.config.get("rloess_span_selection", "gcv")
                    ),
                    span=float(self.config.get("rloess_span", 0.75)),
                    iterations=int(self.config.get("rloess_iterations", 4)),
                    cv_folds=int(self.config.get("cv_folds", 5)),
                    random_state=int(model_seed),
                    validation_strategy=str(
                        self.config.get("qc_validation_strategy", "random")
                    ),
                )
            else:
                engine = MetanormRLOESSCorrector(
                    random_state=model_seed,
                )
            if implementation == "python":
                stages_output = engine.fit_transform(
                    intensity_df=self.frame,
                    batch_array=batch_array,
                    qc_mask=qc_mask,
                    order_array=candidate_order,
                    blank_mask=blank_mask,
                    fold_ids=fold_ids,
                    plan=plan,
                )
            else:
                stages_output = engine.fit_transform(
                    intensity_df=self.frame,
                    batch_array=batch_array,
                    qc_mask=qc_mask,
                    order_array=candidate_order,
                    sample_type_array=(
                        self.frame.columns.get_level_values(
                            sample_type_col
                        ).to_numpy(dtype=str)
                    ),
                    support_manifest=support_manifest,
                    fold_ids=fold_ids,
                    plan=plan,
                )
        elif implementation == "r" and method in {"QC-RFSC", "QC-SVR"}:
            candidate_attrs = {**self.config, **self._qc_fit_options}
            candidate_attrs.update(candidate_params)
            candidate_attrs["implementation"] = "r"
            candidate_attrs["global_seed"] = model_seed
            candidate_attrs["model_seed"] = model_seed
            engine = RegressionCorrector(method=method, **candidate_attrs)
            stages_output = engine.fit_transform(
                intensity_df=self.frame,
                batch_array=batch_array,
                qc_mask=qc_mask,
                order_array=candidate_order,
                blank_mask=blank_mask,
                fold_ids=fold_ids,
                plan=plan,
            )
        elif implementation == "r" and method not in {"QC-RLSC", QC_RSC}:
            seed = model_seed
            if method == "WaveICA 2.0":
                engine = WaveICARCorrector(
                    n_components=self.config["waveica_components"],
                    cutoff=self.config["waveica_cutoff"],
                    alpha=self.config["waveica_alpha"],
                    random_state=seed,
                )
                try:
                    stages_output = engine.fit_transform(
                        self.frame,
                        candidate_order,
                        blank_mask=blank_mask,
                        batch_array=batch_array,
                        fold_ids=fold_ids,
                        plan=plan,
                        qc_mask=qc_mask,
                    )
                except TypeError as exc:
                    if "unexpected keyword argument" not in str(exc):
                        raise
                    # Keep the old lightweight provider contract usable in
                    # routing tests; the production adapter accepts the
                    # shared fold arguments above.
                    stages_output = engine.fit_transform(
                        self.frame, candidate_order, blank_mask
                    )
            elif method == "RUV-III":
                column = self.config.get("ruv_replicate_column")
                groups = None
                if column is not None:
                    metadata = self.dataset.sample_metadata
                    if column not in metadata.columns:
                        raise ValueError(
                            f"RUV replicate column {column!r} is missing."
                        )
                    groups = metadata.reindex(self.dataset.intensity.columns)[
                        column
                    ].to_numpy()
                engine = RUVIIIRCorrector(
                    k=self.config["ruv_k"], random_state=seed
                )
                stages_output = engine.fit_transform(
                    self.frame,
                    qc_mask,
                    ruv_controls,
                    blank_mask=blank_mask,
                    replicate_groups=groups,
                    fold_ids=fold_ids,
                    plan=plan,
                    control_source=control_source,
                )
            elif method == "SERRF":
                engine = SERRFRCorrector(
                    source_path=self.config["serrf_r_source"],
                    n_estimators=self.config.get("serrf_n_tree", 500),
                    n_jobs=self.config.get("n_jobs", -1),
                    source_mode=self.config.get("serrf_source_mode", "adapted"),
                    random_state=seed,
                    cv_folds=self.config.get("cv_folds", 5),
                    n_correlated_features=self.config["serrf_corr_features"],
                )
                stages_output = engine.fit_transform(
                    self.frame,
                    batch_array,
                    qc_mask,
                    candidate_order,
                    blank_mask=blank_mask,
                    fold_ids=fold_ids,
                    plan=plan,
                )
            else:
                raise ValueError(f"Unsupported R method: {method}")
        elif method == "SERRF":
            engine = SERRFCorrector(
                min_training_qc=self._qc_fit_options["serrf_min_qc"],
                min_samples_split=self._qc_fit_options[
                    "serrf_min_samples_split"
                ],
                n_estimators=self.config.get("serrf_n_tree", 500),
                cv_folds=self.config.get("cv_folds", 5),
                n_corr_features=self.config.get("serrf_corr_features", 10),
                random_state=model_seed,
                fold_seed=fold_seed,
                n_jobs=self.config.get("n_jobs", -1),
                joblib_backend=self.config.get("serrf_backend", "loky"),
                joblib_batch_size=self.config.get("serrf_batch_size", "auto"),
            )
            stages_output = engine.fit_transform(
                intensity_df=self.frame,
                batch_array=batch_array,
                qc_mask=qc_mask,
                order_array=candidate_order,
                blank_mask=blank_mask,
                fold_ids=fold_ids,
                plan=plan,
            )
        elif method == "RUV-III":
            replicate_column = self.config.get("ruv_replicate_column")
            replicate_groups = None
            if replicate_column is not None:
                metadata = self.dataset.sample_metadata
                if replicate_column not in metadata.columns:
                    raise ValueError(
                        f"RUV replicate column {replicate_column!r} is missing."
                    )
                replicate_groups = metadata.reindex(
                    self.dataset.intensity.columns
                )[replicate_column].to_numpy()
            engine = OriginalRUVIIICorrector(
                k=self.config.get("ruv_k", 3),
                random_state=model_seed,
                implementation="python",
            )
            stages_output = engine.fit_transform(
                intensity_df=self.frame,
                qc_mask=qc_mask,
                control_features=ruv_controls,
                blank_mask=blank_mask,
                replicate_groups=replicate_groups,
                fold_ids=fold_ids,
                plan=plan,
                control_source=control_source,
            )
        elif method == "QC-RUV":
            engine = QCRUVCorrector(
                k=self.config.get("ruv_k", 3),
                random_state=model_seed,
                implementation="python",
            )
            stages_output = engine.fit_transform(
                intensity_df=self.frame,
                qc_mask=qc_mask,
                control_features=ruv_controls,
                blank_mask=blank_mask,
                fold_ids=fold_ids,
                plan=plan,
                control_source=control_source,
            )
        elif method == "WaveICA 2.0":
            engine = WaveICA2Corrector(
                n_components=self.config.get("waveica_components", 10),
                cutoff=self.config.get("waveica_cutoff", 0.1),
                n_levels=self.config.get("waveica_levels"),
                spline_knots=self.config.get("waveica_spline_knots", 5),
                max_iter=self.config.get("waveica_max_iter", 1000),
                random_state=model_seed,
            )
            stages_output = engine.fit_transform(
                intensity_df=self.frame,
                order_array=candidate_order,
                batch_array=batch_array,
                blank_mask=blank_mask,
                fold_ids=fold_ids,
                plan=plan,
                qc_mask=qc_mask,
            )
        else:
            candidate_attrs = {**self.config, **self._qc_fit_options}
            candidate_attrs.update(candidate_params)
            candidate_attrs["implementation"] = implementation
            candidate_attrs["global_seed"] = model_seed
            candidate_attrs["model_seed"] = model_seed
            candidate_attrs["min_training_qc"] = _auto_method_min_qc(
                method, candidate_attrs
            )
            engine = RegressionCorrector(method=method, **candidate_attrs)
            stages_output = engine.fit_transform(
                intensity_df=self.frame,
                batch_array=batch_array,
                qc_mask=qc_mask,
                order_array=candidate_order,
                blank_mask=blank_mask,
                fold_ids=fold_ids,
                plan=plan,
            )

        kernel_seconds = time.perf_counter() - kernel_started
        return stages_output, engine, kernel_seconds

    def _evaluate_correction_candidates(
        self,
        methods_to_run: list,
        batch_array: np.ndarray,
        qc_mask: np.ndarray,
        blank_mask: np.ndarray,
        order_array: np.ndarray,
        fold_ids: np.ndarray | None,
        fold_seed: int | None,
        batch_col: str,
        sample_type_col: str,
        qc_label: str,
        support_manifest: dict[str, object] | None = None,
        fit_support_manifest: dict[str, object] | None = None,
        plan=None,
        oof_reference=None,
        ruv_controls: pd.Index | None = None,
    ) -> Dict[str, Any]:
        """
        Evaluate configured correction candidates and collect selection metrics.
        """
        results_store = {}
        fit_support = (
            support_manifest
            if fit_support_manifest is None
            else fit_support_manifest
        )
        common_reference = self.frame
        common_support = None
        if support_manifest is not None and isinstance(
            support_manifest.get("full_eligible"), pd.DataFrame
        ):
            common_support = pd.DataFrame(
                False, index=self.frame.index, columns=self.frame.columns
            )
            for batch in np.unique(batch_array):
                mask = batch_array == batch
                valid_features = bool_series_for_batch(
                    support_manifest["full_eligible"], self.frame.index, batch
                )
                common_support.loc[:, mask] = np.repeat(
                    valid_features.to_numpy()[:, None], int(mask.sum()), axis=1
                )
            common_reference = self.frame.where(common_support)
        raw_rsd = SignalCorrector.calculate_median_qc_rsd(common_reference)
        baseline_feature_rsd = self.extract_qc_rsd_series(common_reference)
        baseline_structure = structure_stats.calc_sample_structure_diagnostics(
            raw_obj=common_reference,
            transformed_obj=common_reference,
            max_features=5000,
            seed=int(self.config.get("global_seed", DEFAULT_RANDOM_SEED)),
        )
        baseline_structure_score = su.finite_or_nan(
            baseline_structure["metrics"].get(
                "sample_structure_composite_preservation"
            )
        )
        baseline_d_ratio = self.calculate_featurewise_d_ratio(
            common_reference,
            common_reference,
        )
        biological_count = int(
            (
                self.frame.columns.get_level_values(sample_type_col)
                == self.dataset.schema.roles.actual
            ).sum()
        )
        score_support = (
            bool(np.isfinite(raw_rsd)),
            bool((baseline_feature_rsd > 0).any()),
            biological_count >= 3
            and bool(np.isfinite(baseline_structure_score)),
        )
        component_support = (
            score_support[0] or score_support[1],
            bool(baseline_d_ratio.get("support_count", 0) > 0),
            score_support[2],
        )
        # Freeze the held-out QC denominator before evaluating any method.
        # This manifest is input-derived and shared by all candidates. A
        # method-specific missing prediction remains a zero-gain observation.
        heldout_gain_support = support_matrix_for_plan(
            support_manifest or {}, "oof_eligible", self.frame, batch_array
        )
        if heldout_gain_support is None:
            raw_values = self.frame.to_numpy(dtype=float)
            heldout_gain_support = pd.DataFrame(
                np.isfinite(raw_values) & (raw_values > 0),
                index=self.frame.index,
                columns=self.frame.columns,
            )
        configured_model_seed = self.config.get("model_seed")
        if configured_model_seed is None:
            configured_model_seed = self.config.get(
                "global_seed", DEFAULT_RANDOM_SEED
            )
        model_seed = int(
            DEFAULT_RANDOM_SEED
            if configured_model_seed is None
            else configured_model_seed
        )
        if fold_seed is None:
            configured_fold_seed = self.config.get("fold_seed")
            if configured_fold_seed is None:
                configured_fold_seed = self.config.get(
                    "global_seed", DEFAULT_RANDOM_SEED
                )
            fold_seed = int(configured_fold_seed)
        for raw_method in methods_to_run:
            method, candidate_label, candidate_params = (
                _parse_correction_candidate(raw_method)
            )
            implementation = self._candidate_implementation(
                method, candidate_params
            )
            if implementation == "r":
                self._validate_r_options(method, implementation)
            logger.info(f"--- Evaluating Method: {candidate_label} ---")
            if method == QC_RSC:
                batch_qc_counts = [
                    int((qc_mask & (batch_array == batch)).sum())
                    for batch in np.unique(batch_array)
                ]
                if not batch_qc_counts or min(batch_qc_counts) < QC_RSC_MIN_QC:
                    raise ValueError(
                        "QC-RSC requires at least five QC samples in every "
                        "Batch to match pmp::QCRSC minQC=5; observed "
                        f"{batch_qc_counts}."
                    )

            stages_output, engine, kernel_seconds = (
                self._fit_correction_candidate(
                    method,
                    candidate_label,
                    candidate_params,
                    implementation,
                    model_seed,
                    fold_seed,
                    batch_array,
                    qc_mask,
                    blank_mask,
                    order_array,
                    sample_type_col,
                    fit_support,
                    fold_ids,
                    plan,
                    ruv_controls=ruv_controls,
                )
            )
            metric_started = time.perf_counter()
            # Extract DataFrames and calculate RSD tracking
            rsd_hist_oof = {"Original": raw_rsd}
            rsd_hist_full = {"Original": raw_rsd}
            stage_dfs = {"Original": self.frame}
            delivered_dfs = {}
            stage_oof_dfs = {}
            stage_domains = {}
            fitted_full = support_matrix_for_plan(
                fit_support or {}, "full_eligible", self.frame, batch_array
            )
            fitted_oof = support_matrix_for_plan(
                fit_support or {}, "oof_eligible", self.frame, batch_array
            )
            allowed_oof = (
                fitted_oof
                if fit_support_manifest is None
                else support_matrix_for_plan(
                    support_manifest, "oof_eligible", self.frame, batch_array
                )
            )

            for stage_name, (full_df, oof_df) in stages_output.items():
                clean_name = stage_name.replace("\n", " ")
                # Deliver every supported fitted value. Score all candidates on
                # the same original feature-batch domain, excluding passthrough
                # cells from a spline that required more distinct QC orders.
                if fitted_full is not None:
                    full_df = full_df.where(fitted_full, self.frame)
                if oof_df is not None and fitted_oof is not None:
                    oof_df = oof_df.where(fitted_oof, self.frame)
                final_df, full_domain = apply_correction_domain(
                    full_df, self.frame, blank_mask=blank_mask
                )
                stage_domains[clean_name] = {"full": full_domain, "oof": None}
                final_df.attrs.update(self.config)
                final_df.attrs["qc_support_policy"] = (
                    self.support_policy.as_dict()
                )
                final_df.attrs["implementation"] = implementation
                final_df.attrs["pipeline_stage"] = "Correction"
                final_df.attrs["value_scale"] = "raw_positive"
                final_df.attrs["qc_rsd_baseline"] = raw_rsd

                delivered_dfs[clean_name] = final_df
                if common_support is not None:
                    if fit_support_manifest is not None:
                        final_df = final_df.where(fitted_full)
                    final_df.attrs["evaluation_support_mask"] = common_support

                curr_full_rsd = SignalCorrector.calculate_median_qc_rsd(
                    final_df
                )
                rsd_hist_full[clean_name] = curr_full_rsd
                final_df.attrs["qc_rsd_current_full"] = curr_full_rsd

                if oof_df is not None:
                    oof_wrap, oof_domain = apply_correction_domain(
                        oof_df, self.frame, blank_mask=blank_mask
                    )
                    stage_domains[clean_name]["oof"] = oof_domain
                    oof_wrap.attrs.update(self.config)
                    oof_wrap.attrs["qc_support_policy"] = (
                        self.support_policy.as_dict()
                    )
                    oof_wrap.attrs["implementation"] = implementation
                    oof_wrap.attrs["pipeline_stage"] = "Correction"
                    oof_wrap.attrs["value_scale"] = "raw_positive"
                    if allowed_oof is not None:
                        if fit_support_manifest is not None:
                            oof_wrap = oof_wrap.where(fitted_oof)
                        oof_wrap.attrs["evaluation_support_mask"] = (
                            pd.DataFrame(
                                allowed_oof,
                                index=self.frame.index,
                                columns=self.frame.columns,
                            )
                        )
                    curr_oof_rsd = SignalCorrector.calculate_median_qc_rsd(
                        oof_wrap
                    )
                    if not np.isfinite(su.finite_or_nan(curr_oof_rsd)):
                        curr_oof_rsd = None
                    rsd_hist_oof[clean_name] = curr_oof_rsd
                    final_df.attrs["qc_rsd_current_oof"] = curr_oof_rsd
                    stage_oof_dfs[clean_name] = oof_wrap
                else:
                    rsd_hist_oof[clean_name] = None
                    final_df.attrs["qc_rsd_current_oof"] = None

                stage_dfs[clean_name] = final_df

            for name, delivered in delivered_dfs.items():
                delivered.attrs.update(stage_dfs[name].attrs)
                delivered.attrs["rsd_history_oof"] = rsd_hist_oof
                delivered.attrs["rsd_history_full"] = rsd_hist_full

            # Algebraically Reverse-Engineer Smooth Fit Baseline Matrix
            pred_df = None
            if "Intra-batch corrected" in stage_dfs and method not in (
                "SERRF",
                "RUV-III",
                "WaveICA 2.0",
            ):
                try:
                    base_int_bc = self._calculate_qc_baseline_means(
                        batch_col,
                        sample_type_col,
                        qc_label,
                        center="median" if method == "QC-SVR" else "mean",
                    )
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", category=RuntimeWarning)
                        raw_pred_df = base_int_bc * (
                            self.frame / stage_dfs["Intra-batch corrected"]
                        )
                    pred_df = pd.DataFrame(raw_pred_df).copy(deep=True)
                    pred_df.attrs.update(self.config)
                    pred_df.attrs["qc_support_policy"] = (
                        self.support_policy.as_dict()
                    )
                except Exception as e:
                    logger.debug(f"Baseline back-calc failed: {e}")

            # Extract final RSD to evaluate performance
            final_stage = list(stage_dfs.keys())[-1]
            fit_scope = "feature_batch"
            if method in {"RUV-III", "QC-RUV", "WaveICA 2.0"}:
                fit_scope = "joint"
            elif (
                (
                    method == CUBIC_SPLINE
                    and self.config["spline_scope"] == "global"
                )
                or (
                    method == "QC-RFSC"
                    and self.config.get("rfsc_mode") == "statTarget-global"
                )
                or method in {"MetaNorm-tGAM", "MetaNorm-rGAM", "TIGER"}
            ):
                fit_scope = "feature_global"
            full_blocks = summarize_full_blocks(
                self.frame,
                delivered_dfs[final_stage],
                batch_array,
                blank_mask,
                (fit_support or {}).get("full_eligible"),
                method=method,
                implementation=implementation,
                diagnostics=getattr(engine, "diagnostics", {}),
                fit_scope=fit_scope,
            )
            scored_full_blocks = full_blocks["applied_blocks"]
            if fit_support_manifest is not None:
                scored_full_blocks = summarize_full_blocks(
                    self.frame,
                    stage_dfs[final_stage],
                    batch_array,
                    blank_mask,
                    support_manifest["full_eligible"]
                    & fit_support["full_eligible"],
                    method=method,
                    implementation=implementation,
                    diagnostics=getattr(engine, "diagnostics", {}),
                    fit_scope=fit_scope,
                )["applied_blocks"]
            full_blocks["applied_blocks_on_evaluation_support"] = (
                scored_full_blocks
            )
            execution = getattr(engine, "diagnostics", {}).setdefault(
                "execution", {}
            )
            execution["full_status"] = full_blocks["status"]
            execution["full_observed_coverage"] = full_blocks[
                "observed_coverage"
            ]
            if full_blocks["status"] in {"failed", "partial", "unavailable"}:
                logger.warning(
                    "{} Full correction delivery is {}. Preserved {}/{} "
                    "supported observations.",
                    candidate_label,
                    full_blocks["status"],
                    full_blocks["applied_observed_cells"],
                    full_blocks["eligible_observed_cells"],
                )
            final_full = rsd_hist_full[final_stage]
            final_oof = rsd_hist_oof.get(final_stage)
            final_oof_data = stage_oof_dfs.get(final_stage)
            subject_mask = np.asarray(
                self.frame.columns.get_level_values(sample_type_col)
                == self.dataset.schema.roles.actual
            )
            if oof_reference is None:
                oof_reference = original_oof_support(
                    self.frame,
                    batch_array,
                    qc_mask,
                    subject_mask,
                    fold_ids
                    if fold_ids is not None
                    else np.full(len(qc_mask), -1, dtype=int),
                    support_matrix_for_plan(
                        support_manifest or {},
                        "oof_eligible",
                        self.frame,
                        batch_array,
                    ),
                )
            oof_constraint = featurewise_oof_consistency(
                self.frame,
                stage_dfs[final_stage],
                final_oof_data,
                oof_reference,
                batch_array,
                qc_mask,
                subject_mask,
            )
            actual_folds = (
                np.asarray(fold_ids, dtype=int)
                if fold_ids is not None
                else np.full(len(qc_mask), -1, dtype=int)
            )
            heldout_qc_gain = featurewise_heldout_qc_gain(
                self.frame,
                final_oof_data,
                heldout_gain_support,
                batch_array,
                qc_mask,
                actual_folds,
                seed=int(self.config.get("global_seed", DEFAULT_RANDOM_SEED)),
            )
            oof_coverage = oof_constraint["coverage"]
            validation = {
                "status": "available"
                if final_oof is not None
                else "unavailable",
                "requested_folds": self.config.get("cv_folds", 5),
                "qc_value_coverage": oof_coverage,
                "evaluation_basis": "full_model",
            }
            # Count the actual shared folds with usable predictions; there
            # are no feature-local KFold splits in the correction kernels.
            validation["effective_folds_by_batch"] = []
            validation["feature_fold_counts_by_batch"] = {}
            actual_folds = (
                np.asarray(fold_ids)
                if fold_ids is not None
                else np.full(len(qc_mask), -1, dtype=int)
            )
            for batch in np.unique(batch_array):
                in_batch = (batch_array == batch) & qc_mask
                counts = np.zeros(len(self.frame), dtype=int)
                effective = 0
                for fold in np.unique(
                    actual_folds[in_batch & (actual_folds >= 0)]
                ):
                    if final_oof_data is None:
                        continue
                    held = in_batch & (actual_folds == fold)
                    observed = self.frame.loc[:, held].to_numpy(dtype=float)
                    predicted = final_oof_data.loc[:, held].to_numpy(
                        dtype=float
                    )
                    valid = (
                        np.isfinite(observed)
                        & (observed > 0)
                        & np.isfinite(predicted)
                        & (predicted > 0)
                    )
                    support = final_oof_data.attrs.get(
                        "evaluation_support_mask"
                    )
                    if isinstance(support, pd.DataFrame):
                        valid &= support.loc[:, held].to_numpy(dtype=bool)
                    usable = valid.any(axis=1)
                    counts += usable
                    effective += int(usable.any())
                validation["effective_folds_by_batch"].append(effective)
                validation["feature_fold_counts_by_batch"][str(batch)] = sorted(
                    set(counts.tolist())
                )
            if method == "SERRF":
                validation["scope"] = getattr(engine, "diagnostics", {}).get(
                    "validation"
                )
            if (
                final_oof is not None
                and oof_coverage is not None
                and oof_coverage < 1.0
            ):
                validation["status"] = "partial"
            # Missing validation cannot be replaced by descriptive Full fits.
            # OOF is an outer validation contract shared by all candidates;
            # whether the underlying Python/R kernel has a native predict
            # method is immaterial to this eligibility decision. Adapters
            # that can refit on an explicit training subset return a fold
            # result; those that cannot remain diagnostic-only and are not
            # silently mixed into an OOF AUTO ranking.
            if final_oof is None:
                validation["evaluation_basis"] = "unavailable"
                validation["reason"] = (
                    f"{candidate_label} has no usable held-out QC result "
                    "for the OOF consistency score."
                )
            # Primary technical-precision score is deliberately computed on
            # the Full corrected matrix for every candidate.  Comparing a
            # Full metric for one method with an OOF metric for another made
            # the AUTO ranking depend on the evaluation support rather than
            # on the correction output. Held-out gain and paired consistency
            # are computed separately on the shared validation plan.
            eval_rsd = final_full

            median_qc_rsd_improvement_score = float(
                np.clip(
                    su.relative_change_lower_better(
                        raw_rsd, su.finite_or_nan(eval_rsd)
                    ),
                    0.0,
                    1.0,
                )
            )
            final_corrected_df = stage_dfs[final_stage]
            # All primary score components use the Full corrected matrix.
            eval_corrected_df = final_corrected_df
            d_ratio_full = self.calculate_featurewise_d_ratio(
                self.frame,
                final_corrected_df,
            )
            d_ratio_oof = (
                self.calculate_featurewise_d_ratio(
                    self.frame,
                    final_oof_data,
                )
                if final_oof_data is not None
                else None
            )
            d_ratio_eval = d_ratio_full
            validation["d_ratio_support_count"] = d_ratio_eval.get(
                "support_count", 0
            )
            validation["d_ratio_evaluated_count"] = d_ratio_eval.get(
                "evaluated_count", 0
            )
            validation["qc_support_policy"] = self.support_policy.as_dict()
            validation["metric_feature_batch_support"] = d_ratio_eval.get(
                "feature_batch_support", []
            )
            validation["degenerate_projection_features"] = d_ratio_eval.get(
                "degenerate_projection_features", []
            )
            validation["d_ratio_observed_coverage"] = float(
                d_ratio_eval.get("evaluated_count", 0)
                / max(1, d_ratio_eval.get("support_count", 0))
            )
            validation["d_ratio_coverage_warning"] = bool(
                d_ratio_eval.get("evaluated_count", 0)
                < d_ratio_eval.get("support_count", 0)
            )
            reference_values = self.frame.to_numpy(dtype=float)
            evaluation_values = eval_corrected_df.to_numpy(dtype=float)
            input_support = np.isfinite(reference_values) & (
                reference_values > 0
            )
            if common_support is not None:
                input_support &= common_support.to_numpy(dtype=bool)
            evaluation_valid = np.isfinite(evaluation_values) & (
                evaluation_values > 0
            )
            qc_required = input_support[:, qc_mask]
            qc_retained = evaluation_valid[:, qc_mask] & qc_required
            qc_coverage = float(qc_retained.sum() / max(1, qc_required.sum()))
            # Keep the QC-RSD estimate on its observed common support.  A
            # small number of invalid corrected cells is recorded as coverage
            # evidence, but must not erase the metric for legacy regression
            # candidates (QC-SVR/QC-RLSC/MetaNorm-rLOESS).  The former behavior
            # converted every partial result to a zero score and made these
            # unchanged methods appear to lose a score component after the
            # shared raw-positive domain policy was introduced.
            validation["score_qc_observed_coverage"] = qc_coverage
            validation["score_qc_coverage_warning"] = bool(qc_coverage < 1.0)
            featurewise_improvement = (
                SignalCorrector.calculate_featurewise_qc_rsd_improvement(
                    before_obj=self.frame,
                    after_obj=eval_corrected_df,
                )
            )
            featurewise_qc_rsd_improvement_score = su.finite_or_nan(
                featurewise_improvement.get("score")
            )
            median_qc_rsd_improvement_score = su.finite_or_nan(
                featurewise_improvement.get("median_score")
            )
            sample_structure = (
                structure_stats.calc_sample_structure_diagnostics(
                    raw_obj=common_reference,
                    transformed_obj=(
                        final_corrected_df.where(common_support)
                        if common_support is not None
                        else final_corrected_df
                    ),
                    max_features=5000,
                    seed=int(
                        self.config.get("global_seed", DEFAULT_RANDOM_SEED)
                    ),
                )
            )
            structure_metrics = sample_structure["metrics"]
            sample_structure_score = su.finite_or_nan(
                structure_metrics.get("sample_structure_composite_preservation")
            )
            sample_structure_score = (
                float(np.clip(sample_structure_score, 0.0, 1.0))
                if np.isfinite(sample_structure_score)
                else float("nan")
            )
            structure_components = (
                "sample_structure_trustworthiness",
                "sample_structure_rank_preservation",
                "sample_structure_scale_shift_preservation",
                "sample_structure_scale_delta_preservation",
            )
            missing_structure_components = [
                key
                for key in structure_components
                if np.isfinite(
                    su.finite_or_nan(baseline_structure["metrics"].get(key))
                )
                and not np.isfinite(
                    su.finite_or_nan(structure_metrics.get(key))
                )
            ]
            validation["missing_structure_components"] = (
                missing_structure_components
            )
            if missing_structure_components:
                validation["sample_structure_metric_warning"] = True
            else:
                validation["sample_structure_metric_warning"] = False
            sample_mask = (
                self.frame.columns.get_level_values(sample_type_col)
                == self.dataset.schema.roles.actual
            )
            sample_required = input_support[:, sample_mask]
            sample_output = final_corrected_df.loc[:, sample_mask].to_numpy(
                dtype=float
            )
            sample_retained = (
                np.isfinite(sample_output) & (sample_output > 0)
            ) & sample_required
            sample_coverage = float(
                sample_retained.sum() / max(1, sample_required.sum())
            )
            validation["score_sample_observed_coverage"] = sample_coverage
            validation["score_sample_coverage_warning"] = bool(
                sample_coverage < 1.0
            )
            validation["score_support"] = dict(
                zip(
                    ("median_qc_rsd", "featurewise_qc_rsd", "sample_structure"),
                    score_support,
                )
            )
            validation["score_component_support"] = dict(
                zip(
                    (
                        "qc_performance",
                        "heldout_qc_gain",
                        "oof_consistency",
                        "sample_structure",
                    ),
                    (
                        component_support[0] or component_support[1],
                        heldout_qc_gain.get("expected_unit_count", 0) > 0,
                        oof_constraint.get("expected_feature_count", 0) > 0,
                        component_support[2],
                    ),
                )
            )
            validation["score_missing_metric_policy"] = (
                "candidate failures score zero; only input-unsupported "
                "metrics are excluded for all candidates"
            )
            validation["score_feature_support_count"] = (
                featurewise_improvement.get("support_count", 0)
            )
            validation["score_feature_evaluated_count"] = (
                featurewise_improvement.get("evaluated_count", 0)
            )
            if method == CUBIC_SPLINE:
                validation["spline_scope"] = self.config["spline_scope"]
                validation["minimum_distinct_training_qc_orders"] = fit_support[
                    "min_distinct_orders"
                ]
            validation["eligible_for_auto"] = bool(
                final_oof is not None
                and scored_full_blocks > 0
                and (
                    (
                        score_support[0]
                        and np.isfinite(su.finite_or_nan(eval_rsd))
                    )
                    or (
                        score_support[1]
                        and featurewise_improvement.get("evaluated_count", 0)
                        > 0
                    )
                    or (
                        score_support[2]
                        and np.isfinite(
                            su.finite_or_nan(
                                structure_metrics.get(
                                    "sample_structure_composite_preservation"
                                )
                            )
                        )
                    )
                    or (
                        component_support[1]
                        and d_ratio_eval.get("evaluated_count", 0) > 0
                    )
                )
            )
            technical_precision_score = self._technical_precision_score(
                median_qc_rsd_improvement_score,
                featurewise_qc_rsd_improvement_score,
                score_support[:2],
            )
            qc_performance_score = self._qc_performance_score(
                technical_precision_score,
                d_ratio_eval.get("score"),
                qc_rsd_supported=component_support[0],
                d_ratio_supported=component_support[1],
            )
            oof_consistency_score = oof_constraint["score"]
            heldout_qc_gain_score = heldout_qc_gain.get("score")
            complete_weights = self.config.get("score_weights_complete")
            if complete_weights is None:
                complete_weights = dict(CORRECTION_COMPLETE_WEIGHTS)
            # This is an OOF evaluation until the stage's common input gate
            # explicitly switches ALL candidates to Full below. A candidate
            # failure cannot silently select a different profile.
            active_weights = complete_weights
            heldout_gain_supported = (
                heldout_qc_gain.get("expected_unit_count", 0) > 0
            )
            missing_required_oof = not np.isfinite(
                su.finite_or_nan(oof_consistency_score)
            ) or (
                heldout_gain_supported
                and not np.isfinite(su.finite_or_nan(heldout_qc_gain_score))
            )
            if missing_required_oof:
                validation["eligible_for_auto"] = False
                if final_oof is not None:
                    validation["reason"] = (
                        "Incomplete held-out QC gain or paired Full/OOF "
                        "consistency evidence."
                    )
                    validation["status"] = "incomplete_constraint"
            if not validation["eligible_for_auto"]:
                validation.setdefault(
                    "reason",
                    "No valid Full correction evidence on input-supported "
                    "metrics.",
                )
            auto_score = self._correction_auto_score(
                {
                    "qc_performance": qc_performance_score,
                    "heldout_qc_gain": heldout_qc_gain_score,
                    "oof_consistency": oof_consistency_score,
                    "sample_structure": sample_structure_score,
                },
                {
                    "qc_performance": component_support[0]
                    or component_support[1],
                    "heldout_qc_gain": heldout_qc_gain.get(
                        "expected_unit_count", 0
                    )
                    > 0,
                    "oof_consistency": oof_constraint.get(
                        "expected_feature_count", 0
                    )
                    > 0,
                    "sample_structure": component_support[2],
                },
                score_weights=active_weights,
            )
            if missing_required_oof:
                auto_score = None
            support_by_component = {
                "qc_performance": component_support[0] or component_support[1],
                "heldout_qc_gain": heldout_qc_gain.get("expected_unit_count", 0)
                > 0,
                "oof_consistency": oof_constraint.get(
                    "expected_feature_count", 0
                )
                > 0,
                "sample_structure": component_support[2],
            }
            active_weights, score_components = self._correction_score_payload(
                {
                    "qc_performance": qc_performance_score,
                    "heldout_qc_gain": heldout_qc_gain_score,
                    "oof_consistency": oof_consistency_score,
                    "sample_structure": sample_structure_score,
                },
                active_weights,
                support_by_component,
            )

            results_store[candidate_label] = {
                "full_blocks": full_blocks,
                "fold_seed": fold_seed,
                "model_seed": model_seed,
                "effective_model_seed": getattr(
                    engine, "effective_model_seed", model_seed
                ),
                "implementation": implementation,
                "validation": validation,
                "native_diagnostics": getattr(engine, "diagnostics", {}),
                "execution_timing": getattr(engine, "diagnostics", {}).get(
                    "execution", {}
                ),
                "kernel_seconds": kernel_seconds,
                "metric_seconds": time.perf_counter() - metric_started,
                "numeric_domain": stage_domains,
                "implementation_provenance": (
                    [engine.provenance]
                    if getattr(engine, "provenance", None)
                    else []
                ),
                "stage_qc_rsd": {
                    label: self.extract_qc_rsd_series(
                        common_reference if label == "Original" else frame
                    )
                    for label, frame in stage_dfs.items()
                },
                "stage_oof_qc_rsd": {
                    label: self.extract_qc_rsd_series(frame)
                    for label, frame in stage_oof_dfs.items()
                },
                "method": method,
                "candidate_label": candidate_label,
                "candidate_params": candidate_params,
                "stage_dfs": {"Original": self.frame, **delivered_dfs},
                "stage_oof_dfs": stage_oof_dfs,
                "pred_df": pred_df,
                "final_rsd_full": final_full,
                "final_rsd_oof": final_oof,
                "full_rsd_on_oof_support": oof_constraint[
                    "full_rsd_on_oof_support"
                ],
                "oof_rsd_on_oof_support": oof_constraint[
                    "oof_rsd_on_oof_support"
                ],
                "eval_rsd": eval_rsd,
                "median_qc_rsd_improvement_score": (
                    median_qc_rsd_improvement_score
                ),
                "featurewise_qc_rsd_improvement_score": (
                    featurewise_qc_rsd_improvement_score
                ),
                "featurewise_qc_rsd_improvement_median": (
                    featurewise_improvement.get("median")
                ),
                "featurewise_qc_rsd_improvement_values": (
                    featurewise_improvement.get("values")
                ),
                "technical_precision_score": technical_precision_score,
                "d_ratio_baseline": baseline_d_ratio.get("baseline"),
                "d_ratio_current_full": d_ratio_full.get("current"),
                "d_ratio_current_oof": (
                    d_ratio_oof.get("current") if d_ratio_oof else None
                ),
                "d_ratio_baseline_median": baseline_d_ratio.get(
                    "baseline_median"
                ),
                "d_ratio_current_full_median": d_ratio_full.get(
                    "current_median"
                ),
                "d_ratio_current_oof_median": (
                    d_ratio_oof.get("current_median") if d_ratio_oof else None
                ),
                "d_ratio_full_on_oof_support_median": oof_constraint[
                    "full_d_ratio_on_oof_support"
                ],
                "d_ratio_oof_on_oof_support_median": oof_constraint[
                    "oof_d_ratio_on_oof_support"
                ],
                "d_ratio_evaluation_basis": ("full_model"),
                "d_ratio_preservation_score": d_ratio_eval.get("score"),
                "d_ratio_support_count": d_ratio_eval.get("support_count", 0),
                "d_ratio_evaluated_count": d_ratio_eval.get(
                    "evaluated_count", 0
                ),
                "sample_structure_score": sample_structure_score,
                "sample_structure_metrics": structure_metrics,
                "sample_structure": sample_structure,
                "selection_mode": (
                    "oof_scored"
                    if oof_consistency_score is not None
                    else "full_descriptive"
                ),
                "oof_consistency_score": oof_consistency_score,
                "oof_constraint": oof_constraint,
                "heldout_qc_gain": heldout_qc_gain,
                "heldout_qc_gain_score": heldout_qc_gain_score,
                "qc_performance_score": qc_performance_score,
                "score_weights": active_weights,
                "component_support": support_by_component,
                "score_weight_provenance": {
                    "complete": score_weight_provenance(
                        self.config.get("score_weights_complete"),
                        tuple(CORRECTION_COMPLETE_WEIGHTS),
                        defaults=dict(CORRECTION_COMPLETE_WEIGHTS),
                    ),
                    "full_fallback": score_weight_provenance(
                        self.config.get("score_weights_full_fallback"),
                        tuple(CORRECTION_FULL_WEIGHTS),
                        defaults=dict(CORRECTION_FULL_WEIGHTS),
                    ),
                    "active_profile": (
                        "complete"
                        if oof_consistency_score is not None
                        else "full_descriptive"
                    ),
                },
                "score_components": score_components,
                "full_components": {
                    "qc_performance": qc_performance_score,
                    "sample_structure": sample_structure_score,
                },
                "selection_profile": (
                    "complete"
                    if oof_consistency_score is not None
                    else "full_descriptive"
                ),
                "auto_score": auto_score,
            }

            log_rsd = eval_rsd
            if log_rsd is not None:
                logger.info(
                    f"{candidate_label} Full-model QC RSD: {log_rsd * 100:.2f}%"
                )

        return results_store

    def _rank_correction_methods(
        self, results_store: Dict[str, Any]
    ) -> list[str]:
        """
        Rank eligible correction methods using their production Auto scores.

        The OOF profile combines Full-fit QC precision and D-ratio as one
        descriptive QC-performance component with held-out QC gain, paired
        Full/OOF consistency, and actual-sample structure preservation. The
        held-out gain is calculated only from QC observations excluded from
        each fold's fit.
        """
        if not results_store:
            return []

        rank_rows = []
        for method, result in results_store.items():
            if not result.get("validation", {}).get("eligible_for_auto", True):
                continue
            auto_score = su.finite_or_nan(result.get("auto_score"))
            constraint = result.get("oof_constraint") or {}
            rank_rows.append(
                {
                    "method": method,
                    "auto_score": auto_score,
                    "eval_rsd": self._get_correction_eval_rsd(method, result),
                    "oof_consistency": float(
                        result.get("oof_consistency_score")
                        if np.isfinite(
                            su.finite_or_nan(
                                result.get("oof_consistency_score")
                            )
                        )
                        else -np.inf
                    ),
                    "heldout_qc_gain": float(
                        result.get("heldout_qc_gain_score")
                        if np.isfinite(
                            su.finite_or_nan(
                                result.get("heldout_qc_gain_score")
                            )
                        )
                        else -np.inf
                    ),
                    # Keep the two registered OOF constraint components
                    # visible to the deterministic tie policy.  If the
                    # composite G value is tied, the smaller QC-RSD and
                    # bounded-D gaps indicate the lower overfit risk; only
                    # when both gaps tie do we prefer the faster method.
                    "oof_rsd_gap": float(
                        constraint.get("rsd_gap")
                        if np.isfinite(
                            su.finite_or_nan(constraint.get("rsd_gap"))
                        )
                        else np.inf
                    ),
                    "oof_d_ratio_gap": float(
                        constraint.get("d_ratio_gap")
                        if np.isfinite(
                            su.finite_or_nan(constraint.get("d_ratio_gap"))
                        )
                        else np.inf
                    ),
                    "runtime_seconds": float(
                        result.get("runtime_seconds")
                        if np.isfinite(
                            su.finite_or_nan(result.get("runtime_seconds"))
                        )
                        else np.inf
                    ),
                }
            )

        if not rank_rows:
            reasons = {
                label: result.get("validation", {}).get("reason")
                for label, result in results_store.items()
            }
            raise ValueError(
                "No correction AUTO candidate has usable output and "
                f"metrics. {reasons}"
            )
        ranked = selection_utils.rank_candidates(
            pd.DataFrame(rank_rows),
            score_column="auto_score",
            # Only relevant for an effectively exact score tie: prefer the
            # more stable OOF evidence, then the measured faster candidate.
            tie_breakers=CORRECTION_TIE_BREAKERS,
        )
        if ranked.empty:
            raise ValueError(
                "No correction AUTO candidate has a finite score on "
                "supported components."
            )
        return ranked["method"].tolist()

    def _build_correction_scorecard(
        self, results_store, selection_mode, failed_candidates=()
    ):
        """Freeze the production score components and selection tie policy."""
        complete = selection_mode == "oof_scored"
        defaults = dict(
            CORRECTION_COMPLETE_WEIGHTS if complete else CORRECTION_FULL_WEIGHTS
        )
        weights = self.config.get(
            "score_weights_complete"
            if complete
            else "score_weights_full_fallback"
        )
        if weights is None:
            weights = defaults
        else:
            # Dict insertion order may vary between TOML and direct calls.
            # Keep the original ratios and use canonical figure/export order.
            weights = {key: weights[key] for key in defaults}
        first = next(iter(results_store.values()))
        first_support = first.get("component_support") or {}
        supported = {key: first_support.get(key, False) for key in defaults}
        rows, eligible = [], []
        for label, result in results_store.items():
            constraint = result.get("oof_constraint") or {}
            validation = result.get("validation") or {}
            rows.append(
                {
                    "method": label,
                    "ineligibility_reason": (
                        validation.get("reason")
                        if complete
                        else (
                            "No valid Full-corrected observations for AUTO "
                            "scoring."
                        )
                    ),
                    "qc_performance": result.get("qc_performance_score"),
                    "heldout_qc_gain": result.get("heldout_qc_gain_score"),
                    "sample_structure": result.get("sample_structure_score"),
                    "oof_consistency": result.get("oof_consistency_score"),
                    "oof_rsd_gap": constraint.get("rsd_gap"),
                    "oof_d_ratio_gap": constraint.get("d_ratio_gap"),
                    "runtime_seconds": result.get("runtime_seconds"),
                    "eval_rsd": self._get_correction_eval_rsd(label, result),
                }
            )
            eligible.append(validation.get("eligible_for_auto", False))
        candidate_table = pd.DataFrame(rows)
        for component in defaults:
            candidate_table[component] = pd.to_numeric(
                candidate_table[component], errors="coerce"
            ).clip(0, 1)
        return build_scorecard(
            candidate_table,
            stage="correction",
            profile=selection_mode,
            weights=weights,
            supported_components=supported,
            eligible_mask=eligible,
            tie_breakers=CORRECTION_TIE_BREAKERS,
            metadata={
                "qc_support_policy": self.support_policy.as_dict(),
                "failed_candidates": list(failed_candidates),
                "evaluation_basis": (
                    "Full QC metrics plus fold-held-out QC gain and paired "
                    "OOF consistency"
                    if complete
                    else "Full-only fallback without held-out QC evidence"
                ),
                "heldout_qc_gain_basis": (
                    "raw-to-heldout QC-RSD improvement within each "
                    "feature-Batch-fold"
                ),
                "heldout_qc_gain_support_shared_across_candidates": True,
            },
        )

    @staticmethod
    def _get_correction_eval_rsd(method: str, result: dict[str, Any]) -> float:
        """Return the QC-RSD metric used for correction-method selection."""
        cached_eval = su.finite_or_nan(result.get("eval_rsd"))
        if np.isfinite(cached_eval):
            return cached_eval

        # Keep the Full QC-RSD separate from held-out gain and consistency.
        return float(result.get("final_rsd_full", float("inf")))

    # =========================================================================
    # Core Pipeline Execution Flow
    # =========================================================================
    def fit_full(self) -> FullFitResult:
        """Fit one configured method without OOF, scoring, or visualization.

        Uses the same production dispatcher, input support and numerical-domain
        policy as ``run_signal_correction``. AUTO requires evaluation and is
        deliberately unavailable here. Construction/imports are not timed.
        """
        self._refresh_runtime_config()
        started = time.perf_counter()
        require_raw_correction_scale(self.frame, context="Correction input")
        method, label, options = _parse_correction_candidate(
            self.config.get("base_est", "QC-RLSC")
        )
        if method == "AUTO":
            raise ValueError("fit_full requires an explicit correction method")
        implementation = self._candidate_implementation(method, options)
        self._validate_r_options(method, implementation)
        if method == "MetaNorm-rLOESS" and (
            self.config.get("is_logged") or self.config.get("is_scaled")
        ):
            raise ValueError("MetaNorm-rLOESS expects unlogged, unscaled input")
        self._replace_frame(self.frame.astype(float))
        schema = self.dataset.schema
        types = self.frame.columns.get_level_values(schema.sample_type)
        qc = np.asarray(types == schema.roles.qc)
        blank = np.asarray(types == schema.roles.blank)
        subjects = np.asarray(types == schema.roles.actual)
        batches = self.frame.columns.get_level_values(schema.batch).to_numpy()
        order = self.frame.columns.get_level_values(
            schema.injection_order
        ).to_numpy(dtype=float)
        fit_order = (
            self._spline_acquisition_order(batches, order)
            if method == CUBIC_SPLINE
            else order
        )
        fit_batches = (
            spline_fitting_batches(
                batches, fit_order, self.config["spline_scope"]
            )
            if method == CUBIC_SPLINE
            else batches
        )
        domain = validate_qc_sample_envelope(
            fit_batches,
            qc,
            subjects,
            blank,
            fit_order,
            allow_extrapolation=method
            in {CUBIC_SPLINE, QC_RSC, "RUV-III", "QC-RUV", "WaveICA 2.0"},
        )
        if method == QC_RSC:
            batch_qc_counts = [
                int((qc & (batches == batch)).sum())
                for batch in np.unique(batches)
            ]
            if not batch_qc_counts or min(batch_qc_counts) < QC_RSC_MIN_QC:
                raise ValueError(
                    "QC-RSC requires at least five QC samples in every "
                    "Batch to match pmp::QCRSC minQC=5; observed "
                    f"{batch_qc_counts}."
                )
        self.config["inject_order_audit"] = {
            "model_order_by_batch": serialize_inject_order(
                order, batches
            ).tolist(),
            "serialized_order_global": serialize_inject_order(order).tolist(),
            "boundary_blank_indices": domain["boundary_blank_indices"],
        }
        folds = np.full(len(qc), -1, dtype=int)
        if method == CUBIC_SPLINE:
            support = self._spline_support(batches, qc, blank, order, folds)
        else:
            support = build_feature_batch_qc_support(
                self.frame,
                batches,
                qc,
                order,
                blank_mask=blank,
                fold_ids=folds,
                support_policy=self.support_policy,
            )
        support_mask = pd.DataFrame(
            support_matrix_for_plan(
                support, "full_eligible", self.frame, batches
            ),
            index=self.frame.index,
            columns=self.frame.columns,
        )
        plan = CorrectionFoldPlan.from_arrays(
            qc,
            folds,
            blank,
            self.frame.columns,
            support_mask.to_numpy(dtype=bool),
            np.zeros(self.frame.shape, dtype=bool),
            support_policy=self.support_policy,
        )
        seed = self.config.get("model_seed")
        seed = int(
            self.config.get("global_seed", DEFAULT_RANDOM_SEED)
            if seed is None
            else seed
        )
        stages, engine, _ = self._fit_correction_candidate(
            method,
            label,
            options,
            implementation,
            seed,
            seed,
            batches,
            qc,
            blank,
            order,
            schema.sample_type,
            support,
            folds,
            plan,
        )
        delivered, domains = {}, {}
        for name, (frame, oof) in stages.items():
            if oof is not None:
                raise RuntimeError(
                    "Full-only dispatch unexpectedly produced OOF predictions"
                )
            frame = frame.where(support_mask, self.frame)
            frame.attrs["evaluation_support_mask"] = support_mask
            clean, details = apply_correction_domain(
                frame, self.frame, blank_mask=blank
            )
            clean.attrs.update(
                value_scale="raw_positive",
                implementation=implementation,
                pipeline_stage="Correction",
            )
            delivered[name] = clean
            domains[name] = details
        final = next(reversed(delivered.values()))
        fit_scope = "feature_batch"
        if method in {"RUV-III", "QC-RUV", "WaveICA 2.0"}:
            fit_scope = "joint"
        elif (
            (method == CUBIC_SPLINE and self.config["spline_scope"] == "global")
            or (
                method == "QC-RFSC"
                and self.config.get("rfsc_mode") == "statTarget-global"
            )
            or method in {"MetaNorm-tGAM", "MetaNorm-rGAM", "TIGER"}
        ):
            fit_scope = "feature_global"
        delivery = summarize_full_blocks(
            self.frame,
            final,
            batches,
            blank,
            support.get("full_eligible"),
            method=method,
            implementation=implementation,
            diagnostics=getattr(engine, "diagnostics", {}),
            fit_scope=fit_scope,
        )
        execution = getattr(engine, "diagnostics", {}).setdefault(
            "execution", {}
        )
        execution.update(
            full_status=delivery["status"],
            full_observed_coverage=delivery["observed_coverage"],
        )
        if delivery["status"] in {"failed", "unavailable"}:
            raise ValueError(
                f"{label} Full correction delivered no supported observations."
            )
        if delivery["status"] == "partial":
            logger.warning(
                "{} Full correction preserved {}/{} supported observations.",
                label,
                delivery["applied_observed_cells"],
                delivery["eligible_observed_cells"],
            )
        seconds = time.perf_counter() - started
        return FullFitResult(
            final,
            seconds,
            label,
            implementation,
            {
                "requested_implementation": self.config["implementation"],
                "effective_config": {
                    **self.config,
                    **self._qc_fit_options,
                    "implementation": implementation,
                },
                "support": support,
                "full_blocks": delivery,
                "native_diagnostics": getattr(engine, "diagnostics", {}),
                "provenance": getattr(engine, "provenance", {}),
                "numerical_domain": domains,
                "timing_scope": (
                    "required preparation, Full fit, prediction and "
                    "restoration; no OOF/scoring"
                ),
            },
            _CorrectionDataMap(delivered),
        )

    def transform_correction(self) -> StageResult[dict[str, MetaboDataset]]:
        """Evaluate correction candidates and return the selected stages."""
        self._refresh_runtime_config()
        require_raw_correction_scale(self.frame, context="Correction input")
        requested_config = dict(self.config)
        # Cast the internal matrix to float for safe in-place regression
        # updates.
        self._replace_frame(self.frame.astype(float))

        self.config["pipeline_stage"] = "Original"
        # Extract domain context strictly into mathematical arrays
        sample_type_col = self.config.get("sample_type", "Sample Type")
        batch_col = self.config.get("batch", "Batch")
        inject_order_col = self.config.get("inject_order", "Inject Order")

        sample_dict = self.config.get("sample_dict", {})
        qc_label = sample_dict.get("QC sample", "QC")
        actual_label = sample_dict.get("Actual sample", "Sample")
        blank_label = sample_dict.get("Blank sample", "Blank")

        qc_mask = (
            self.frame.columns.get_level_values(sample_type_col) == qc_label
        )
        blank_mask = (
            self.frame.columns.get_level_values(sample_type_col) == blank_label
        )
        batch_array = self.frame.columns.get_level_values(batch_col).values
        order_array = self.frame.columns.get_level_values(
            inject_order_col
        ).values
        req_method, req_label, req_params = _parse_correction_candidate(
            self.config.get("base_est", "QC-RLSC")
        )
        spline_requested = req_method == CUBIC_SPLINE
        fit_order = (
            self._spline_acquisition_order(batch_array, order_array)
            if spline_requested
            else np.asarray(order_array, dtype=float)
        )
        fit_batches = (
            spline_fitting_batches(
                batch_array, fit_order, self.config["spline_scope"]
            )
            if spline_requested
            else batch_array
        )

        # Record the fitting domain. The notame spline uses the reference
        # kernel's endpoint-linear extrapolation beyond its QC envelope.
        support_domain = validate_qc_sample_envelope(
            fit_batches,
            qc_mask,
            np.asarray(
                self.frame.columns.get_level_values(sample_type_col)
                == actual_label,
                dtype=bool,
            ),
            blank_mask,
            fit_order,
            allow_extrapolation=spline_requested
            or req_method
            in {"AUTO", QC_RSC, "RUV-III", "QC-RUV", "WaveICA 2.0"},
        )
        self.config["support_domain"] = {
            "envelopes": support_domain["envelopes"],
            "out_of_envelope_sample_indices": support_domain[
                "out_of_envelope_sample_indices"
            ],
            "boundary_blank_indices": support_domain["boundary_blank_indices"],
            "boundary_blank_count": len(
                support_domain["boundary_blank_indices"]
            ),
            "blank_policy": (
                "boundary blanks may be trimmed from a method fitting domain "
                "and are restored unchanged; internal blanks retain order"
            ),
        }
        # Keep a complete serialized coordinate for model fitting.  Boundary
        # Blanks are excluded by each adapter's Blank policy, but their
        # positions must remain available for prediction/output remapping.
        serialized_order = serialize_inject_order(
            np.asarray(order_array, dtype=float), batch_array
        )
        serialized_global_order = serialize_inject_order(
            np.asarray(order_array, dtype=float)
        )
        coordinate_mode = str(
            self.config.get("inject_order_mode", "serialized")
        ).lower()
        if coordinate_mode not in {"observed", "serialized"}:
            raise ValueError(
                "inject_order_mode must be 'observed' or 'serialized'."
            )
        model_order_array = (
            serialized_order
            if coordinate_mode == "serialized"
            else np.asarray(order_array, dtype=float)
        )
        self.config["inject_order_audit"] = {
            "mode": coordinate_mode,
            "model_order_by_batch": model_order_array.tolist(),
            "serialized_order_by_batch": serialized_order.tolist(),
            "serialized_order_global": serialized_global_order.tolist(),
            "boundary_blank_indices": support_domain["boundary_blank_indices"],
        }
        if support_domain["boundary_blank_indices"]:
            warnings.warn(
                "Boundary Blank samples lie outside the QC support interval; "
                "reference correction methods may trim them and restore their "
                "original values.",
                UserWarning,
                stacklevel=2,
            )

        if blank_mask.any():
            logger.info(
                "Blank policy: {} Blank samples follow each candidate's "
                "declared fitting and output policy.",
                int(blank_mask.sum()),
            )

        is_auto = req_method == "AUTO"
        requested_method = req_method
        implementation = self.config.get("implementation", "python")
        if implementation not in {"python", "r"}:
            raise ValueError("implementation must be 'python' or 'r'.")
        if not is_auto or implementation == "python":
            self._validate_r_options(
                req_method, self._candidate_implementation(req_method)
            )
        if req_method == "MetaNorm-rLOESS":
            if self.config.get("is_logged", False):
                raise ValueError(
                    "MetaNorm-rLOESS expects unlogged positive intensities."
                )
            if self.config.get("is_scaled", False):
                raise ValueError(
                    "MetaNorm-rLOESS expects unscaled positive intensities."
                )

        disabled_candidates = []
        if req_method == "AUTO":
            configured_methods = self.config.get("auto_methods")
            default_pool = [
                "SERRF",
                "RUV-III",
                "WaveICA 2.0",
                "QC-RLSC",
                QC_RSC,
                "MetaNorm-rLOESS",
                "MetaNorm-rGAM",
                "MetaNorm-tGAM",
                CUBIC_SPLINE,
                "QC-SVR",
                "TIGER",
                "QC-RFSC",
            ]
            methods_to_run = list(
                default_pool
                if configured_methods is None
                else configured_methods
            )
            if (
                configured_methods is None
                and self.config["rfsc_mode"] != "batch"
            ):
                methods_to_run.remove("QC-RFSC")
            disabled_candidates = [
                {
                    "method": name,
                    "status": "disabled",
                    "reason": (
                        "Excluded by auto_methods."
                        if configured_methods is not None
                        else "Default AUTO uses QC-RFSC in batch mode."
                    ),
                }
                for name in default_pool
                if name not in methods_to_run
            ]
            logger.info("AUTO mode enabled. Evaluating multiple methods.")
        else:
            methods_to_run = [
                {"method": req_method, "label": req_label, "params": req_params}
            ]

        # ---------------------------------------------------------------------
        # Computation & Evaluation Phase
        # ---------------------------------------------------------------------
        configured_fold_seed = self.config.get("fold_seed")
        if configured_fold_seed is None:
            configured_fold_seed = self.config.get(
                "global_seed", DEFAULT_RANDOM_SEED
            )
        fold_seed = int(
            DEFAULT_RANDOM_SEED
            if configured_fold_seed is None
            else configured_fold_seed
        )
        fold_ids = resolve_qc_folds(
            batch_array,
            qc_mask,
            int(self.config.get("cv_folds", 5)),
            fold_seed,
            strategy=str(self.config.get("qc_validation_strategy", "random")),
            order_array=order_array,
            reserve_boundary_anchors=bool(
                self.config.get("qc_reserve_boundary_anchors", False)
            ),
            min_heldout_qc=self.support_policy.min_qc_for_metric,
            support_policy=self.support_policy,
        )
        if spline_requested:
            support_manifest = self._spline_support(
                batch_array, qc_mask, blank_mask, order_array, fold_ids
            )
        else:
            support_manifest = build_feature_batch_qc_support(
                self.frame,
                batch_array,
                qc_mask,
                np.asarray(order_array, dtype=float),
                blank_mask=blank_mask,
                fold_ids=fold_ids,
                support_policy=self.support_policy,
            )
        self.config["feature_batch_qc_support"] = {
            "policy": support_manifest["policy"],
            "min_qc_for_correction": support_manifest["min_qc_for_correction"],
            "min_qc_for_oof": support_manifest["min_qc_for_oof"],
            "min_distinct_orders": support_manifest["min_distinct_orders"],
            "records": support_manifest["records"],
        }
        sample_ids = self.frame.columns.get_level_values(
            self.dataset.schema.sample_id
        )
        fold_manifest = build_fold_manifest(
            sample_ids,
            batch_array,
            qc_mask,
            np.asarray(order_array, dtype=float),
            fold_ids,
        )
        self.config["fold_manifest"] = fold_manifest.to_dict(orient="records")
        qc_counts = [
            int((qc_mask & (batch_array == batch)).sum())
            for batch in np.unique(batch_array)
        ]
        batch_qc_counts = {
            str(batch): int((qc_mask & (batch_array == batch)).sum())
            for batch in np.unique(batch_array)
        }
        skipped_candidates = []
        spline_support = None
        ruv_controls = None
        ruv_control_reason = None
        if is_auto:
            available_methods = []
            for candidate in methods_to_run:
                method, label, _ = _parse_correction_candidate(candidate)
                required_qcs = max(
                    self.support_policy.min_qc_for_correction,
                    _auto_method_min_qc(
                        method, {**self.config, **self._qc_fit_options}
                    ),
                )
                pooled_spline = (
                    method == CUBIC_SPLINE
                    and self.config["spline_scope"] == "global"
                )
                if (
                    not pooled_spline
                    and min(qc_counts, default=0) < required_qcs
                ):
                    skipped = {
                        "method": label,
                        "status": "skipped",
                        "minimum_qc_required": required_qcs,
                        "minimum_batch_qc_count": min(qc_counts, default=0),
                        "qc_counts_by_batch": batch_qc_counts,
                        "reason": (
                            f"requires at least {required_qcs} QC samples in "
                            "every Batch, "
                            "the least-supported Batch has "
                            f"{min(qc_counts, default=0)}"
                        ),
                    }
                    skipped_candidates.append(skipped)
                    warnings.warn(
                        f"{label} requires at least {required_qcs} QC "
                        "samples per Batch. "
                        "The least-supported Batch has "
                        f"{min(qc_counts, default=0)} QC samples, "
                        "so this method is skipped for this AUTO evaluation.",
                        UserWarning,
                        stacklevel=2,
                    )
                    logger.warning(
                        "Skipping AUTO candidate {}: minimum {} QC samples "
                        "per Batch required, "
                        "observed minimum {} (counts by Batch: {}).",
                        label,
                        required_qcs,
                        min(qc_counts, default=0),
                        batch_qc_counts,
                    )
                else:
                    domain_reason = None
                    if method == CUBIC_SPLINE:
                        try:
                            spline_support = self._spline_support(
                                batch_array,
                                qc_mask,
                                blank_mask,
                                order_array,
                                fold_ids,
                            )
                        except ValueError as exc:
                            domain_reason = str(exc)
                        else:
                            eligible = spline_support["full_eligible"]
                            unsupported_batches = eligible.columns[
                                ~eligible.any(axis=0)
                            ].tolist()
                            if unsupported_batches:
                                domain_reason = (
                                    "No feature satisfies the spline's"
                                    " Full training minimum of "
                                    f"{spline_support['min_qc_for_correction']}"
                                    " observed positive QCs at "
                                    f"{spline_support['min_distinct_orders']}"
                                    " or more distinct orders "
                                    f"in the {self.config['spline_scope']} "
                                    "fitting domain for batches "
                                    f"{unsupported_batches}."
                                )
                            elif (
                                not (
                                    eligible & support_manifest["full_eligible"]
                                )
                                .any()
                                .any()
                            ):
                                domain_reason = (
                                    "No spline-supported feature shares the "
                                    "common AUTO evaluation domain."
                                )
                    elif (
                        method
                        not in {"RUV-III", "QC-RUV", "WaveICA 2.0", QC_RSC}
                        and support_domain["out_of_envelope_sample_indices"]
                    ):
                        domain_reason = (
                            "Sample observations must be bracketed by QC "
                            "samples; out-of-envelope "
                            "positions: "
                            f"{support_domain['out_of_envelope_sample_indices']}"
                        )
                    if domain_reason:
                        skipped_candidates.append(
                            {
                                "method": label,
                                "status": "skipped",
                                "reason": domain_reason,
                            }
                        )
                        warnings.warn(
                            f"{label} skipped for this AUTO evaluation: "
                            f"{domain_reason}",
                            UserWarning,
                            stacklevel=2,
                        )
                        continue
                    if method in {"RUV-III", "QC-RUV"}:
                        if ruv_controls is None and ruv_control_reason is None:
                            try:
                                ruv_controls = (
                                    self._prepare_ruv_control_features(
                                        allow_empirical=False
                                    )
                                )
                            except ValueError as exc:
                                ruv_control_reason = str(exc)
                        if ruv_control_reason:
                            skipped_candidates.append(
                                {
                                    "method": label,
                                    "status": "skipped",
                                    "reason": ruv_control_reason,
                                }
                            )
                            warnings.warn(
                                f"{label} skipped for this AUTO evaluation: "
                                f"{ruv_control_reason}",
                                UserWarning,
                                stacklevel=2,
                            )
                            continue
                    available_methods.append(candidate)
            methods_to_run = available_methods
            if not methods_to_run:
                raise ValueError(
                    "No correction AUTO candidates meet the QC and method "
                    "requirements. "
                    f"Skipped candidates: {skipped_candidates}"
                )
        reserve_anchors = bool(
            self.config.get("qc_reserve_boundary_anchors", False)
        )
        eligible_qc_counts = [
            int(((qc_mask & (batch_array == batch)) & (fold_ids >= 0)).sum())
            for batch in np.unique(batch_array)
        ]
        # Shared OOF support must come from real feature-level observations,
        # not only the number of columns labelled QC. A configured split can
        # leave fewer than four training QCs even when five QC labels exist.
        # This gate is computed before any method runs; a method failure must
        # never downgrade the other candidates to Full-only scoring.
        sample_mask = np.asarray(
            self.frame.columns.get_level_values(sample_type_col) == actual_label
        )
        oof_reference = original_oof_support(
            self.frame,
            batch_array,
            qc_mask,
            sample_mask,
            fold_ids,
            support_matrix_for_plan(
                support_manifest, "oof_eligible", self.frame, batch_array
            ),
        )
        heldout_gain_input_support = support_matrix_for_plan(
            support_manifest, "oof_eligible", self.frame, batch_array
        )
        if heldout_gain_input_support is None:
            raw_values = self.frame.to_numpy(dtype=float)
            heldout_gain_input_support = pd.DataFrame(
                np.isfinite(raw_values) & (raw_values > 0),
                index=self.frame.index,
                columns=self.frame.columns,
            )
        heldout_gain_input = featurewise_heldout_qc_gain(
            self.frame,
            None,
            heldout_gain_input_support,
            batch_array,
            qc_mask,
            np.asarray(fold_ids, dtype=int),
        )
        heldout_gain_units_by_batch = heldout_gain_input.get(
            "unit_count_by_batch", {}
        )
        heldout_gain_common_evidence = all(
            heldout_gain_units_by_batch.get(str(batch), 0) > 0
            for batch in np.unique(batch_array)
        )
        evaluable_feature_counts = [
            int(oof_reference.loc[:, batch_array == batch].any(axis=1).sum())
            for batch in np.unique(batch_array)
        ]
        oof_common_evidence = (
            all(
                count >= self.support_policy.min_qc_for_oof
                and eligible >= self.support_policy.min_qc_for_metric
                and features > 0
                for count, eligible, features in zip(
                    qc_counts, eligible_qc_counts, evaluable_feature_counts
                )
            )
            and heldout_gain_common_evidence
        )
        # Check the proposed split before any fit. A reduced fold count or
        # reserved boundary anchors can change the actual training sizes.
        # When only QC-RSC is available, no other candidate can use this
        # split. In mixed comparisons, keep the other candidates on OOF.
        qcrsc_shortages = []
        qcrsc_fallback = False
        if is_auto and oof_common_evidence:
            available = {
                _parse_correction_candidate(c)[0] for c in methods_to_run
            }
            if QC_RSC in available:
                for batch in pd.unique(batch_array):
                    assignments = fold_ids[qc_mask & (batch_array == batch)]
                    for fold in np.unique(assignments[assignments >= 0]):
                        training = int(np.count_nonzero(assignments != fold))
                        if training < QC_RSC_MIN_QC:
                            qcrsc_shortages.append(
                                {
                                    "batch": str(batch),
                                    "fold": int(fold),
                                    "training_qc": training,
                                }
                            )
                qcrsc_fallback = bool(qcrsc_shortages) and available == {QC_RSC}
                if qcrsc_fallback:
                    oof_common_evidence = False
        qcrsc_reason = (
            f"pmp::QCRSC requires {QC_RSC_MIN_QC} training QCs per Batch "
            "in each shared OOF fit. Insufficient training sets: "
            f"{qcrsc_shortages}"
        )
        self.config["oof_support"] = {
            "qc_counts_by_batch": qc_counts,
            "eligible_qc_counts_by_batch": eligible_qc_counts,
            "evaluable_feature_counts_by_batch": evaluable_feature_counts,
            "heldout_qc_gain_units_by_batch": heldout_gain_units_by_batch,
            "heldout_qc_gain_common_evidence": heldout_gain_common_evidence,
            "reserve_boundary_anchors": reserve_anchors,
            "common_evidence": bool(oof_common_evidence),
        }
        if qcrsc_shortages:
            self.config["oof_support"]["qcrsc_insufficient_training_folds"] = (
                qcrsc_shortages
            )
        if qcrsc_fallback:
            warnings.warn(
                f"{qcrsc_reason}. QC-RSC is the only available AUTO method. "
                "Using the Full-model fallback without held-out validation.",
                UserWarning,
                stacklevel=2,
            )
        elif is_auto and not oof_common_evidence:
            warnings.warn(
                "At least one batch lacks original QC support for shared OOF "
                f"({self.support_policy.min_qc_for_oof} observed QCs, at least "
                f"{self.support_policy.min_qc_for_correction} training QCs "
                "with "
                f"{self.support_policy.min_distinct_orders} distinct orders "
                "per fold, and "
                f"{self.support_policy.min_qc_for_metric} evaluable held-out "
                "QCs plus "
                f"{self.support_policy.min_subject_for_d_ratio} Subjects for "
                "at least one feature, "
                "and at least one fold-supported nonzero raw QC-RSD feature "
                "per batch); "
                "AUTO selection will use the unified Full-model fallback and "
                "will not claim held-out validation.",
                UserWarning,
                stacklevel=2,
            )
            logger.warning(
                "Correction AUTO OOF evidence downgraded to unified Full "
                "fallback "
                "(QC counts by batch: {}; eligible OOF QC by batch: {}; "
                "evaluable feature counts by batch: {}).",
                qc_counts,
                eligible_qc_counts,
                evaluable_feature_counts,
            )

        # Do not spend time constructing held-out matrices once the common
        # evidence gate has already selected Full fallback. Passing an all--1
        # fold vector makes the candidate diagnostics genuinely Full-only rather
        # than computing OOF outputs that are discarded immediately below.
        evaluation_fold_ids = (
            np.full_like(fold_ids, -1)
            if is_auto and not oof_common_evidence
            else fold_ids
        )
        if is_auto and not oof_common_evidence:
            oof_reference.iloc[:, :] = False
            # Persist the executed plan, not the discarded tentative split.
            # The notebook uses this manifest to reconstruct both backends.
            self.config["fold_manifest"] = build_fold_manifest(
                sample_ids,
                batch_array,
                qc_mask,
                np.asarray(order_array, dtype=float),
                evaluation_fold_ids,
            ).to_dict(orient="records")

        fold_plan = CorrectionFoldPlan.from_arrays(
            qc_mask=qc_mask,
            fold_ids=evaluation_fold_ids,
            blank_mask=blank_mask,
            sample_ids=sample_ids,
            full_support_mask=support_matrix_for_plan(
                support_manifest, "full_eligible", self.frame, batch_array
            ),
            oof_support_mask=support_matrix_for_plan(
                support_manifest, "oof_eligible", self.frame, batch_array
            ),
            support_policy=self.support_policy,
        )
        self.config["fold_plan_contract"] = {
            "folds": fold_plan.fold_ids.tolist(),
            "enabled": fold_plan.enabled,
            "owner": "SignalCorrector shared correction runner",
        }

        results_store = {}
        failed_candidates = []
        candidate_implementations = {}
        for candidate in methods_to_run:
            method, label, params = _parse_correction_candidate(candidate)
            if method == QC_RSC and fold_plan.enabled and qcrsc_shortages:
                skipped_candidates.append(
                    {
                        "method": label,
                        "status": "skipped",
                        "reason": qcrsc_reason,
                        "minimum_training_qc_required": QC_RSC_MIN_QC,
                        "insufficient_training_folds": qcrsc_shortages,
                    }
                )
                warnings.warn(
                    f"{label} skipped for this AUTO evaluation: {qcrsc_reason}",
                    UserWarning,
                    stacklevel=2,
                )
                continue
            candidate_implementation = self._candidate_implementation(
                method, params
            )
            candidate_implementations[label] = candidate_implementation
            started = time.perf_counter()
            try:
                candidate_plan = fold_plan
                fit_support = (
                    spline_support
                    if method == CUBIC_SPLINE and is_auto
                    else None
                )
                if fit_support is not None:
                    candidate_plan = CorrectionFoldPlan.from_arrays(
                        qc_mask,
                        evaluation_fold_ids,
                        blank_mask,
                        sample_ids,
                        support_matrix_for_plan(
                            fit_support,
                            "full_eligible",
                            self.frame,
                            batch_array,
                        ),
                        support_matrix_for_plan(
                            fit_support, "oof_eligible", self.frame, batch_array
                        ),
                        support_policy=spline_training_policy(
                            self.support_policy
                        ),
                    )
                with logger.contextualize(
                    implementation=candidate_implementation
                ):
                    evaluated_candidates = self._evaluate_correction_candidates(
                        methods_to_run=[candidate],
                        batch_array=batch_array,
                        qc_mask=qc_mask,
                        blank_mask=blank_mask,
                        order_array=np.asarray(order_array, dtype=float),
                        fold_ids=evaluation_fold_ids,
                        fold_seed=fold_seed,
                        batch_col=batch_col,
                        sample_type_col=sample_type_col,
                        qc_label=qc_label,
                        support_manifest=support_manifest,
                        fit_support_manifest=fit_support,
                        plan=candidate_plan,
                        oof_reference=oof_reference,
                        ruv_controls=ruv_controls,
                    )
                results_store.update(evaluated_candidates)
                for evaluated in results_store.values():
                    evaluated.setdefault(
                        "runtime_seconds", time.perf_counter() - started
                    )
            except Exception as exc:
                if not is_auto:
                    raise
                failed_candidates.append(
                    {
                        "method": label,
                        "implementation": candidate_implementation,
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                logger.warning("Correction candidate {} failed: {}", label, exc)
        if not results_store:
            raise ValueError(
                "No correction AUTO candidate produced a usable result. "
                f"Failed candidates: {failed_candidates}; skipped "
                f"candidates: {skipped_candidates}"
            )

        # ---------------------------------------------------------------------
        # Selection Phase.  A common QC shortage changes the evidence mode for
        # every candidate together; it never lets one candidate silently use
        # Full while another remains on OOF.
        # ---------------------------------------------------------------------
        selection_mode = "oof_scored"
        if is_auto and not oof_common_evidence:
            selection_mode = "full_fallback"
            for result in results_store.values():
                full_rsd = result.get("final_rsd_full")
                qc_performance = result.get("qc_performance_score")
                common_components = result["component_support"]
                fallback_weights = self.config.get(
                    "score_weights_full_fallback"
                )
                if fallback_weights is None:
                    fallback_weights = dict(CORRECTION_FULL_WEIGHTS)
                full_score = self._correction_auto_score(
                    {
                        "qc_performance": qc_performance,
                        "sample_structure": result.get(
                            "sample_structure_score"
                        ),
                    },
                    {
                        "qc_performance": common_components.get(
                            "qc_performance", False
                        ),
                        "sample_structure": common_components.get(
                            "sample_structure", False
                        ),
                    },
                    score_weights=fallback_weights,
                )
                result["d_ratio_evaluation_basis"] = "full_model"
                result["eval_rsd"] = full_rsd
                result["selection_mode"] = "full_fallback"
                result["oof_consistency_score"] = None
                result["heldout_qc_gain_score"] = None
                result["oof_constraint"]["status"] = "downgraded"
                result["oof_constraint"]["reason"] = (
                    f"{qcrsc_reason}. Full fallback"
                    if qcrsc_fallback
                    else (
                        "insufficient original feature-Batch QC support for "
                        "shared OOF; Full fallback"
                    )
                )
                # A common QC shortage is a deliberate, unified downgrade for
                # every candidate.  A method that could not construct an OOF
                # split is therefore still comparable on its Full result in
                # this mode; do not leave the pre-downgrade OOF eligibility
                # flag behind and silently remove it from the ranking.
                validation = result.setdefault("validation", {})
                validation["status"] = "downgraded"
                validation["reason"] = result["oof_constraint"]["reason"]
                validation["evaluation_basis"] = "full_model"
                validation["eligible_for_auto"] = (
                    result["full_blocks"][
                        "applied_blocks_on_evaluation_support"
                    ]
                    > 0
                )
                if not validation["eligible_for_auto"]:
                    validation["reason"] = (
                        "No supported Full block delivered a correction on "
                        "the common evaluation support."
                    )
                effective_weights, components = self._correction_score_payload(
                    {
                        "qc_performance": qc_performance,
                        "sample_structure": result.get(
                            "sample_structure_score"
                        ),
                    },
                    fallback_weights,
                    {
                        "qc_performance": common_components.get(
                            "qc_performance", False
                        ),
                        "sample_structure": common_components.get(
                            "sample_structure", False
                        ),
                    },
                )
                result["score_weights"] = effective_weights
                result["score_components"] = components
                result["score_weight_provenance"] = {
                    "complete": score_weight_provenance(
                        self.config.get("score_weights_complete"),
                        tuple(CORRECTION_COMPLETE_WEIGHTS),
                        defaults=dict(CORRECTION_COMPLETE_WEIGHTS),
                    ),
                    "full_fallback": score_weight_provenance(
                        self.config.get("score_weights_full_fallback"),
                        tuple(CORRECTION_FULL_WEIGHTS),
                        defaults=dict(CORRECTION_FULL_WEIGHTS),
                    ),
                    "active_profile": "full_fallback",
                }
                result["full_components"] = {
                    "qc_performance": qc_performance,
                    "sample_structure": result.get("sample_structure_score"),
                }
                result["selection_profile"] = "full_fallback"
                result["auto_score"] = full_score

        ranked_methods = (
            self._rank_correction_methods(results_store) if is_auto else []
        )
        auto_ranks = {
            method: rank for rank, method in enumerate(ranked_methods, start=1)
        }
        selected_label = (
            ranked_methods[0] if is_auto else next(iter(results_store))
        )
        selected_result = results_store[selected_label]
        if not is_auto:
            # Explicit methods remain drawable as descriptive Full results;
            # this flag does not grant AUTO eligibility or OOF evidence.
            selected_result["explicit_selection"] = True
        selected_method = selected_result.get(
            "method",
            _normalize_correction_method(selected_label),
        )

        if is_auto:
            selected_rsd = self._get_correction_eval_rsd(
                method=selected_label, result=selected_result
            )
            selected_score = su.finite_or_nan(selected_result.get("auto_score"))

            logger.success(
                "Auto selection: "
                f"{_format_correction_method_label(selected_label)} is "
                f"optimal (score = {selected_score:.3f}, "
                f"Full-model QC RSD = {selected_rsd * 100:.2f}%)."
            )
            if selection_mode == "full_fallback":
                logger.warning(
                    "AUTO selected using Full-model fallback; this score has "
                    "no held-out QC validation evidence."
                )
            # Update metric tracker to reflect dynamically chosen algorithm
            self.config["base_est"] = selected_method
            self.config["correction_method_label"] = selected_label

            # Ensure the propagated DataFrames carry the resolved name
            for df in selected_result["stage_dfs"].values():
                df.attrs["base_est"] = selected_method
                df.attrs["correction_method_label"] = selected_label

        candidate_results = (
            [
                {
                    "method": str(label),
                    "implementation": result.get(
                        "implementation", candidate_implementations[label]
                    ),
                    "implementation_provenance": result.get(
                        "implementation_provenance", []
                    ),
                    "selected": str(label) == str(selected_label),
                    "status": (
                        "ok"
                        if result.get("validation", {}).get(
                            "eligible_for_auto", True
                        )
                        else "ineligible"
                    ),
                    "validation": result.get("validation", {}),
                    "numeric_domain": result.get("numeric_domain", {}),
                    "full_blocks": result.get("full_blocks", {}),
                    "eval_rsd": result.get("eval_rsd"),
                    "final_rsd_oof": result.get("final_rsd_oof"),
                    "final_rsd_full": result.get("final_rsd_full"),
                    "median_qc_rsd_improvement_score": result.get(
                        "median_qc_rsd_improvement_score"
                    ),
                    "featurewise_qc_rsd_improvement_score": result.get(
                        "featurewise_qc_rsd_improvement_score"
                    ),
                    "technical_precision_score": result.get(
                        "technical_precision_score"
                    ),
                    "qc_performance_score": result.get("qc_performance_score"),
                    "heldout_qc_gain_score": result.get(
                        "heldout_qc_gain_score"
                    ),
                    "heldout_qc_gain": result.get("heldout_qc_gain", {}),
                    "d_ratio_baseline_median": result.get(
                        "d_ratio_baseline_median"
                    ),
                    "d_ratio_current_full_median": result.get(
                        "d_ratio_current_full_median"
                    ),
                    "d_ratio_current_oof_median": result.get(
                        "d_ratio_current_oof_median"
                    ),
                    "d_ratio_evaluation_basis": result.get(
                        "d_ratio_evaluation_basis"
                    ),
                    "d_ratio_preservation_score": result.get(
                        "d_ratio_preservation_score"
                    ),
                    "sample_structure_score": result.get(
                        "sample_structure_score"
                    ),
                    "auto_score": result.get("auto_score"),
                    "rank": auto_ranks.get(label),
                    "selection_mode": result.get(
                        "selection_mode", selection_mode
                    ),
                    "oof_consistency_score": result.get(
                        "oof_consistency_score"
                    ),
                    "oof_constraint": result.get("oof_constraint", {}),
                    "score_weights": result.get("score_weights", {}),
                    "score_components": result.get("score_components", {}),
                    "full_components": result.get("full_components", {}),
                    "selection_profile": result.get(
                        "selection_profile", selection_mode
                    ),
                    "runtime_seconds": result.get("runtime_seconds"),
                    "execution_timing": result.get("execution_timing", {}),
                    "kernel_seconds": result.get("kernel_seconds"),
                    "metric_seconds": result.get("metric_seconds"),
                    "score_weight_provenance": result.get(
                        "score_weight_provenance", {}
                    ),
                }
                for label, result in results_store.items()
            ]
            if is_auto
            else []
        )
        valid_scores = sorted(
            (
                score
                for result in candidate_results
                if result["status"] == "ok"
                and np.isfinite(
                    score := su.finite_or_nan(result.get("auto_score"))
                )
            ),
            reverse=True,
        )
        selection = {
            "requested_implementation": implementation,
            "implementation": selected_result.get(
                "implementation", candidate_implementations[selected_label]
            ),
            "candidate_implementations": candidate_implementations,
            "implementation_provenance": selected_result.get(
                "implementation_provenance", []
            ),
            "native_diagnostics": selected_result.get("native_diagnostics", {}),
            "numeric_domain": selected_result.get("numeric_domain", {}),
            "validation": selected_result.get("validation", {}),
            "failed_candidates": failed_candidates,
            "skipped_candidates": skipped_candidates,
            "disabled_candidates": disabled_candidates,
            "requested_method": requested_method,
            "selected_method": selected_method,
            "selected_label": selected_label,
            "candidate_params": selected_result.get("candidate_params", {}),
            "fold_seed": selected_result.get("fold_seed"),
            "model_seed": selected_result.get("model_seed"),
            "effective_model_seed": selected_result.get("effective_model_seed"),
            "full_blocks": selected_result.get("full_blocks", {}),
            "is_auto": is_auto,
            "selected_score": (
                float(selected_result.get("auto_score"))
                if is_auto
                and np.isfinite(
                    su.finite_or_nan(selected_result.get("auto_score"))
                )
                else None
            ),
            "selection_margin": (
                valid_scores[0] - valid_scores[1]
                if is_auto and len(valid_scores) > 1
                else None
            ),
            "candidate_results": candidate_results,
            "selection_mode": selection_mode if is_auto else "fixed",
            "oof_evidence_status": (
                "available"
                if oof_common_evidence
                else "insufficient_QC_evidence"
            ),
            "qc_counts_by_batch": qc_counts,
            "qc_support_policy": self.support_policy.as_dict(),
            "effective_qc_fit_options": dict(self._qc_fit_options),
            "scorecard": self._build_correction_scorecard(
                results_store, selection_mode, failed_candidates
            ),
        }
        self.config["selection"] = selection
        self.config["is_auto"] = is_auto

        # Keep candidate stage matrices local; only selected outputs cross the
        # StageResult boundary and no ad-hoc DataFrame attribute is created.
        stage_dfs = selected_result["stage_dfs"]
        for df in stage_dfs.values():
            df.attrs["selection"] = dict(selection)
            df.attrs["is_auto"] = is_auto
        selected_stages = {
            name: stage
            for name, stage in stage_dfs.items()
            if name != "Original"
        }
        final_stage = list(selected_stages.values())[-1]
        prediction = selected_result["pred_df"]
        self.config.update(final_stage.attrs)
        self._correction_output_attrs = dict(self.config)
        selected_datasets = _CorrectionDataMap(
            {
                name: self._to_dataset(
                    stage,
                    context_updates={
                        "pipeline_stage": "Correction",
                        "extra_attrs": {
                            **self.dataset.context.extra_attrs,
                            "value_scale": "raw_positive",
                        },
                    },
                    feature_metadata=self._correction_feature_metadata(stage),
                )
                for name, stage in selected_stages.items()
            }
        )
        prediction_dataset = (
            self._to_dataset(prediction) if prediction is not None else None
        )
        result = StageResult(
            data=selected_datasets,
            audit=CorrectionAuditPayload(
                metric_values=self.correction_metrics,
                requested_method=requested_method,
                selected_method=selected_method,
                selected_label=selected_label,
                is_auto=is_auto,
                sample_type_column=sample_type_col,
                batch_column=batch_col,
                injection_order_column=inject_order_col,
                qc_label=qc_label,
                actual_label=actual_label,
                plot_payload=CorrectionPlotPayload(
                    source_data=snapshot_dataset(self.dataset),
                    selected_stages={
                        name: snapshot_dataset(stage)
                        for name, stage in selected_datasets.items()
                    },
                    candidate_results=snapshot_plot_value(results_store),
                    selected_prediction=(
                        snapshot_dataset(prediction_dataset)
                        if prediction_dataset is not None
                        else None
                    ),
                    internal_standard_ids=tuple(self.valid_internal_standards),
                    boundary_type=self.config.get("boundary", "IQR"),
                ),
            ),
        )
        for key in (
            "base_est",
            "implementation",
            "rloess_span_selection",
            "rloess_span",
            "rloess_iterations",
        ):
            self.config[key] = requested_config[key]
        return result

    def _validate_r_options(self, method: str, implementation: str) -> None:
        """Reject misleading implementation-specific inputs before fitting."""
        r_only = ("serrf_r_source",)
        if implementation != "r":
            if self.config.get("implementation") == "python" and (
                any(self.config.get(key) is not None for key in r_only)
                or self.config.get("waveica_alpha", 0.0) != 0.0
            ):
                raise ValueError(
                    "R-specific options require implementation='r'."
                )
            if self.config.get(
                "ruv_control_features"
            ) is not None and method not in {"RUV-III", "QC-RUV", "AUTO"}:
                raise ValueError(
                    "Explicit ruv_control_features require method='RUV-III', "
                    "'QC-RUV' or 'AUTO'."
                )
            return
        if method != "MetaNorm-rLOESS" and (
            self.config.get("is_logged") or self.config.get("is_scaled")
        ):
            raise ValueError(
                f"R {method} expects unlogged, unscaled raw intensities."
            )
        if method == "SERRF" and not self.config.get("serrf_r_source"):
            raise ValueError(
                "R SERRF requires serrf_r_source pointing to the pinned "
                "author source or its verified extracted function file."
            )
        native_defaults = {}
        if method == "MetaNorm-rLOESS":
            # The original worker fixes GCV and symmetric LOESS settings.
            # Reject native overrides rather than silently ignoring them.
            native_defaults = {
                "rloess_span_selection": "gcv",
                "rloess_span": 0.75,
                "rloess_iterations": 4,
            }
        elif method == "WaveICA 2.0":
            native_defaults = {
                "waveica_levels": None,
                "waveica_spline_knots": 5,
                "waveica_max_iter": 1000,
            }
        elif method == "SERRF":
            native_defaults = {
                "serrf_backend": "loky",
                "serrf_batch_size": "auto",
            }
        elif method == "QC-RFSC":
            # QC-RFSC exposes the same explicit forest parameters in the
            # source-equivalent R adapter and the native estimator. They are
            # therefore valid comparison settings and must not be rejected as
            # Python-only options.
            native_defaults = {}
        changed = [
            key
            for key, default in native_defaults.items()
            if self.config.get(key) != default
        ]
        if changed:
            raise ValueError(
                f"Native Python options do not tune R {method}: {changed}."
            )

    @log_execution_time
    def run_signal_correction(
        self,
        output_dir: str | None = None,
        **runtime_overrides: object,
    ) -> StageResult[dict[str, MetaboDataset]]:
        """Return the structured signal-correction stage result.

        Named keyword settings such as ``base_est``, ``loess_span``,
        ``rloess_span``, or ``serrf_n_tree`` take precedence over the pipeline
        configuration and module defaults for this processor instance.
        """
        return CorrectionStageRunner(
            self,
            output_dir,
            runtime_overrides=runtime_overrides,
            allowed_override_keys=self._RUNTIME_CONFIG_KEYS,
        ).run()

    @property
    def correction_metrics(self) -> Dict[str, Any]:
        """Extracts comprehensive multi-stage correction metrics."""
        execution = {
            **self.config,
            **getattr(self, "_correction_output_attrs", {}),
        }
        stage = execution.get("pipeline_stage", "Unknown")
        rsd_base = execution.get("qc_rsd_baseline")
        rsd_curr_oof = execution.get("qc_rsd_current_oof")
        rsd_curr_full = execution.get("qc_rsd_current_full")
        hist_oof = execution.get("rsd_history_oof", {})
        hist_full = execution.get("rsd_history_full", {})
        method = _normalize_correction_method(
            execution.get("base_est", "Unknown")
        )

        metrics = {
            "correction_status": stage,
            "selection": execution.get(
                "selection",
                {
                    "requested_method": method,
                    "selected_method": method,
                    "selected_label": execution.get(
                        "correction_method_label", method
                    ),
                    "is_auto": execution.get("is_auto", False),
                    "selected_score": None,
                    "selection_margin": None,
                    "candidate_results": [],
                },
            ),
            "overall_performance": {
                "median_qc_rsd_baseline": rsd_base,
                "median_qc_rsd_current_oof": rsd_curr_oof,
                "median_qc_rsd_current_full": rsd_curr_full,
                "relative_noise_reduction_oof": None,
                "relative_noise_reduction_full": None,
            },
            "stages_executed": [],
        }

        if rsd_base is not None and rsd_base > 0:
            if rsd_curr_oof is not None:
                oof_reduction = (rsd_base - rsd_curr_oof) / rsd_base
                metrics["overall_performance"][
                    "relative_noise_reduction_oof"
                ] = oof_reduction
            if rsd_curr_full is not None:
                full_reduction = (rsd_base - rsd_curr_full) / rsd_base
                metrics["overall_performance"][
                    "relative_noise_reduction_full"
                ] = full_reduction

        for stage_name in hist_oof.keys():
            if stage_name == "Original":
                continue

            alg_identifier = method
            if "Inter-batch" in stage_name:
                alg_identifier = "QC Mean Alignment"

            # Dynamically build parameter dict based on the executed algorithm
            stage_params = {}
            if alg_identifier != "QC Mean Alignment":
                if alg_identifier in ("QC-RLSC", "LOESS"):
                    stage_params["loess_span"] = execution.get("loess_span")
                    stage_params["loess_degree"] = execution.get("loess_degree")
                    stage_params["rlsc_span_selection"] = execution.get(
                        "rlsc_span_selection"
                    )
                    stage_params["rlsc_span_range"] = execution.get(
                        "rlsc_span_range"
                    )
                    stage_params["rlsc_gcv_tolerance"] = execution.get(
                        "rlsc_gcv_tolerance"
                    )
                elif alg_identifier in ("QC-RFSC", "RF"):
                    stage_params["n_estimators"] = execution.get("rf_n_tree")
                elif alg_identifier == "QC-SVR":
                    stage_params["svr_kernel"] = execution.get("svr_kernel")
                    stage_params["svr_c"] = execution.get("svr_c")
                    stage_params["svr_gamma"] = execution.get("svr_gamma")
                elif alg_identifier == "SERRF":
                    stage_params["n_estimators"] = execution.get("serrf_n_tree")
                    stage_params["n_corr_features"] = execution.get(
                        "serrf_corr_features"
                    )
                    stage_params["backend"] = execution.get("serrf_backend")
                    stage_params["batch_size"] = execution.get(
                        "serrf_batch_size"
                    )
                elif alg_identifier == "RUV-III":
                    stage_params["ruv_k"] = execution.get("ruv_k")
                elif alg_identifier == "QC-RUV":
                    stage_params["ruv_k"] = execution.get("ruv_k")
                elif alg_identifier == "WaveICA 2.0":
                    stage_params["n_components"] = execution.get(
                        "waveica_components"
                    )
                    stage_params["cutoff"] = execution.get("waveica_cutoff")
                    stage_params["n_levels"] = execution.get("waveica_levels")
                    stage_params["spline_knots"] = execution.get(
                        "waveica_spline_knots"
                    )
                    stage_params["max_iter"] = execution.get("waveica_max_iter")
                elif alg_identifier in {"MetaNorm-rLOESS", CUBIC_SPLINE}:
                    provenance = metrics["selection"].get(
                        "implementation_provenance", []
                    )
                    if provenance:
                        stage_params.update(provenance[0].get("parameters", {}))

                if metrics["selection"].get("implementation") == "r":
                    provenance = metrics["selection"].get(
                        "implementation_provenance", []
                    )
                    stage_params = (
                        dict(provenance[0].get("parameters", {}))
                        if provenance
                        else {}
                    )
                elif alg_identifier not in (
                    "RUV-III",
                    "WaveICA 2.0",
                    "MetaNorm-rLOESS",
                ):
                    stage_params["cv_folds"] = execution.get("cv_folds")

            metrics["stages_executed"].append(
                {
                    "stage_name": stage_name,
                    "algorithm": alg_identifier,
                    "parameters": stage_params,
                    "stage_qc_rsd_oof": hist_oof.get(stage_name),
                    "stage_qc_rsd_full": hist_full.get(stage_name),
                }
            )

        return metrics
