"""Implement QC-anchored regression correction kernels.

``RegressionCorrector`` fits QC-RLSC, QC-SVR, or QC-RFSC models from numerical
arrays and returns intra- and inter-batch correction stages. Domain metadata,
candidate selection, file export, and plotting are intentionally excluded.
"""

import warnings
from numbers import Integral
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import TransformedTargetRegressor
from ..forest import FastRandomForestRegressor as RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from ...constants import DEFAULT_RANDOM_SEED
from ...runtime import joblib_execution_context
from ..r_backend import require_r_functions
from .algorithms import CorrectionModel, _reject_legacy_robust_rlsc
from .execution import run_correction_validation
from .forest_parallel import feature_worker_count, reserve_forest_rngs
from .loess_gcv import fit_loess_gcv_batch
from .qc_validation import validate_qc_sample_envelope
from .regression_reference import predict_r_regression


class RSampleStandardScaler(StandardScaler):
    """Match R ``scale``'s sample-SD convention for e1071 predictors/target."""

    def fit(self, X, y=None, sample_weight=None):
        """Estimate column means and scale nonconstant columns by their sample
        SD.
        """
        super().fit(X, y=y, sample_weight=sample_weight)
        count = np.asarray(self.n_samples_seen_, dtype=float)
        if self.with_std:
            adjustment = np.sqrt(count / np.maximum(count - 1, 1))
            self.scale_ = np.where(self.var_ > 0, self.scale_ * adjustment, 1.0)
        return self


class RegressionCorrector:
    """Pure mathematical engine for regression-based drift correction."""

    def __init__(
        self, method: str, *, min_training_qc: int = 4, **kwargs: object
    ) -> None:
        """
        Initialize purely with mathematical hyperparameters.
        No domain knowledge (like sample types or columns) is permitted here.
        min_training_qc defaults to the four-observation R adapter contract.
        With three QCs, batch forests need an explicitly smaller split size;
        global forests can use the pooled training observations.
        """
        _reject_legacy_robust_rlsc(method)
        self.method = method.upper()
        self.params = kwargs
        if (
            isinstance(min_training_qc, bool)
            or not isinstance(min_training_qc, Integral)
            or min_training_qc < 3
        ):
            raise ValueError(
                "min_training_qc must be an integer of at least 3."
            )
        if (
            kwargs.get("implementation", "python") == "r"
            and min_training_qc != 4
        ):
            raise ValueError(
                "R regression adapters use a fixed min_training_qc of 4."
            )
        if min_training_qc == 3:
            if self.method in ("LOESS", "LOWESS", "QC-RLSC"):
                raise ValueError(
                    "QC-RLSC requires at least four valid training QCs."
                )
            if (
                self.method in ("RF", "RANDOM FOREST", "QC-RFSC")
                and kwargs.get("rfsc_mode", "batch") == "batch"
                and (
                    kwargs.get("rf_min_samples_split", 6) not in (2, 3)
                    or kwargs.get("rf_min_samples_leaf", 1) != 1
                )
            ):
                raise ValueError(
                    "Three-QC batch QC-RFSC requires rf_min_samples_split = "
                    "2 or 3 "
                    "and rf_min_samples_leaf = 1 to permit a tree split."
                )
        self.min_training_qc = int(min_training_qc)
        self.provenance: dict[str, object] = {}

    def _rfsc_model_seed(self) -> int:
        """Resolve the seed reset at each R/Python numerical fit boundary."""
        seed = self.params.get("model_seed")
        if seed is None:
            seed = self.params.get("global_seed", DEFAULT_RANDOM_SEED)
        return int(seed)

    def _rfsc_rng_contract(self, scope: str, implementation: str) -> dict:
        """Describe lifecycle alignment without claiming identical RNG draws."""
        return {
            "seed": self._rfsc_model_seed(),
            "reset_scope": scope,
            "within_fit": "continuous stream across input feature order",
            "feature_seed_reset": False,
            "cross_library_random_draws_identical": False,
            "python_parallelism": (
                "parallel feature chunks; one thread per forest"
            ),
            "python_feature_n_jobs": int(self.params.get("n_jobs", -1)),
            "python_forest_n_jobs": 1,
            "python_estimator": (
                "pimqc.processing.forest.FastRandomForestRegressor"
            ),
            "python_rng_reservation": "input-order per-tree seed segments",
            "implementation": implementation,
            "reference_note": (
                "R sets the seed once per adapter call; statTarget's one-row "
                "progress-bar duplicate also consumes R RNG. Library draws "
                "and bootstrap samples are not claimed to be identical."
            ),
        }

    def _build_correction_pipeline(
        self,
        *,
        rf_random_state=None,
        rf_n_jobs: int = 1,
    ) -> CorrectionModel:
        """Construct a regressor with explicit forest RNG and CPU ownership."""
        if self.method in ("RF", "RANDOM FOREST", "QC-RFSC"):
            # statTarget::shiftCor uses randomForest::randomForest with
            # ntree=500 by default, bootstrap sampling, and nodesize=5 for a
            # regression forest.  The correction model has one injection-order
            # predictor, so max_features=1.0 is the corresponding Python
            # setting. R stops splitting children with <= nodesize bootstrap
            # observations; leaf=5 would instead prohibit smaller daughters.
            model_seed = (
                self._rfsc_model_seed()
                if rf_random_state is None
                else rf_random_state
            )
            return RandomForestRegressor(
                n_estimators=int(self.params.get("rf_n_tree", 500)),
                min_samples_split=int(
                    self.params.get("rf_min_samples_split", 6)
                ),
                min_samples_leaf=int(self.params.get("rf_min_samples_leaf", 1)),
                max_features=self.params.get("rf_max_features", 1.0),
                bootstrap=bool(self.params.get("rf_bootstrap", True)),
                random_state=model_seed,
                n_jobs=rf_n_jobs,
            )
        elif self.method in ("SVR", "QC-SVR", "QC-SVRC"):
            # SVR is inherently single-threaded in scikit-learn
            base_svr = make_pipeline(
                RSampleStandardScaler(),
                SVR(
                    kernel=self.params.get("svr_kernel", "rbf"),
                    C=self.params.get("svr_c", 1.0),
                    gamma=self.params.get("svr_gamma", 1.0),
                    epsilon=self.params.get("svr_epsilon", 0.1),
                ),
            )
            return TransformedTargetRegressor(
                regressor=base_svr, transformer=RSampleStandardScaler()
            )
        else:
            raise ValueError(f"Unsupported pipeline method: '{self.method}'.")

    def _fit_stat_target_global(
        self,
        intensity_df: pd.DataFrame,
        qc_mask: np.ndarray,
        order_array: np.ndarray,
        blank_mask: np.ndarray,
        implementation: str,
        *,
        training_qc: np.ndarray | None = None,
        is_full: bool = True,
    ) -> Dict[str, pd.DataFrame]:
        """Fit one global training set on a fixed acquisition domain.

        Original QC identities determine the domain and boundary Blank trim.
        The explicit training mask alone determines response fitting and the
        restoring mean. The caller owns the Full/OOF loop.
        """
        original = intensity_df
        original_blank = np.asarray(blank_mask, dtype=bool)
        qc_mask = np.asarray(qc_mask, dtype=bool)
        order_array = np.asarray(order_array, dtype=float)
        training_qc = (
            qc_mask.copy()
            if training_qc is None
            else np.asarray(training_qc, dtype=bool)
        )
        if training_qc.shape != qc_mask.shape or np.any(training_qc & ~qc_mask):
            raise ValueError(
                "Global RFSC training mask must select original QC."
            )
        # REGfit requires QC endpoints, but acquisition Blank injections may
        # legitimately precede/follow that envelope. Use the common role
        # contract once for both backends; interior Blanks keep their sequence
        # positions and biological Samples outside the envelope still fail.
        support = validate_qc_sample_envelope(
            np.zeros(original.shape[1], dtype=int),
            qc_mask,
            ~qc_mask & ~original_blank,
            original_blank,
            order_array,
        )
        boundary_blank = np.asarray(support["boundary_blank_mask"], dtype=bool)
        active = ~boundary_blank
        if boundary_blank.any() and is_full:
            warnings.warn(
                "QC-RFSC statTarget-global excludes boundary Blanks from the "
                "fitting sequence and restores their original output values.",
                UserWarning,
                stacklevel=2,
            )
        if boundary_blank.any():
            intensity_df = original.loc[:, active]
            qc_mask = qc_mask[active]
            training_qc = training_qc[active]
            order_array = order_array[active]
            blank_mask = original_blank[active]
        if implementation == "r":
            frame, provenance = predict_r_regression(
                intensity_df,
                np.zeros(intensity_df.shape[1], dtype=int),
                order_array,
                training_qc,
                blank_mask,
                "QC-RFSC",
                {
                    **self.params,
                    "rfsc_mode": "statTarget-global",
                    "_original_qc_mask": qc_mask.tolist(),
                },
            )
            if is_full:
                self.provenance.update(provenance)
            full = intensity_df.copy().astype(float)
            # The R adapter returns the fitted baseline.  Use the same
            # pi-metaboqc QC-mean restoration as the production batch route,
            # while keeping the source fitting scope and coordinates global.
            qc_values = intensity_df.loc[:, training_qc & ~blank_mask]
            qc_mean = qc_values.mean(axis=1)
            full.loc[:, :] = qc_mean.to_numpy()[:, None] * (
                intensity_df.to_numpy(dtype=float) / frame.to_numpy(dtype=float)
            )
            full.loc[:, blank_mask] = intensity_df.loc[:, blank_mask]
        else:
            values = intensity_df.to_numpy(dtype=float, copy=True)
            order = np.asarray(order_array, dtype=float)
            qc = np.asarray(training_qc, dtype=bool)
            blank = np.asarray(blank_mask, dtype=bool)
            sorted_idx = np.argsort(order, kind="stable")
            if (
                len(sorted_idx) < 2
                or not qc[sorted_idx[0]]
                or not qc[sorted_idx[-1]]
            ):
                raise ValueError(
                    "QC-RFSC statTarget-global requires the first and last "
                    "samples in the globally ordered sequence to be QC."
                )
            qpos = np.flatnonzero(qc[sorted_idx])
            # In the sparse-batch extension the forest learns a single curve
            # from pooled QCs. Require enough real responses for a tree split.
            pooled_minimum = self.min_training_qc
            if pooled_minimum == 3:
                pooled_minimum = max(
                    pooled_minimum,
                    int(self.params.get("rf_min_samples_split", 6)),
                    2 * int(self.params.get("rf_min_samples_leaf", 1)),
                )
            if len(qpos) < pooled_minimum:
                raise ValueError(
                    "QC-RFSC statTarget-global requires at least "
                    f"{pooled_minimum} pooled QC samples."
                )
            predictor = np.arange(len(sorted_idx), dtype=float)
            ordered_values = values[:, sorted_idx]
            observed = np.isfinite(ordered_values[:, qpos])
            if self.min_training_qc == 3:
                observed &= ordered_values[:, qpos] > 0
            eligible = observed.sum(axis=1) >= pooled_minimum
            if is_full:
                self.provenance["rfsc_pooled_min_training_qc"] = pooled_minimum
            generators = reserve_forest_rngs(
                self._rfsc_model_seed(),
                int(self.params.get("rf_n_tree", 500)),
                eligible,
            )

            def fit_global_feature(row, valid, fit_rng):
                y = row[qpos]
                if valid.sum() < pooled_minimum:
                    return np.full(len(predictor), np.nan)
                model = self._build_correction_pipeline(
                    rf_random_state=fit_rng,
                    rf_n_jobs=1,
                )
                model.fit(predictor[qpos][valid, None], y[valid])
                output = model.predict(predictor[:, None])
                if not is_full:
                    # Preserve valid training support per feature; imputed or
                    # another feature's endpoints do not permit extrapolation.
                    observed_positions = qpos[valid]
                    output[
                        (predictor < observed_positions.min())
                        | (predictor > observed_positions.max())
                    ] = np.nan
                return output

            backend = self._forest_backend()
            with joblib_execution_context(backend):
                baseline_sorted = np.asarray(
                    Parallel(
                        n_jobs=feature_worker_count(
                            int(self.params.get("n_jobs", -1)),
                            len(ordered_values),
                        ),
                        batch_size=self.params.get(
                            "regression_batch_size", "auto"
                        ),
                    )(
                        delayed(fit_global_feature)(row, valid, rng)
                        for row, valid, rng in zip(
                            ordered_values, observed, generators
                        )
                    )
                )
            baseline = np.full_like(values, np.nan)
            baseline[:, sorted_idx] = baseline_sorted
            qc_values = np.where(observed, ordered_values[:, qpos], np.nan)
            qc_mean = np.nanmean(qc_values, axis=1)
            corrected = qc_mean[:, None] * values / baseline
            corrected[:, blank] = values[:, blank]
            full = pd.DataFrame(
                corrected,
                index=intensity_df.index,
                columns=intensity_df.columns,
            )
        if boundary_blank.any():
            restored = original.copy().astype(float)
            restored.loc[:, active] = full.to_numpy(dtype=float)
            full = restored
        full.loc[:, original_blank] = original.loc[:, original_blank]
        full.attrs.update(original.attrs)
        if is_full:
            self.provenance["boundary_blank_policy"] = {
                "scope": "global_sequence",
                "trimmed_count": int(boundary_blank.sum()),
                "trimmed_sample_ids": [
                    str(x) for x in original.columns[boundary_blank]
                ],
                "interior_blank_positions_retained": True,
                "restored_original_values": True,
            }
            self.provenance.setdefault("rfsc_reference", {}).update(
                {
                    "identity": "QC-RFSC (statTarget-global)",
                    "scope": "global_sequence",
                    "predictor": "ordered_sample_position",
                    "blank_policy": "passthrough",
                    "rng_contract": self._rfsc_rng_contract(
                        "global Full fit", implementation
                    ),
                    "validation": (
                        "shared explicit training subsets; fold-refitted "
                        "center and R temporary KNN"
                    ),
                    "implementation_boundary": (
                        "R temporarily KNN-completes training responses; "
                        "Python "
                        "fits originally observed responses. This existing "
                        "Full "
                        "implementation difference is retained."
                    ),
                }
            )
        return {"Global corrected": full}

    def fit_transform(
        self,
        intensity_df: pd.DataFrame,
        batch_array: np.ndarray,
        qc_mask: np.ndarray,
        order_array: np.ndarray,
        blank_mask: np.ndarray | None = None,
        *,
        fold_ids: np.ndarray | None = None,
        plan=None,
    ) -> Dict[str, Tuple[pd.DataFrame, pd.DataFrame | None]]:
        """Execute core mathematical fitting using pure arrays and masks."""
        if blank_mask is None:
            blank_mask = np.zeros(intensity_df.shape[1], dtype=bool)
        else:
            blank_mask = np.asarray(blank_mask, dtype=bool)
            if blank_mask.shape != (intensity_df.shape[1],):
                raise ValueError(
                    "blank_mask must align with intensity_df columns."
                )
        implementation = str(self.params.get("implementation", "python"))
        if implementation not in {"python", "r"}:
            raise ValueError("Regression implementation must be python or r.")
        self.provenance["min_training_qc"] = self.min_training_qc
        if implementation == "r":
            requirements = {
                "QC-RFSC": {"statTarget": ("REGfit",)},
                "QC-RLSC": {"qcrlscR": ("qc.rlsc",)},
                "LOESS": {"qcrlscR": ("qc.rlsc",)},
                "LOWESS": {"qcrlscR": ("qc.rlsc",)},
                "QC-SVR": {
                    "masscleaner": ("normalize_data",),
                    "massdataset": ("create_mass_dataset",),
                },
            }
            require_r_functions(requirements.get(self.method, {}))
        if (
            self.method in ("RF", "RANDOM FOREST", "QC-RFSC")
            and str(self.params.get("rfsc_mode", "batch"))
            == "statTarget-global"
        ):
            execution = {}
            self.diagnostics = {"execution": execution}

            def fit_global(context):
                return self._fit_stat_target_global(
                    intensity_df,
                    np.asarray(qc_mask, dtype=bool),
                    np.asarray(order_array, dtype=float),
                    np.asarray(blank_mask, dtype=bool),
                    implementation,
                    training_qc=context.training_qc,
                    is_full=context.is_full,
                )

            result = run_correction_validation(
                intensity_df,
                fit_global,
                qc_mask=qc_mask,
                fold_ids=fold_ids,
                blank_mask=blank_mask,
                plan=plan,
                diagnostics=execution,
            )
            self.diagnostics["rfsc_reference"] = self.provenance.get(
                "rfsc_reference", {}
            )
            available = execution.get("oof_status") in {"ok", "partial"}
            self.diagnostics["oof_available"] = available
            self.provenance["rfsc_reference"]["oof_available"] = available
            self._record_validation(
                intensity_df, result, execution, fold_ids, plan
            )
            return result
        qc = np.asarray(qc_mask, dtype=bool)
        batches = np.asarray(batch_array)
        order = np.asarray(order_array, dtype=float)
        blank = np.asarray(blank_mask, dtype=bool)
        if any(
            x.shape != (intensity_df.shape[1],) for x in (qc, batches, order)
        ):
            raise ValueError(
                "Regression metadata must align with sample columns."
            )
        if (qc & blank).any() or not np.isfinite(order).all():
            raise ValueError(
                "QC/Blank roles must be disjoint and orders finite."
            )
        values = intensity_df.to_numpy(dtype=float)
        execution = {}
        self.diagnostics = {"execution": execution}
        if self.method in ("RF", "RANDOM FOREST", "QC-RFSC"):
            self.provenance["rfsc_reference"] = {
                "reference": "statTarget::REGfit / randomForest",
                "scope": "batch",
                "n_estimators": int(self.params.get("rf_n_tree", 500)),
                "python_min_samples_split": int(
                    self.params.get("rf_min_samples_split", 6)
                ),
                "python_min_samples_leaf": int(
                    self.params.get("rf_min_samples_leaf", 1)
                ),
                "reference_nodesize": 5,
                "REGfit_output": "raw / predicted_baseline",
                "shiftCor_output_scale": "REGfit output * 1000",
                "pi_compatible_scale": (
                    "REGfit output * original training QC mean"
                ),
                "equivalence_note": (
                    "Node stopping aligned; bootstrap multiplicities and "
                    "library split details may differ."
                ),
                "rng_contract": self._rfsc_rng_contract(
                    "each Full/fold Batch fit", implementation
                ),
            }
        self.provenance["correction_scale"] = {
            "reference_anchor": (
                "training_QC_median"
                if self.method in {"SVR", "QC-SVR", "QC-SVRC"}
                else "training_QC_mean"
                if self.method in {"LOESS", "LOWESS", "QC-RLSC"}
                else "REGfit_ratio_then_framework_QC_mean_restore"
            ),
            "intra_batch": (
                "raw-intensity scale restored using original training QC"
            ),
            "inter_batch": "additional pi-metaboqc training-QC mean alignment",
        }
        fit_diagnostics = {}

        def fit_and_correct(context):
            training_qc = context.training_qc
            label = "full" if context.is_full else f"fold_{context.fold_id}"
            # The entire correction, including its centering and batch
            # alignment, is fitted on these training QCs only.
            predicted = np.full_like(values, np.nan)
            for batch in np.unique(batches):
                mask = batches == batch
                frame = intensity_df.loc[:, mask]
                train = training_qc[mask] & ~blank[mask]
                if train.sum() < self.min_training_qc:
                    continue
                baseline, detail = self._fit_batch_baseline(
                    frame,
                    train,
                    order[mask],
                    blank[mask],
                    implementation,
                    qc[mask],
                )
                predicted[:, mask] = baseline
                fit_diagnostics[f"{label}/{batch}"] = detail
            finite = np.isfinite(predicted) & (predicted > 0)
            predicted = np.where(finite, predicted, np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                corrected = np.full_like(values, np.nan)
                for batch in np.unique(batches):
                    mask = batches == batch
                    original_qc_values = np.where(
                        training_qc[mask][None, :]
                        & np.isfinite(values[:, mask])
                        & (values[:, mask] > 0),
                        values[:, mask],
                        np.nan,
                    )
                    # masscleaner restores the training-QC median. qcrlscR
                    # restores its mean. Keep each original method's anchor;
                    # inter-batch alignment below is a separate framework step.
                    anchor = (
                        np.nanmedian
                        if self.method in {"SVR", "QC-SVR", "QC-SVRC"}
                        else np.nanmean
                    )
                    center = anchor(original_qc_values, axis=1)
                    corrected[:, mask] = (
                        center[:, None] * values[:, mask] / predicted[:, mask]
                    )
                corrected[:, blank] = values[:, blank]
                corrected[np.isnan(values)] = np.nan
                outputs = {"Intra-batch corrected": corrected}
                if len(np.unique(batches)) > 1:
                    aligned = corrected.copy()
                    global_center = np.nanmean(
                        corrected[:, training_qc & ~blank], axis=1
                    )
                    for batch in np.unique(batches):
                        target = (batches == batch) & ~blank
                        train = (batches == batch) & training_qc & ~blank
                        center = np.nanmean(corrected[:, train], axis=1)
                        aligned[:, target] *= (global_center / center)[:, None]
                    outputs["Inter-batch corrected"] = aligned
            return outputs

        stages_output = run_correction_validation(
            intensity_df,
            fit_and_correct,
            qc_mask=qc,
            fold_ids=fold_ids,
            blank_mask=blank,
            plan=plan,
            diagnostics=execution,
        )
        self.diagnostics["fit_diagnostics"] = fit_diagnostics
        self._record_validation(
            intensity_df, stages_output, execution, fold_ids, plan
        )
        self.diagnostics["invalid_baseline_predictions"] = {}
        full, oof = stages_output["Intra-batch corrected"]
        for kind, result in (("full", full), ("oof", oof)):
            if result is None:
                continue
            array = result.to_numpy(dtype=float)
            invalid = (~np.isfinite(array) | (array <= 0)) & ~blank[None, :]
            self.diagnostics["invalid_baseline_predictions"][kind] = {
                "count": int(invalid.sum()),
                "nonpositive_count": int(
                    ((array <= 0) & ~blank[None, :]).sum()
                ),
                "nonfinite_count": int(
                    (~np.isfinite(array) & ~blank[None, :]).sum()
                ),
            }
        return stages_output

    def _record_validation(self, frame, outputs, execution, fold_ids, plan):
        """Expose the common executor records without interpreting folds."""
        folds = plan.fold_ids if plan is not None else fold_ids
        if folds is None:
            folds = np.full(frame.shape[1], -1, dtype=int)
        self.diagnostics["fold_assignments"] = np.asarray(folds).tolist()
        self.diagnostics["validation"] = {
            "source": "external_fold_plan",
            "fold_ids": self.diagnostics["fold_assignments"],
            "folds": execution.get("folds", []),
            "oof_status": execution["oof_status"],
        }

    def _fit_batch_baseline(
        self,
        frame,
        training_qc,
        orders,
        blank,
        implementation,
        original_qc=None,
    ):
        """Fit one explicit training set; never construct internal folds."""
        if implementation == "r":
            baseline, provenance = predict_r_regression(
                frame,
                np.zeros(frame.shape[1], dtype=int),
                orders,
                training_qc,
                blank,
                self.method,
                {
                    **self.params,
                    "_original_qc_mask": np.asarray(
                        training_qc if original_qc is None else original_qc,
                        dtype=bool,
                    ).tolist(),
                },
            )
            if "package" not in self.provenance:
                self.provenance.update(provenance)
            return baseline.to_numpy(dtype=float), provenance
        if self.method in ("LOESS", "LOWESS", "QC-RLSC"):
            return fit_loess_gcv_batch(
                frame.to_numpy(dtype=float),
                training_qc,
                orders,
                degree=int(self.params.get("loess_degree", 2)),
                span=float(self.params.get("loess_span", 0.75)),
                span_selection=str(
                    self.params.get("rlsc_span_selection", "gcv")
                ),
                span_range=tuple(
                    self.params.get("rlsc_span_range", (0.05, 0.95))
                ),
                tolerance=float(
                    self.params.get(
                        "rlsc_gcv_tolerance", np.finfo(float).eps ** 0.25
                    )
                ),
                min_training_qc=self.min_training_qc,
            )
        backend = self._forest_backend()
        matrix = frame.to_numpy(dtype=float)
        if self.method in ("RF", "RANDOM FOREST", "QC-RFSC"):
            valid = training_qc[None, :] & np.isfinite(matrix) & (matrix > 0)
            eligible = [
                mask.sum() >= self.min_training_qc
                and np.unique(orders[mask]).size >= self.min_training_qc
                for mask in valid
            ]
            generators = reserve_forest_rngs(
                self._rfsc_model_seed(),
                int(self.params.get("rf_n_tree", 500)),
                eligible,
            )
            with joblib_execution_context(backend):
                result = Parallel(
                    n_jobs=feature_worker_count(
                        int(self.params.get("n_jobs", -1)),
                        len(matrix),
                    ),
                    batch_size=self.params.get("regression_batch_size", "auto"),
                )(
                    delayed(self._fit_feature_baseline)(
                        row,
                        training_qc,
                        orders,
                        rf_random_state=rng,
                        rf_n_jobs=1,
                    )
                    for row, rng in zip(matrix, generators)
                )
            return np.asarray(result), {
                "implementation": "python",
                "training_qc_positions": np.flatnonzero(training_qc).tolist(),
                "rng_contract": self._rfsc_rng_contract(
                    "each Full/fold Batch fit", "python"
                ),
            }
        with joblib_execution_context(backend):
            result = Parallel(
                n_jobs=self.params.get("n_jobs", -1),
                batch_size=self.params.get("regression_batch_size", "auto"),
            )(
                delayed(self._fit_feature_baseline)(row, training_qc, orders)
                for row in matrix
            )
        return np.asarray(result), {
            "implementation": "python",
            "training_qc_positions": np.flatnonzero(training_qc).tolist(),
        }

    def _forest_backend(self):
        backend = str(self.params.get("regression_backend", "loky")).lower()
        if backend not in {"loky", "threading"}:
            raise ValueError("regression_backend must be loky or threading.")
        return backend

    def _fit_feature_baseline(
        self,
        raw_values,
        training_qc,
        orders,
        *,
        rf_random_state=None,
        rf_n_jobs: int = 1,
    ):
        valid = training_qc & np.isfinite(raw_values) & (raw_values > 0)
        if (
            valid.sum() < self.min_training_qc
            or np.unique(orders[valid]).size < self.min_training_qc
        ):
            return np.full(len(raw_values), np.nan)
        if self.method in ("RF", "RANDOM FOREST", "QC-RFSC"):
            model = self._build_correction_pipeline(
                rf_random_state=rf_random_state,
                rf_n_jobs=rf_n_jobs,
            )
        else:
            # Keep the ordinary regression hook narrow: callers and tests may
            # replace it with a zero-argument factory, while RFSC alone needs
            # the explicit shared RNG and tree parallelism controls.
            model = self._build_correction_pipeline()
        model.fit(orders[valid, None], raw_values[valid])
        output = np.full(len(raw_values), np.nan)
        # Source adapters require a domain bracketed by effective training
        # QCs. A feature missing a boundary QC does not acquire permission to
        # extrapolate merely because another feature has that observation.
        within = (orders >= orders[valid].min()) & (
            orders <= orders[valid].max()
        )
        output[within] = model.predict(orders[within, None])
        return output
