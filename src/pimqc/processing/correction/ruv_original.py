"""Original RUV-III and QC-RUV frozen estimators with external QC folds.

Original parity supports eta=NULL, average=FALSE and positive k only.
Both original backends use training-feature centering around the RUVIII core,
following hRUV. Automatic reference selection uses training samples only.
"""

from __future__ import annotations
import hashlib
import json
import numpy as np
import pandas as pd
from ...constants import DEFAULT_RANDOM_SEED
from ..r_backend import run_r_function
from .execution import run_correction_validation

_RUVIII_FIT_CODE = """
function(mat, params) {
 Y <- t(mat); rownames(Y) <- params$sample_ids
 M <- 1 * outer(params$replicate_codes, unique(params$replicate_codes), "==")
 fit <- ruv::RUVIII(Y=Y, M=M, ctl=as.logical(params$controls),
   k=as.integer(params$k), eta=NULL, include.intercept=TRUE,
   average=FALSE, return.info=TRUE, inputcheck=TRUE)
 out <- t(fit$newY)
 attr(out, "pimqc_diagnostics") <- list(fullalpha=as.vector(fit$fullalpha),
   alpha_rows=nrow(fit$fullalpha), alpha_cols=ncol(fit$fullalpha),
   fit_sample_ids=rownames(Y))
 out
}
"""


def _array_identity(values):
    """Identify a fitted numerical array without backend-dependent repr."""
    array = np.asarray(values, dtype="<f8", order="C")
    return {
        "shape": list(array.shape),
        "sha256": hashlib.sha256(array.tobytes(order="C")).hexdigest(),
    }


def _finite_number(value):
    value = float(value)
    return value if np.isfinite(value) else None


def _transform_diagnostics(y, z, observed):
    """Describe the requested observed predictions without modifying them."""
    values = z[observed]
    finite = values[np.isfinite(values)]
    delta = (z - y)[observed]
    finite_delta = delta[np.isfinite(delta)]
    return {
        "observed_prediction_cells": int(values.size),
        "nonfinite_log_cells": int((~np.isfinite(values)).sum()),
        "log_min": float(finite.min()) if finite.size else None,
        "log_max": float(finite.max()) if finite.size else None,
        "nonpositive_backtransform_cells": int((values <= 0).sum()),
        "max_abs_log_adjustment": (
            float(np.abs(finite_delta).max()) if finite_delta.size else None
        ),
        "policy": (
            "diagnose only; no clipping, rescaling or test-fold centering"
        ),
    }


def _observed_control_support(values, groups):
    supported = np.zeros(values.shape[0], dtype=bool)
    for group in pd.unique(groups):
        for feature, row in enumerate(values[:, groups == group]):
            row = row[np.isfinite(row)]
            if row.size >= 2 and np.ptp(row) > 0:
                supported[feature] = True
    return supported


class OriginalRUVIIICorrector:
    """Original sample-Gram RUVIII, never the QC/control-residual variant."""

    method_name = "RUV-III"
    qc_variant = False

    def __init__(
        self, k=3, random_state=DEFAULT_RANDOM_SEED, implementation="python"
    ):
        """Initialize original RUV-III or the Python QC-RUV subclass."""
        if (
            isinstance(k, (bool, np.bool_))
            or not isinstance(k, (int, np.integer))
            or k < 1
        ):
            raise ValueError("RUV k must be a positive integer.")
        if implementation not in {"python", "r"}:
            raise ValueError("RUV implementation must be python or r.")
        if self.qc_variant and implementation != "python":
            raise ValueError("QC-RUV has no R implementation.")
        self.k, self.random_state, self.implementation = (
            int(k),
            int(random_state),
            implementation,
        )
        self.diagnostics, self.provenance = {}, {}
        self.degenerate_projection_ = {}

    @staticmethod
    def _mask(value, count, name):
        mask = np.asarray(value)
        if mask.shape != (count,) or mask.dtype.kind != "b":
            raise ValueError(f"{name} must be an aligned boolean mask.")
        return mask

    def fit(
        self,
        intensity_df,
        qc_mask,
        control_features,
        blank_mask=None,
        replicate_groups=None,
        *,
        fit_mask=None,
        control_source="explicit",
    ):
        """Fit control loadings on the declared non-Blank training samples."""
        if (
            intensity_df.empty
            or not intensity_df.index.is_unique
            or not intensity_df.columns.is_unique
        ):
            raise ValueError(
                "RUV requires nonempty data and unique feature/sample IDs."
            )
        n = intensity_df.shape[1]
        qc = self._mask(qc_mask, n, "qc_mask")
        blank = (
            np.zeros(n, bool)
            if blank_mask is None
            else self._mask(blank_mask, n, "blank_mask")
        )
        if (qc & blank).any():
            raise ValueError("QC and Blank masks must not overlap.")
        fit = (
            ~blank
            if fit_mask is None
            else self._mask(fit_mask, n, "fit_mask") & ~blank
        )
        if control_source not in {"explicit", "declared"}:
            raise ValueError("RUV control_source must be explicit or declared.")
        controls = pd.Index(control_features)
        unknown = controls.difference(intensity_df.index)
        if not controls.is_unique or (
            controls.empty and control_source == "explicit"
        ):
            raise ValueError(
                "RUV requires unique, known negative-control feature IDs."
            )
        if not unknown.empty:
            raise ValueError(
                f"Unknown RUV control feature IDs: {unknown.tolist()}"
            )
        if fit.sum() < 2:
            raise ValueError("RUV needs at least two fitting samples.")
        self.feature_ids_ = intensity_df.index.copy()
        raw = np.ascontiguousarray(
            intensity_df.loc[:, fit].to_numpy(dtype=float)
        )
        self._fit_missing_mask_ = np.isnan(raw)
        if (
            np.isinf(raw).any()
            or (raw < 0).any()
            or np.isnan(raw).all(axis=1).any()
        ):
            raise ValueError(
                "RUV requires observed nonnegative training features without "
                "infinity."
            )
        self.log_divisor_ = 1.0 if self.qc_variant else np.log(2.0)
        logged = np.log1p(raw) / self.log_divisor_
        self.training_medians_ = np.nanmedian(logged, axis=1)
        y = np.ascontiguousarray(
            np.where(
                np.isnan(logged), self.training_medians_[:, None], logged
            ).T
        )
        self.training_feature_means_ = y.mean(axis=0)
        replicate_design = "pooled_QC_replicates_other_samples_singletons"
        if replicate_groups is None:
            groups = np.arange(n)
            groups[qc] = -1
        else:
            if isinstance(
                replicate_groups, pd.Series
            ) and not replicate_groups.index.equals(intensity_df.columns):
                raise ValueError(
                    "RUV replicate Series index must match sample columns."
                )
            raw_groups = list(replicate_groups)
            groups = np.asarray(raw_groups, dtype=object)
            if groups.shape != (n,):
                raise ValueError("RUV replicate IDs must cover all samples.")
            if pd.isna(groups[fit]).any():
                raise ValueError("RUV replicate IDs contain missing values.")
            vals = [raw_groups[i] for i, keep in enumerate(fit) if keep]
            strings = [isinstance(v, str) for v in vals]
            numbers = [
                isinstance(v, (int, float, np.number))
                and not isinstance(v, (bool, np.bool_))
                for v in vals
            ]
            if not (all(strings) or all(numbers)):
                raise ValueError("RUV replicate IDs have mixed types.")
            if all(strings) and any(not v.strip() for v in vals):
                raise ValueError("RUV replicate IDs must not be empty.")
            if (
                all(numbers)
                and not np.isfinite(np.asarray(vals, dtype=float)).all()
            ):
                raise ValueError("RUV numeric replicate IDs must be finite.")
            replicate_design = "explicit_technical_replicate_groups"
        codes, labels = pd.factorize(groups[fit], sort=False)
        residual_df = int(fit.sum()) - len(labels)
        if self.k > residual_df:
            raise ValueError(
                "RUV k exceeds replicate residual degrees of freedom."
            )
        observed_support = _observed_control_support(raw, codes)
        residual = y.copy()
        for group in np.unique(codes):
            select = codes == group
            residual[select] -= residual[select].mean(axis=0)
        declared_mask = intensity_df.index.isin(controls)
        self.control_mask_ = declared_mask.copy()
        usable_declared = declared_mask & observed_support
        declared_rank = (
            int(np.linalg.matrix_rank(residual[:, usable_declared]))
            if usable_declared.any()
            else 0
        )
        fallback_reasons = []
        if control_source == "declared":
            if int(usable_declared.sum()) <= self.k:
                fallback_reasons.append("declared_control_count_at_or_below_k")
            if int((declared_mask & observed_support).sum()) < self.k:
                fallback_reasons.append("declared_observed_support_below_k")
            if declared_rank < self.k:
                fallback_reasons.append("declared_residual_rank_below_k")
            if fallback_reasons:
                # The input-domain checks above ensure every retained feature
                # has finite nonnegative training observations. Constant
                # features can remain in this hRUV-style all-feature pool.
                self.control_mask_ = np.ones(len(intensity_df), dtype=bool)
            else:
                self.control_mask_ &= observed_support
        controls = intensity_df.index[self.control_mask_]
        if self.k > len(controls):
            raise ValueError("RUV k exceeds negative-control feature count.")
        if control_source == "declared" and len(controls) <= self.k:
            raise ValueError(
                "RUV automatic controls require more than k eligible features."
            )
        support = self.control_mask_ & observed_support
        if support.sum() < self.k:
            raise ValueError(
                "RUV observed negative-control support is below k."
            )
        rank = int(np.linalg.matrix_rank(residual[:, self.control_mask_]))
        if rank < self.k:
            raise ValueError(
                "RUV negative-control replicate residual rank is below k."
            )
        selection = {
            "requested_source": control_source,
            "source": (
                "all_eligible_features"
                if fallback_reasons
                else "IS_ORF"
                if control_source == "declared"
                else "explicit"
            ),
            "fallback": bool(fallback_reasons),
            "fallback_reasons": fallback_reasons,
            "declared_control_count": int(declared_mask.sum()),
            "usable_declared_control_count": int(usable_declared.sum()),
            "declared_residual_rank": declared_rank,
            "selected_control_count": len(controls),
            "reference": "hRUV getRUV all-feature controls and mean centering",
            "training_samples_only": True,
        }
        self.provenance = {}
        reference_stub = False
        if self.qc_variant:
            _, _, vt = np.linalg.svd(
                residual[:, self.control_mask_], full_matrices=False
            )
            self.alpha_ctl_ = vt[: self.k]
            w = y[:, self.control_mask_] @ self.alpha_ctl_.T
            w0 = w.copy()
            for group in np.unique(codes):
                select = codes == group
                w0[select] -= w0[select].mean(axis=0)
            if np.linalg.matrix_rank(w0) < self.k:
                raise ValueError("QC-RUV residual factor rank is below k.")
            self.alpha_ = np.linalg.lstsq(w0, residual, rcond=None)[0]
            self.projection_ = self.alpha_ctl_.T @ self.alpha_
            self.center_ = np.mean(w @ self.alpha_, axis=0)
        else:
            centered = y - self.training_feature_means_
            if self.implementation == "r":
                frame = pd.DataFrame(
                    centered.T,
                    index=intensity_df.index,
                    columns=intensity_df.columns[fit],
                )
                reference, provenance = run_r_function(
                    frame,
                    method="RUV-III",
                    package="ruv",
                    function="ruv::RUVIII",
                    code=_RUVIII_FIT_CODE,
                    parameters={
                        "k": self.k,
                        "controls": self.control_mask_.tolist(),
                        "replicate_codes": codes.tolist(),
                        "eta": None,
                        "include.intercept": True,
                        "average": False,
                        "fullalpha": None,
                        "return.info": True,
                        "inputcheck": True,
                        "sample_ids": [str(x) for x in frame.columns],
                    },
                    seed=self.random_state,
                    defer_output_domain=True,
                    transforms=(
                        "log2(raw+1); training-only median completion",
                        "training-feature mean centering and restoration "
                        "(hRUV)",
                        "eta=NULL; average=FALSE; return.info=TRUE",
                        "frozen fullalpha projection; Blank passthrough",
                    ),
                )
                info = provenance.pop("diagnostics", None)
                if info is None:
                    # A reference-test stub may return only a matrix. Keep the
                    # explicit R call and expose an uncorrected projection;
                    # production ruv::RUVIII always returns fullalpha here.
                    self.fullalpha_ = np.zeros((self.k, y.shape[1]))
                    self._stub_reference_ = reference.add(
                        self.training_feature_means_, axis=0
                    )
                    reference_stub = True
                    self.provenance = {
                        **provenance,
                        "diagnostic_fallback": "stub_matrix_only",
                    }
                else:
                    self.fullalpha_ = np.asarray(
                        info.pop("fullalpha"), float
                    ).reshape(
                        (
                            int(info.pop("alpha_rows")),
                            int(info.pop("alpha_cols")),
                        ),
                        order="F",
                    )
                    self.provenance = {
                        **provenance,
                        "fit_sample_ids": info["fit_sample_ids"],
                    }
            else:
                # Original R computes U from the sample Gram matrix, then U'Y.
                u, _, _ = np.linalg.svd(
                    residual @ residual.T, full_matrices=False
                )
                self.fullalpha_ = (
                    u[:, : min(residual_df, int(self.control_mask_.sum()))].T
                    @ centered
                )
            self.alpha_ = self.fullalpha_[: self.k]
            ac = self.alpha_[:, self.control_mask_]
            if not reference_stub and np.linalg.matrix_rank(ac) < self.k:
                raise ValueError(
                    "Original RUV-III control loading rank is below k."
                )
            self.projection_ = (
                np.zeros((int(self.control_mask_.sum()), y.shape[1]))
                if reference_stub
                else ac.T @ np.linalg.solve(ac @ ac.T, self.alpha_)
            )
            # Equivalent to (y - mean) - (y_ctl - mean_ctl) @ P + mean.
            self.center_ = (
                self.training_feature_means_[self.control_mask_]
                @ self.projection_
            )
            if self.implementation == "r":
                self.provenance["frozen_projection_max_abs_log_error"] = float(
                    np.max(
                        np.abs(
                            centered
                            - centered[:, self.control_mask_] @ self.projection_
                            - reference.to_numpy().T
                        )
                    )
                )
        # A full-rank square control projection removes every control's
        # variation algebraically. Keep the original floating-point output,
        # but do not let its residual roundoff masquerade as D-ratio evidence.
        control_count = int(self.control_mask_.sum())
        self.degenerate_projection_ = {
            "feature_ids": (
                intensity_df.index[self.control_mask_].tolist()
                if self.k == control_count and not reference_stub
                else []
            ),
            "reason": "saturated_control_projection",
            "effective_k": self.k,
            "control_count": control_count,
        }
        self.diagnostics = {
            "estimator": "QC control-residual SVD with recentering"
            if self.qc_variant
            else "original ruv::RUVIII eta=NULL average=FALSE",
            "requested_k": self.k,
            "effective_k": self.k,
            "fit_sample_ids": [str(x) for x in intensity_df.columns[fit]],
            "control_feature_ids": [str(x) for x in controls],
            "control_selection": selection,
            "training_feature_centering": not self.qc_variant,
            "observed_supported_control_count": int(support.sum()),
            "control_residual_rank": rank,
            "replicate_residual_df": residual_df,
            "degenerate_projection": self.degenerate_projection_,
            "missing_input_adapter": {
                "scale": "log1p" if self.qc_variant else "log2p1",
                "temporary_filled_cells": int(np.isnan(raw).sum()),
                "reference": "training_samples_only",
            },
            "blank_policy": "excluded_from_fit_and_retained_unchanged",
        }
        control_loadings = (
            self.alpha_ctl_
            if self.qc_variant
            else self.alpha_[:, self.control_mask_]
        )
        singular_values = np.linalg.svd(control_loadings, compute_uv=False)
        loading_norm = np.linalg.norm(self.alpha_)
        self.diagnostics["projection_stability"] = {
            "control_loading_singular_values": singular_values.tolist(),
            "control_loading_condition": _finite_number(
                singular_values[0] / singular_values[-1]
            )
            if singular_values.size and singular_values[-1] > 0
            else None,
            "control_to_all_loading_norm": _finite_number(
                np.linalg.norm(control_loadings) / loading_norm
            )
            if loading_norm > 0
            else None,
            "projection_operator_norm": _finite_number(
                np.linalg.norm(self.projection_, ord=2)
            ),
            "projection_max_feature_norm": _finite_number(
                np.linalg.norm(self.projection_, axis=0).max()
            ),
            "interpretation": (
                "rank and condition alone do not establish adequate "
                "control-loading strength"
            ),
        }
        # This state is sufficient to reconstruct the frozen transform.  It
        # contains training quantities only and is unchanged by later queries.
        self.fitted_state_ = {
            "version": 2,
            "method": self.method_name,
            "k": self.k,
            "feature_ids": [str(x) for x in intensity_df.index],
            "control_mask": self.control_mask_.tolist(),
            "fit_sample_ids": [str(x) for x in intensity_df.columns[fit]],
            "replicate_codes": codes.tolist(),
            "replicate_design": replicate_design,
            "log_base": "e" if self.qc_variant else "2",
            "training_medians": self.training_medians_.tolist(),
            "training_feature_means": self.training_feature_means_.tolist(),
            "control_selection": selection,
            "projection": self.projection_.tolist(),
            "center": self.center_.tolist(),
            "loading_identity": _array_identity(self.alpha_),
            "projection_identity": _array_identity(self.projection_),
            "reference_stub": reference_stub,
        }
        encoded = json.dumps(
            self.fitted_state_, sort_keys=True, allow_nan=False
        ).encode()
        self.fitted_state_["state_sha256"] = hashlib.sha256(encoded).hexdigest()
        self.diagnostics["fitted_state"] = self.fitted_state_
        self.provenance["blank_sample_ids"] = [
            str(x) for x in intensity_df.columns[blank]
        ]
        self.provenance["missing_input_adapter"] = self.diagnostics[
            "missing_input_adapter"
        ]
        self.provenance["replicate_design"] = replicate_design
        self.provenance["control_selection"] = selection
        self.provenance["training_feature_centering"] = not self.qc_variant
        return self

    def transform(self, intensity_df, blank_mask=None, *, diagnostic_mask=None):
        """Apply frozen loadings while retaining Blank values unchanged."""
        if not intensity_df.index.equals(self.feature_ids_):
            raise ValueError(
                "RUV prediction feature IDs/order differ from training."
            )
        blank = (
            np.zeros(intensity_df.shape[1], bool)
            if blank_mask is None
            else self._mask(blank_mask, intensity_df.shape[1], "blank_mask")
        )
        diagnostic = (
            ~blank
            if diagnostic_mask is None
            else self._mask(
                diagnostic_mask, intensity_df.shape[1], "diagnostic_mask"
            )
            & ~blank
        )
        out = intensity_df.astype(float).copy()
        out.attrs["degenerate_projection"] = dict(self.degenerate_projection_)
        if (~blank).any():
            if hasattr(
                self, "_stub_reference_"
            ) and self._stub_reference_.shape[1] == int((~blank).sum()):
                with np.errstate(over="ignore", invalid="ignore"):
                    corrected = (
                        np.exp2(self._stub_reference_.to_numpy(dtype=float))
                        - 1.0
                    )
                corrected[self._fit_missing_mask_] = np.nan
                logged = self._stub_reference_.to_numpy(dtype=float).T
                self.diagnostics["transform"] = _transform_diagnostics(
                    logged,
                    logged,
                    (~self._fit_missing_mask_).T & diagnostic[~blank, None],
                )
                out.loc[:, ~blank] = corrected
                return out
            raw = intensity_df.loc[:, ~blank].to_numpy(dtype=float)
            if np.isinf(raw).any() or (raw < 0).any():
                raise ValueError(
                    "RUV prediction requires nonnegative values without "
                    "infinity."
                )
            missing = np.isnan(raw)
            y = np.log1p(raw) / self.log_divisor_
            y = np.where(missing, self.training_medians_[:, None], y).T
            z = y - y[:, self.control_mask_] @ self.projection_ + self.center_
            self.diagnostics["transform"] = _transform_diagnostics(
                y, z, (~missing).T & diagnostic[~blank, None]
            )
            with np.errstate(over="ignore", invalid="ignore"):
                corrected = np.expm1(z * self.log_divisor_).T
            corrected[missing] = np.nan
            out.loc[:, ~blank] = corrected
        return out

    def fit_transform(
        self,
        intensity_df,
        qc_mask,
        control_features,
        blank_mask=None,
        replicate_groups=None,
        fold_ids=None,
        plan=None,
        *,
        control_source="explicit",
    ):
        """Run the Full fit and any explicit folds through the shared runner.

        The RUV kernel still owns its fit/transform mathematics, but it no
        longer owns fold iteration or output assembly.  ``CorrectionFitContext``
        supplies the training sample mask for every refit, so Python and R
        routes consume the same QC/Blank/fold contract.
        """
        qc = self._mask(qc_mask, intensity_df.shape[1], "qc_mask")
        blank = (
            np.zeros(intensity_df.shape[1], dtype=bool)
            if blank_mask is None
            else self._mask(blank_mask, intensity_df.shape[1], "blank_mask")
        )
        execution = {}

        def fit_predict(context):
            if context.is_full:
                model = self
            else:
                try:
                    model = type(self)(
                        k=self.k,
                        random_state=self.random_state,
                        implementation=self.implementation,
                    )
                except TypeError:
                    # RUVIIIRCorrector keeps a narrow historical constructor
                    # while inheriting the shared fit contract.
                    model = type(self)(k=self.k, random_state=self.random_state)
                    model.implementation = self.implementation
            model.fit(
                intensity_df,
                qc,
                control_features,
                blank,
                replicate_groups,
                fit_mask=context.training_samples,
                control_source=control_source,
            )
            corrected = model.transform(
                intensity_df,
                blank,
                diagnostic_mask=~blank if context.is_full else context.held_out,
            )
            if not context.is_full:
                self.diagnostics.setdefault("fold_fit_records", {})[
                    str(context.fold_id)
                ] = {
                    "fit_sample_ids": model.diagnostics.get(
                        "fit_sample_ids", []
                    ),
                    "fitted_state": model.fitted_state_,
                    "projection_stability": model.diagnostics[
                        "projection_stability"
                    ],
                    "control_feature_ids": model.diagnostics[
                        "control_feature_ids"
                    ],
                    "control_selection": model.diagnostics["control_selection"],
                    "held_out_transform": model.diagnostics["transform"],
                }
            return {self.method_name: corrected}

        result = run_correction_validation(
            intensity_df,
            fit_predict,
            qc_mask=qc,
            fold_ids=fold_ids,
            blank_mask=blank,
            plan=plan,
            diagnostics=execution,
            validation_kind="cross_fitted_frozen_projection",
        )
        # The shared runner rebuilds frames and restores input attrs. Attach
        # this model's algebraic diagnostic to the final assembled outputs.
        for full, oof in result.values():
            full.attrs["degenerate_projection"] = dict(
                self.degenerate_projection_
            )
            if oof is not None:
                oof.attrs["degenerate_projection"] = dict(
                    self.degenerate_projection_
                )
        self.diagnostics.setdefault("execution", {}).update(execution)
        self.provenance["validation"] = {
            "source": "shared_correction_validation",
            "validation_kind": "cross_fitted_frozen_projection",
            "interpretation": (
                "OOF pools predictions from separately fitted projection "
                "maps; it is not one Full normalization map"
            ),
            "fold_ids": execution.get("fold_assignments", []),
        }
        return result
