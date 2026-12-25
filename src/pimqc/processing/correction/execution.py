"""Shared execution and failure boundaries for correction validation.

Algorithms own fitting and prediction only.  This module owns timing and
fold failures; it never invents a split or substitutes Full predictions for
unavailable held-out predictions.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any, Callable

import numpy as np
import pandas as pd

from .qc_validation import QC_SUPPORT_POLICY, QCSupportPolicy


@dataclass(frozen=True)
class CorrectionFitContext:
    """One explicit training/query contract, independent of the backend."""

    fold_id: int | None
    training_qc: np.ndarray
    held_out: np.ndarray
    training_samples: np.ndarray

    @property
    def is_full(self) -> bool:
        """Return whether all eligible QCs belong to the training set."""
        return self.fold_id is None


def _readonly(values, dtype=None):
    result = np.array(values, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class CorrectionFoldPlan:
    """An explicit plan. Constructing it never draws a random split."""

    qc_mask: np.ndarray
    blank_mask: np.ndarray
    fold_ids: np.ndarray
    sample_ids: tuple
    full_support_mask: np.ndarray | None = None
    oof_support_mask: np.ndarray | None = None
    support_policy: QCSupportPolicy = QC_SUPPORT_POLICY

    @classmethod
    def from_arrays(
        cls,
        qc_mask,
        fold_ids=None,
        blank_mask=None,
        sample_ids=None,
        full_support_mask=None,
        oof_support_mask=None,
        support_policy=QC_SUPPORT_POLICY,
    ):
        """Validate aligned sample identities and copy masks into read-only
        arrays.
        """
        qc = np.asarray(qc_mask)
        if qc.ndim != 1 or qc.dtype.kind != "b":
            raise ValueError("QC mask must be a one-dimensional boolean array.")
        blank = (
            np.zeros(qc.size, dtype=bool)
            if blank_mask is None
            else np.asarray(blank_mask)
        )
        folds = (
            np.full(qc.size, -1, dtype=int)
            if fold_ids is None
            else np.asarray(fold_ids)
        )
        if (
            blank.shape != qc.shape
            or blank.dtype.kind != "b"
            or folds.shape != qc.shape
            or folds.dtype.kind not in "iu"
        ):
            raise ValueError("QC, Blank and integer folds must align.")
        if (qc & blank).any() or ((folds >= 0) & ~qc).any():
            raise ValueError("Only non-Blank QC may be held out.")
        ids = tuple(range(qc.size) if sample_ids is None else sample_ids)
        if len(ids) != qc.size or len(set(ids)) != qc.size:
            raise ValueError("Fold plan requires unique aligned sample IDs.")
        supports = []
        for support in (full_support_mask, oof_support_mask):
            if support is not None:
                support = np.asarray(support)
                if (
                    support.ndim != 2
                    or support.shape[1] != qc.size
                    or support.dtype.kind != "b"
                ):
                    raise ValueError("Support must be feature-by-sample bool.")
                support = _readonly(support)
            supports.append(support)
        if not isinstance(support_policy, QCSupportPolicy):
            raise TypeError("support_policy must be a QCSupportPolicy.")
        return cls(
            _readonly(qc),
            _readonly(blank),
            _readonly(folds),
            ids,
            *supports,
            support_policy,
        )

    @property
    def enabled(self):
        """Return whether the plan assigns any QC sample to a held-out fold."""
        return bool(np.any(self.fold_ids >= 0))

    def context(self, fold_id=None):
        """Build training and held-out masks for the Full fit or the requested
        fold.
        """
        held = (
            np.zeros(self.qc_mask.size, dtype=bool)
            if fold_id is None
            else self.fold_ids == fold_id
        )
        return CorrectionFitContext(
            fold_id,
            _readonly(self.qc_mask & ~held),
            _readonly(held),
            _readonly(~self.blank_mask & ~held),
        )

    def subset(self, columns):
        """Transport a plan through an adapter's explicit column selection."""
        indices = np.arange(len(self.sample_ids))[columns]
        return self.from_arrays(
            self.qc_mask[indices],
            self.fold_ids[indices],
            self.blank_mask[indices],
            [self.sample_ids[i] for i in indices],
            None
            if self.full_support_mask is None
            else self.full_support_mask[:, indices],
            None
            if self.oof_support_mask is None
            else self.oof_support_mask[:, indices],
            support_policy=self.support_policy,
        )


def run_correction_validation(
    frame,
    fit_predict,
    *,
    qc_mask=None,
    fold_ids=None,
    blank_mask=None,
    plan=None,
    diagnostics=None,
    full_output=None,
    validation_kind="held_out_prediction",
    support_policy=QC_SUPPORT_POLICY,
):
    """Run one Full fit and a shared plan; callbacks only fit and predict.

    The callback receives a context and returns stage -> complete corrected
    matrix. This runner owns fold iteration, restored NA/Blank values, held-
    out assembly, support, timing and failures. Model-specific preprocessing
    must obey the training context. ``None`` never enables implicit OOF.
    """
    deferred_folds = fold_ids if plan is None else None
    if plan is None:
        plan = CorrectionFoldPlan.from_arrays(
            qc_mask,
            None,
            blank_mask,
            frame.columns,
            support_policy=support_policy,
        )
    if len(plan.sample_ids) != frame.shape[1]:
        raise ValueError("Correction plan does not align with sample columns.")
    for support in (plan.full_support_mask, plan.oof_support_mask):
        if support is not None and support.shape != frame.shape:
            raise ValueError("Correction support does not align with features.")
    execution = {} if diagnostics is None else diagnostics
    execution["qc_support_policy"] = plan.support_policy.as_dict()
    execution["metric_support_scope"] = "feature_batch_pooled_held_out"
    raw = frame.to_numpy(dtype=float)
    missing = ~np.isfinite(raw)

    def restore(outputs, *, full):
        if not isinstance(outputs, dict) or not outputs:
            raise ValueError("fit_predict must return named stage matrices.")
        restored = {}
        for stage, output in outputs.items():
            if isinstance(output, pd.DataFrame):
                if not output.index.equals(
                    frame.index
                ) or not output.columns.equals(frame.columns):
                    raise ValueError("Prediction IDs/order differ from input.")
            values = np.array(output, dtype=float, copy=True)
            if values.shape != raw.shape:
                raise ValueError("Prediction must retain all target positions.")
            if full and plan.full_support_mask is not None:
                values[~plan.full_support_mask] = raw[~plan.full_support_mask]
            values[missing] = raw[missing]
            values[:, plan.blank_mask] = raw[:, plan.blank_mask]
            result = pd.DataFrame(
                values, index=frame.index, columns=frame.columns
            )
            result.attrs.update(frame.attrs)
            restored[stage] = result
        return restored

    if full_output is None:
        full = run_full_fit(
            lambda: restore(fit_predict(plan.context()), full=True),
            execution,
        )
    else:
        full = restore(full_output, full=True)
        execution.setdefault("full_status", "ok")
    if deferred_folds is not None:
        try:
            plan = CorrectionFoldPlan.from_arrays(
                qc_mask,
                deferred_folds,
                blank_mask,
                frame.columns,
                support_policy=support_policy,
            )
        except Exception as exc:
            execution.update(
                oof_status="failed",
                oof_seconds=0.0,
                folds=[],
                oof_error=f"{type(exc).__name__}: {exc}",
            )
            return {stage: (value, None) for stage, value in full.items()}
    execution["validation_kind"] = validation_kind
    execution["fold_assignments"] = plan.fold_ids.tolist()
    if not plan.enabled:
        execution.update(oof_status="unavailable", oof_seconds=0.0, folds=[])
        return {stage: (value, None) for stage, value in full.items()}
    oof = {stage: value.copy(deep=True) for stage, value in full.items()}
    for value in oof.values():
        value.iloc[:, plan.qc_mask] = np.nan
        if plan.oof_support_mask is not None:
            # Keep input-unsupported feature-Batch QC cells as raw
            # passthroughs even before fold predictions are assembled.  This
            # also covers a fold-local failure, while the support mask keeps
            # those cells out of all OOF metrics.
            unsupported_qc = (~plan.oof_support_mask) & plan.qc_mask[None, :]
            value.iloc[:, :] = np.where(unsupported_qc, raw, value.to_numpy())

    def predict(fold):
        result = restore(fit_predict(plan.context(fold)), full=False)
        if result.keys() != full.keys():
            raise ValueError("Full and OOF stage names differ.")
        return result

    def accept(fold, result):
        held = plan.fold_ids == fold
        for stage, value in result.items():
            prediction = value.to_numpy(dtype=float)[:, held].copy()
            raw_held = raw[:, held]
            if plan.oof_support_mask is not None:
                supported = plan.oof_support_mask[:, held]
                # Input-unsupported feature-Batch cells are explicit
                # passthroughs in both Full and OOF outputs.  They remain
                # excluded from OOF coverage by ``observed`` below, but do
                # not become artificial missing values in the assembled
                # matrix.  A supported cell with a failed prediction still
                # remains NaN, preserving the distinction between input
                # ineligibility and fold-local model failure.
                prediction[~supported] = raw_held[~supported]
            else:
                supported = np.ones_like(prediction, dtype=bool)
            observed = np.isfinite(raw_held) & (raw_held > 0) & supported
            prediction[~observed & supported] = np.nan
            oof[stage].iloc[:, held] = prediction

    execute_oof_folds(
        plan.fold_ids,
        predict,
        accept_fold=accept,
        record_factory=lambda fold: {
            "train_qc_ids": [
                str(plan.sample_ids[i])
                for i in np.flatnonzero(plan.context(fold).training_qc)
            ],
            "held_out_ids": [
                str(plan.sample_ids[i])
                for i in np.flatnonzero(plan.fold_ids == fold)
            ],
        },
        diagnostics=execution,
    )
    return {stage: (value, oof[stage]) for stage, value in full.items()}


def run_full_fit(fit: Callable[[], Any], diagnostics: dict) -> Any:
    """Run Full once, retaining a distinct status and propagating fit errors."""
    started = perf_counter()
    try:
        value = fit()
    except Exception as exc:
        diagnostics.update(
            full_status="failed", full_error=f"{type(exc).__name__}: {exc}"
        )
        raise
    else:
        diagnostics["full_status"] = "ok"
        return value
    finally:
        diagnostics["full_seconds"] = perf_counter() - started


def execute_oof_folds(
    fold_ids,
    predict_fold: Callable[[int], Any],
    *,
    accept_fold: Callable[[int, Any], None] | None = None,
    record_factory: Callable[[int], dict] | None = None,
    diagnostics: dict | None = None,
) -> list[dict]:
    """Execute explicit folds independently without invalidating Full output.

    The caller initializes an OOF result with missing QC predictions and commits
    successful fold predictions through ``accept_fold``.  Ordinary exceptions
    become failed-fold records; interrupts and process termination propagate.
    """
    diagnostics = {} if diagnostics is None else diagnostics
    started = perf_counter()
    records = []
    try:
        folds = np.asarray(fold_ids)
        if folds.ndim != 1 or folds.dtype.kind not in "iu":
            raise ValueError(
                "OOF requires a one-dimensional integer fold vector."
            )
        for fold in np.unique(folds[folds >= 0]):
            fold = int(fold)
            record = {"fold_id": fold}
            fold_started = perf_counter()
            try:
                if record_factory is not None:
                    record.update(record_factory(fold))
                value = predict_fold(fold)
                if accept_fold is not None:
                    accept_fold(fold, value)
                record.setdefault("status", "ok")
            except Exception as exc:
                record.update(
                    status="failed", reason=f"{type(exc).__name__}: {exc}"
                )
            finally:
                record["seconds"] = perf_counter() - fold_started
                records.append(record)
    except Exception as exc:
        diagnostics["oof_error"] = f"{type(exc).__name__}: {exc}"
        diagnostics["oof_status"] = "failed"
    else:
        failed = sum(record["status"] == "failed" for record in records)
        diagnostics["oof_status"] = (
            "unavailable"
            if not records
            else "failed"
            if failed == len(records)
            else "partial"
            if failed
            else "ok"
        )
    finally:
        diagnostics["oof_seconds"] = perf_counter() - started
        diagnostics["folds"] = records
    return records


def run_oof_validation(
    validate: Callable[[], Any], diagnostics: dict, fallback=None
) -> Any:
    """Protect an already completed Full result from OOF setup/summary
    errors.
    """
    started = perf_counter()
    try:
        result = validate()
        diagnostics.setdefault("oof_status", "ok")
        return result
    except Exception as exc:
        diagnostics.update(
            oof_status="failed", oof_error=f"{type(exc).__name__}: {exc}"
        )
        return fallback
    finally:
        diagnostics["oof_seconds"] = perf_counter() - started
