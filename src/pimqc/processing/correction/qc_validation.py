"""Assign deterministic held-out QC folds within acquisition batches.

Shared fold construction keeps correction candidates comparable while leaving
the fitting and prediction of excluded QC samples to each method's adapter.
"""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold


@dataclass(frozen=True)
class QCSupportPolicy:
    """Fixed observation requirements shared by all correction candidates.

    Training support is measured before any temporary completion. Metric
    support is measured per feature and Batch after held-out predictions have
    been assembled; an individual fold need not contain three test QCs.
    """

    min_qc_for_correction: int = 4
    min_qc_for_oof: int = 5
    min_distinct_orders: int = 4
    min_qc_for_metric: int = 3
    min_subject_for_d_ratio: int = 3

    def __post_init__(self) -> None:
        """Validate the configurable common fitting and validation gates."""
        values = {
            "min_qc_for_correction": self.min_qc_for_correction,
            "min_qc_for_oof": self.min_qc_for_oof,
            "min_distinct_orders": self.min_distinct_orders,
            "min_qc_for_metric": self.min_qc_for_metric,
            "min_subject_for_d_ratio": self.min_subject_for_d_ratio,
        }
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 1
            for value in values.values()
        ):
            raise ValueError("QC support thresholds must be positive integers.")
        if self.min_qc_for_oof < self.min_qc_for_correction:
            raise ValueError(
                "min_qc_for_oof must be at least min_qc_for_correction."
            )
        if self.min_qc_for_correction < self.min_qc_for_metric:
            raise ValueError(
                "min_qc_for_correction must be at least min_qc_for_metric."
            )
        if self.min_distinct_orders > self.min_qc_for_correction:
            raise ValueError(
                "min_distinct_orders cannot exceed min_qc_for_correction."
            )

    def as_dict(self) -> dict[str, int]:
        """Return a detached, serializable copy for audit metadata."""
        return asdict(self)


QC_SUPPORT_POLICY = QCSupportPolicy()


def resolve_correction_qc_options(
    config: dict,
    minimum_batch_qcs: int | None,
) -> tuple[QCSupportPolicy, dict[str, int]]:
    """Resolve shared QC support and estimator options for a validated
    correction section.
    """
    python_auto = (
        config["implementation"] == "python"
        and config["base_est"].upper() == "AUTO"
    )
    full_min = config["min_qc_for_correction"]
    if full_min is None:
        full_min = 3 if python_auto and minimum_batch_qcs == 3 else 4
        full_min = max(full_min, config["min_distinct_orders"] or 0)
    sparse = python_auto and minimum_batch_qcs == 3 and full_min == 3
    svr_min = config["svr_min_qc"] or (3 if sparse else 4)

    # Pooled statTarget-global forests retain the reference node size. Batch
    # forests must be able to split a three-observation training block.
    batch_rf = config["rfsc_mode"] == "batch"
    rf_split = config["rf_min_samples_split"]
    rf_sparse_ok = not batch_rf or (
        config["rf_min_samples_leaf"] == 1 and (rf_split or 2) <= 3
    )
    rf_min = config["rfsc_min_qc"] or (3 if sparse and rf_sparse_ok else 4)
    serrf_split = config["serrf_min_samples_split"]
    serrf_min = config["serrf_min_qc"] or (
        3 if sparse and (serrf_split or 2) <= 3 else 4
    )
    required_orders = config["min_distinct_orders"]
    if required_orders is None:
        required_orders = min(QC_SUPPORT_POLICY.min_distinct_orders, full_min)
    if config["base_est"] in {"MetaNorm-rGAM", "MetaNorm-tGAM"}:
        # MetaNorm's batchwise basis dimension cannot exceed n_QC - 3.
        full_min = max(4, full_min)
        required_orders = max(4, required_orders)
    policy = QCSupportPolicy(
        min_qc_for_correction=full_min,
        min_qc_for_oof=max(config["min_qc_for_oof"], full_min + 1),
        min_distinct_orders=required_orders,
    )
    options = {
        "min_qc_for_correction": policy.min_qc_for_correction,
        "svr_min_qc": svr_min,
        "rfsc_min_qc": rf_min,
        "serrf_min_qc": serrf_min,
        "rf_min_samples_split": rf_split
        or (2 if python_auto and batch_rf and rf_min == 3 else 6),
        "serrf_min_samples_split": serrf_split
        or (2 if python_auto and serrf_min == 3 else 5),
    }
    return policy, options


def _resolve_support_policy(
    support_policy: QCSupportPolicy,
    *,
    min_qc_for_correction: int | None = None,
    min_qc_for_oof: int | None = None,
    min_distinct_orders: int | None = None,
) -> QCSupportPolicy:
    """Apply explicit threshold overrides to a validated base policy."""
    if not isinstance(support_policy, QCSupportPolicy):
        raise TypeError("support_policy must be a QCSupportPolicy.")
    return QCSupportPolicy(
        min_qc_for_correction=(
            support_policy.min_qc_for_correction
            if min_qc_for_correction is None
            else min_qc_for_correction
        ),
        min_qc_for_oof=(
            support_policy.min_qc_for_oof
            if min_qc_for_oof is None
            else min_qc_for_oof
        ),
        min_distinct_orders=(
            support_policy.min_distinct_orders
            if min_distinct_orders is None
            else min_distinct_orders
        ),
        min_qc_for_metric=support_policy.min_qc_for_metric,
        min_subject_for_d_ratio=support_policy.min_subject_for_d_ratio,
    )


def _batch_vector(batches, size: int) -> np.ndarray:
    """An absent Batch field denotes one acquisition batch."""
    result = (
        np.repeat("__single_batch__", size)
        if batches is None
        else np.asarray(batches, dtype=object)
    )
    if result.shape != (size,):
        raise ValueError("Batch labels must align with sample columns.")
    if pd.isna(result).any():
        raise ValueError("Batch labels must not contain missing values.")
    return result


def build_fold_manifest(
    sample_ids: np.ndarray | pd.Index | list[object],
    batches: np.ndarray,
    qc_mask: np.ndarray,
    order_array: np.ndarray,
    fold_ids: np.ndarray,
) -> pd.DataFrame:
    """Build a portable sample-level fold manifest for Python and R adapters.

    The manifest is deliberately keyed by the stable sample identifier rather
    than by an engine-specific column position.  It can be written by the
    comparison notebook and supplied back to either backend as ``fold_ids``;
    ``-1`` denotes non-QC observations or reserved training anchors.
    """
    ids = np.asarray(sample_ids, dtype=object)
    batches = np.asarray(batches, dtype=object)
    qc = np.asarray(qc_mask, dtype=bool)
    orders = np.asarray(order_array, dtype=float)
    folds = np.asarray(fold_ids)
    n = ids.size
    if any(arr.shape != (n,) for arr in (batches, qc, orders, folds)):
        raise ValueError("Fold manifest fields must have the same length.")
    if folds.dtype.kind not in "iu":
        raise ValueError("fold_ids must be an integer vector.")
    if pd.Index(ids).has_duplicates:
        raise ValueError("sample_ids must be unique for a fold manifest.")
    if not np.isfinite(orders).all():
        raise ValueError("order_array must contain finite values.")
    if np.any((folds >= 0) & ~qc):
        raise ValueError("Only QC observations may have nonnegative folds.")
    return pd.DataFrame(
        {
            "sample_id": ids.astype(str),
            "batch": batches.astype(str),
            "inject_order": orders,
            "is_qc": qc,
            "fold_id": folds.astype(int),
        }
    )


def validate_fold_manifest(
    manifest: pd.DataFrame,
    sample_ids: np.ndarray | pd.Index | list[object],
    batches: np.ndarray,
    qc_mask: np.ndarray,
    order_array: np.ndarray,
) -> np.ndarray:
    """Validate and align a persisted fold manifest to current columns."""
    required = {"sample_id", "batch", "inject_order", "is_qc", "fold_id"}
    if not required.issubset(manifest.columns):
        missing = sorted(required.difference(manifest.columns))
        raise ValueError(f"Fold manifest is missing columns: {missing}")
    ids = np.asarray(sample_ids, dtype=object).astype(str)
    if pd.Index(ids).has_duplicates:
        raise ValueError("sample_ids must be unique for a fold manifest.")
    indexed = manifest.copy()
    indexed["sample_id"] = indexed["sample_id"].astype(str)
    if indexed["sample_id"].duplicated().any():
        raise ValueError("Fold manifest sample_id values must be unique.")
    if set(indexed["sample_id"]) != set(ids):
        raise ValueError("Fold manifest sample IDs do not match the input.")
    aligned = indexed.set_index("sample_id").loc[ids]
    expected_batch = np.asarray(batches, dtype=object).astype(str)
    expected_qc = np.asarray(qc_mask, dtype=bool)
    expected_order = np.asarray(order_array, dtype=float)
    if not np.array_equal(aligned["batch"].to_numpy(), expected_batch):
        raise ValueError("Fold manifest Batch labels do not match the input.")
    if not np.array_equal(aligned["is_qc"].to_numpy(dtype=bool), expected_qc):
        raise ValueError("Fold manifest QC membership does not match input.")
    if not np.allclose(
        aligned["inject_order"].to_numpy(dtype=float),
        expected_order,
        equal_nan=False,
    ):
        raise ValueError("Fold manifest Inject Order values do not match.")
    folds = aligned["fold_id"].to_numpy()
    if folds.dtype.kind not in "iu":
        try:
            folds = folds.astype(int)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Fold manifest fold_id must be integer-valued."
            ) from exc
    if np.any((folds >= 0) & ~expected_qc):
        raise ValueError("Fold manifest assigns a fold to a non-QC sample.")
    return folds.astype(int, copy=True)


def serialize_inject_order(
    order_array: np.ndarray,
    batches: np.ndarray | None = None,
    *,
    active_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Return stable one-based sequence positions for R-reference adapters.

    The original R correction workers use the position of a column in their
    ordered input rather than the numeric injection-order value.  This helper
    preserves the original arrays and emits a separate coordinate vector. If
    ``batches`` is provided, positions restart at one within each batch.  A
    false ``active_mask`` leaves the position at ``-1``; this is used when
    boundary Blanks are trimmed from a model domain while retaining them in
    the final output.
    """
    orders = np.asarray(order_array, dtype=float)
    if orders.ndim != 1:
        raise ValueError("order_array must be one-dimensional.")
    n = orders.size
    if not np.isfinite(orders).all():
        raise ValueError("order_array must contain finite values.")
    if batches is None:
        batch_values = np.zeros(n, dtype=int)
    else:
        batch_values = np.asarray(batches)
        if batch_values.shape != (n,):
            raise ValueError("batches must align with order_array.")
    if active_mask is None:
        active = np.ones(n, dtype=bool)
    else:
        active = np.asarray(active_mask, dtype=bool)
        if active.shape != (n,):
            raise ValueError("active_mask must align with order_array.")
    serialized = np.full(n, -1, dtype=int)
    for batch in pd.unique(batch_values):
        idx = np.flatnonzero((batch_values == batch) & active)
        if idx.size:
            idx = idx[np.argsort(orders[idx], kind="stable")]
            serialized[idx] = np.arange(1, idx.size + 1, dtype=int)
    return serialized


def validate_qc_sample_envelope(
    batches: np.ndarray,
    qc_mask: np.ndarray,
    sample_mask: np.ndarray,
    blank_mask: np.ndarray,
    order_array: np.ndarray,
    *,
    allow_extrapolation: bool = False,
) -> dict[str, object]:
    """Validate the common correction support-domain contract.

    Samples must lie between the first and last QC in their Batch. Boundary
    Blanks may lie outside that interval and are returned separately so a
    caller can trim them from a fitting domain while passing their original
    values through to the output. Extrapolating methods may opt out of the
    Sample boundary restriction. This function never mutates the input.
    """
    batches = np.asarray(batches)
    qc = np.asarray(qc_mask, dtype=bool)
    sample = np.asarray(sample_mask, dtype=bool)
    blank = np.asarray(blank_mask, dtype=bool)
    orders = np.asarray(order_array, dtype=float)
    shapes = {arr.shape for arr in (batches, qc, sample, blank, orders)}
    if len(shapes) != 1 or next(iter(shapes)) != (len(qc),):
        raise ValueError("Batch, type masks, and order_array must align.")
    if (qc & sample).any() or (qc & blank).any() or (sample & blank).any():
        raise ValueError("QC, Sample, and Blank masks must be disjoint.")
    if not np.isfinite(orders).all():
        raise ValueError("Inject orders must be finite for correction.")

    boundary_blanks: list[int] = []
    invalid_samples: list[int] = []
    envelopes: dict[str, dict[str, float | int]] = {}
    for batch in pd.unique(batches):
        in_batch = batches == batch
        qc_idx = np.flatnonzero(in_batch & qc)
        if qc_idx.size == 0:
            raise ValueError(f"Batch {batch!r} has no QC samples.")
        qmin = float(np.min(orders[qc_idx]))
        qmax = float(np.max(orders[qc_idx]))
        envelopes[str(batch)] = {
            "first_qc_order": qmin,
            "last_qc_order": qmax,
            "qc_count": int(qc_idx.size),
        }
        sample_idx = np.flatnonzero(in_batch & sample)
        invalid_samples.extend(
            int(i) for i in sample_idx if orders[i] < qmin or orders[i] > qmax
        )
        blank_idx = np.flatnonzero(in_batch & blank)
        boundary_blanks.extend(
            int(i) for i in blank_idx if orders[i] < qmin or orders[i] > qmax
        )
    if invalid_samples and not allow_extrapolation:
        raise ValueError(
            "Sample observations must be bracketed by QC samples; "
            f"out-of-envelope positions: {invalid_samples}"
        )
    return {
        "envelopes": envelopes,
        "out_of_envelope_sample_indices": invalid_samples,
        "boundary_blank_indices": boundary_blanks,
        "boundary_blank_mask": np.isin(np.arange(len(qc)), boundary_blanks),
    }


def assign_qc_folds(
    batches: np.ndarray,
    qc_mask: np.ndarray,
    cv_folds: int,
    random_state: int,
    *,
    strategy: str = "random",
    order_array: np.ndarray | None = None,
    reserve_boundary_anchors: bool = False,
    min_qc: int | None = None,
    min_heldout_qc: int | None = None,
    support_policy: QCSupportPolicy = QC_SUPPORT_POLICY,
) -> np.ndarray:
    """Assign random or contiguous chronological within-batch QC folds.

    Random is the production default. Blocked validation is an
    optional interpolation/extrapolation stress test, not forward chaining.
    Stable sorting makes tied injection orders deterministic. If the requested
    split leaves fewer than four training QCs or distinct training orders,
    increase the split count until feasible. When ``min_heldout_qc`` is set,
    prefer the largest requested fold count that also leaves enough held-out
    observations per fold for dispersion scoring. An infeasible Batch keeps -1.
    """
    if strategy not in {"random", "blocked"}:
        raise ValueError("QC validation strategy must be random or blocked.")
    qc_mask = np.asarray(qc_mask, dtype=bool)
    if qc_mask.ndim != 1:
        raise ValueError("qc_mask must be one-dimensional.")
    batches = _batch_vector(batches, len(qc_mask))
    if (
        not isinstance(cv_folds, (int, np.integer))
        or cv_folds < 0
        or cv_folds == 1
    ):
        raise ValueError("cv_folds must be zero or an integer of at least two.")
    if min_qc is not None and min_qc != support_policy.min_qc_for_oof:
        raise ValueError("min_qc must equal support_policy.min_qc_for_oof.")
    min_qc = support_policy.min_qc_for_oof
    if min_heldout_qc is not None and (
        isinstance(min_heldout_qc, bool)
        or not isinstance(min_heldout_qc, (int, np.integer))
        or min_heldout_qc < 2
    ):
        raise ValueError("min_heldout_qc must be an integer of at least two.")
    orders = None
    if (
        order_array is not None
        or strategy == "blocked"
        or reserve_boundary_anchors
    ):
        orders = np.asarray(order_array, dtype=float)
        if orders.shape != np.asarray(qc_mask).shape:
            raise ValueError("QC validation needs aligned orders.")
        if not np.isfinite(orders[np.asarray(qc_mask, dtype=bool)]).all():
            raise ValueError("QC validation needs finite QC orders.")
    folds = np.full(len(qc_mask), -1, dtype=int)
    if cv_folds == 0:
        return folds
    for batch in pd.unique(batches):
        indices = np.flatnonzero((batches == batch) & qc_mask)
        if indices.size < min_qc:
            continue
        all_qc = indices.copy()
        if reserve_boundary_anchors:
            if order_array is None:
                anchor_order = indices
            else:
                anchor_order = indices[
                    np.argsort(orders[indices], kind="stable")
                ]
            anchors = {int(anchor_order[0]), int(anchor_order[-1])}
            indices = np.asarray([i for i in indices if int(i) not in anchors])
            if indices.size < support_policy.min_qc_for_metric:
                continue
        if strategy == "blocked":
            indices = indices[np.argsort(orders[indices], kind="stable")]
        if min_heldout_qc is None:
            split_counts = range(min(cv_folds, indices.size), indices.size + 1)
        else:
            max_supported_splits = min(
                cv_folds, indices.size // int(min_heldout_qc)
            )
            split_counts = range(max_supported_splits, 1, -1)
        for split_count in split_counts:
            splitter = KFold(
                n_splits=split_count,
                shuffle=strategy == "random",
                random_state=random_state if strategy == "random" else None,
            )
            held_out_sets = [
                indices[held] for _, held in splitter.split(indices)
            ]
            feasible = True
            for held in held_out_sets:
                train = all_qc[~np.isin(all_qc, held)]
                if (
                    (min_heldout_qc is not None and held.size < min_heldout_qc)
                    or train.size < support_policy.min_qc_for_correction
                    or (
                        orders is not None
                        and np.unique(orders[train]).size
                        < support_policy.min_distinct_orders
                    )
                ):
                    feasible = False
                    break
            if feasible:
                for fold, held in enumerate(held_out_sets):
                    folds[held] = fold
                break
    return folds


def resolve_qc_folds(
    batches: np.ndarray,
    qc_mask: np.ndarray,
    cv_folds: int,
    random_state: int,
    *,
    fold_ids: np.ndarray | None = None,
    strategy: str = "random",
    order_array: np.ndarray | None = None,
    reserve_boundary_anchors: bool = False,
    min_qc: int | None = None,
    min_heldout_qc: int | None = None,
    support_policy: QCSupportPolicy = QC_SUPPORT_POLICY,
) -> np.ndarray:
    """Use a persisted shared fold vector, or construct a legacy one.

    ``fold_ids`` is the correction-level contract: every estimator consumes
    the same integer vector and must not redraw folds.  Non-QC and Blank
    positions are represented by ``-1`` by the caller's policy.
    """
    qc = np.asarray(qc_mask, dtype=bool)
    batches = _batch_vector(batches, len(qc))
    if batches.shape != qc.shape:
        raise ValueError("batches and qc_mask must have the same shape.")
    if fold_ids is not None:
        folds = np.asarray(fold_ids)
        if folds.shape != qc.shape or folds.dtype.kind not in "iu":
            raise ValueError("fold_ids must be an aligned integer vector.")
        if np.any((folds >= 0) & ~qc):
            raise ValueError("Only QC samples may have nonnegative fold IDs.")
        return folds.astype(int, copy=True)
    return assign_qc_folds(
        batches,
        qc,
        cv_folds,
        random_state,
        strategy=strategy,
        order_array=order_array,
        reserve_boundary_anchors=reserve_boundary_anchors,
        min_qc=min_qc,
        min_heldout_qc=min_heldout_qc,
        support_policy=support_policy,
    )


def build_feature_batch_qc_support(
    intensity: pd.DataFrame,
    batches: np.ndarray,
    qc_mask: np.ndarray,
    order_array: np.ndarray,
    *,
    blank_mask: np.ndarray | None = None,
    fold_ids: np.ndarray | None = None,
    min_qc_for_correction: int | None = None,
    min_qc_for_oof: int | None = None,
    min_distinct_orders: int | None = None,
    support_policy: QCSupportPolicy = QC_SUPPORT_POLICY,
) -> dict[str, object]:
    """Build a method-independent feature/Batch QC support manifest.

    The manifest is computed from the original observations before any
    adapter-level completion.  It therefore cannot be enlarged by KNN or
    other temporary values.  ``full_eligible`` and ``oof_eligible`` are
    feature-by-Batch tables; ``records`` is a trace suitable for reports.
    """
    policy = _resolve_support_policy(
        support_policy,
        min_qc_for_correction=min_qc_for_correction,
        min_qc_for_oof=min_qc_for_oof,
        min_distinct_orders=min_distinct_orders,
    )
    values = intensity.to_numpy(dtype=float, copy=False)
    batches = _batch_vector(batches, values.shape[1])
    qc = np.asarray(qc_mask, dtype=bool)
    orders = np.asarray(order_array, dtype=float)
    blank = (
        np.zeros(values.shape[1], dtype=bool)
        if blank_mask is None
        else np.asarray(blank_mask, dtype=bool)
    )
    if batches.shape != (values.shape[1],) or qc.shape != batches.shape:
        raise ValueError(
            "QC support metadata must align with intensity columns."
        )
    if orders.shape != batches.shape or not np.isfinite(orders).all():
        raise ValueError("QC support requires finite aligned injection orders.")
    if blank.shape != batches.shape:
        raise ValueError("blank_mask must align with intensity columns.")
    folds = None if fold_ids is None else np.asarray(fold_ids, dtype=int)
    if folds is not None and folds.shape != batches.shape:
        raise ValueError("fold_ids must align with intensity columns.")

    batch_values = list(pd.unique(batches))
    full = pd.DataFrame(False, index=intensity.index, columns=batch_values)
    oof = pd.DataFrame(False, index=intensity.index, columns=batch_values)
    records: list[dict[str, object]] = []
    for batch in batch_values:
        batch_qc = (batches == batch) & qc & ~blank
        total_qc = int(batch_qc.sum())
        for row, feature in enumerate(intensity.index):
            finite_qc = batch_qc & np.isfinite(values[row]) & (values[row] > 0)
            valid_orders = orders[finite_qc]
            n_valid = int(finite_qc.sum())
            n_distinct = int(np.unique(valid_orders).size)
            full_ok = (
                total_qc >= policy.min_qc_for_correction
                and n_valid >= policy.min_qc_for_correction
                and n_distinct >= policy.min_distinct_orders
            )
            oof_ok = full_ok and n_valid >= policy.min_qc_for_oof
            reason = "ok"
            if total_qc < policy.min_qc_for_correction:
                reason = "batch_qc_below_minimum"
            elif n_valid < policy.min_qc_for_correction:
                reason = "feature_qc_below_minimum"
            elif n_distinct < policy.min_distinct_orders:
                reason = "feature_qc_orders_not_distinct"
            elif not oof_ok:
                reason = "feature_oof_qc_below_minimum"
            full.loc[feature, batch] = full_ok
            oof.loc[feature, batch] = oof_ok
            fold_counts: dict[str, int] = {}
            fold_distinct: dict[str, int] = {}
            if folds is not None and oof_ok:
                for fold in sorted(
                    set(int(x) for x in folds[batch_qc] if x >= 0)
                ):
                    train = finite_qc & (folds != fold)
                    fold_counts[str(fold)] = int(train.sum())
                    fold_distinct[str(fold)] = int(
                        np.unique(orders[train]).size
                    )
                if not fold_counts:
                    oof.loc[feature, batch] = False
                    reason = "no_held_out_qc_folds"
                elif min(fold_counts.values()) < policy.min_qc_for_correction:
                    oof.loc[feature, batch] = False
                    reason = "oof_training_qc_below_minimum"
                elif min(fold_distinct.values()) < policy.min_distinct_orders:
                    oof.loc[feature, batch] = False
                    reason = "oof_training_orders_not_distinct"
            records.append(
                {
                    "feature_id": str(feature),
                    "batch": str(batch),
                    "batch_qc_count": total_qc,
                    "valid_qc_count": n_valid,
                    "distinct_qc_order_count": n_distinct,
                    "first_valid_qc_order": float(valid_orders.min())
                    if n_valid
                    else None,
                    "last_valid_qc_order": float(valid_orders.max())
                    if n_valid
                    else None,
                    "full_eligible": bool(full.loc[feature, batch]),
                    "oof_eligible": bool(oof.loc[feature, batch]),
                    "reason": reason,
                    "oof_training_qc_by_fold": fold_counts,
                    "oof_distinct_training_orders_by_fold": fold_distinct,
                    "valid_held_out_qc_count": (
                        int((finite_qc & (folds >= 0)).sum())
                        if folds is not None
                        else 0
                    ),
                }
            )
    return {
        "full_eligible": full,
        "oof_eligible": oof,
        "records": records,
        "min_qc_for_correction": policy.min_qc_for_correction,
        "min_qc_for_oof": policy.min_qc_for_oof,
        "min_distinct_orders": policy.min_distinct_orders,
        "policy": policy.as_dict(),
    }


def build_feature_batch_evaluation_support(
    before: pd.DataFrame,
    after: pd.DataFrame,
    batches: np.ndarray | None,
    qc_mask: np.ndarray,
    sample_mask: np.ndarray | None = None,
    *,
    support_mask: pd.DataFrame | np.ndarray | None = None,
    fold_ids: np.ndarray | None = None,
    is_oof: bool = False,
    require_subject: bool = False,
    support_policy: QCSupportPolicy = QC_SUPPORT_POLICY,
) -> dict[str, object]:
    """Gate metric evidence per feature/Batch on original and output support.

    Original finite positive observations define a fixed reference domain.
    ``original_support_mask`` retains that domain even when a candidate loses
    predictions, so scoring can penalize a failed candidate. The returned
    ``evaluation_support_mask`` additionally requires paired finite positive
    outputs and at least three QC observations in each feature/Batch. With
    ``require_subject``, three Subject observations are required too.

    OOF counts refer to the concatenated held-out predictions across all
    folds. Reserved training anchors never count. A caller that already
    removed anchors from ``qc_mask`` may omit ``is_oof``/``fold_ids``. No
    imputation or generated value can enlarge original support. Missing
    Batch metadata (``batches=None``) denotes one batch.
    """
    if not isinstance(before, pd.DataFrame) or not isinstance(
        after, pd.DataFrame
    ):
        raise TypeError("Evaluation support requires before/after DataFrames.")

    def align(frame):
        # Statistical views may omit sample IDs and have repeated type/Batch
        # labels. Their existing order is authoritative when labels match.
        if frame.index.equals(before.index) and frame.columns.equals(
            before.columns
        ):
            return frame
        if (
            not frame.index.is_unique
            or not frame.columns.is_unique
            or not before.index.is_unique
            or not before.columns.is_unique
        ):
            raise ValueError(
                "Realigning evaluation support requires unique IDs."
            )
        return frame.reindex(index=before.index, columns=before.columns)

    if not isinstance(support_policy, QCSupportPolicy):
        raise TypeError("support_policy must be a QCSupportPolicy.")
    after = align(after)
    raw = before.to_numpy(dtype=float)
    output = after.to_numpy(dtype=float)
    batches = _batch_vector(batches, before.shape[1])
    qc = np.asarray(qc_mask, dtype=bool).copy()
    sample = (
        np.zeros(before.shape[1], dtype=bool)
        if sample_mask is None
        else np.asarray(sample_mask, dtype=bool)
    )
    if qc.shape != batches.shape or sample.shape != batches.shape:
        raise ValueError(
            "Evaluation type masks must align with sample columns."
        )
    if (qc & sample).any():
        raise ValueError("QC and Subject masks must be disjoint.")
    if is_oof:
        if fold_ids is None:
            raise ValueError("OOF evaluation requires the shared fold IDs.")
        folds = np.asarray(fold_ids)
        if folds.shape != qc.shape or folds.dtype.kind not in "iu":
            raise ValueError("OOF evaluation needs aligned integer fold IDs.")
        qc &= folds >= 0
    original = np.isfinite(raw) & (raw > 0)
    if support_mask is not None:
        if isinstance(support_mask, pd.DataFrame):
            allowed = align(support_mask).fillna(False).to_numpy(dtype=bool)
        else:
            allowed = np.asarray(support_mask, dtype=bool)
        if allowed.shape != before.shape:
            raise ValueError("Evaluation support must be feature-by-sample.")
        original &= allowed
    original &= (qc | sample)[None, :]
    paired = original & np.isfinite(output) & (output > 0)

    batch_values = list(pd.unique(batches))
    tables = {
        name: pd.DataFrame(False, index=before.index, columns=batch_values)
        for name in (
            "original_qc_eligible",
            "original_d_ratio_eligible",
            "qc_eligible",
            "d_ratio_eligible",
        )
    }
    original_mask = np.zeros(before.shape, dtype=bool)
    evaluation_mask = np.zeros(before.shape, dtype=bool)
    d_ratio_mask = np.zeros(before.shape, dtype=bool)
    qc_support = np.zeros(before.shape, dtype=bool)
    records = []
    for batch in batch_values:
        in_batch = batches == batch
        q = in_batch & qc
        s = in_batch & sample
        n_original_qc = original[:, q].sum(axis=1)
        n_original_subject = original[:, s].sum(axis=1)
        n_paired_qc = paired[:, q].sum(axis=1)
        n_paired_subject = paired[:, s].sum(axis=1)
        original_qc_ok = n_original_qc >= support_policy.min_qc_for_metric
        original_d_ok = original_qc_ok & (
            n_original_subject >= support_policy.min_subject_for_d_ratio
        )
        paired_qc_ok = n_paired_qc >= support_policy.min_qc_for_metric
        paired_d_ok = paired_qc_ok & (
            n_paired_subject >= support_policy.min_subject_for_d_ratio
        )
        tables["original_qc_eligible"].loc[:, batch] = original_qc_ok
        tables["original_d_ratio_eligible"].loc[:, batch] = original_d_ok
        tables["qc_eligible"].loc[:, batch] = paired_qc_ok
        tables["d_ratio_eligible"].loc[:, batch] = paired_d_ok
        original_ok = original_d_ok if require_subject else original_qc_ok
        paired_ok = paired_d_ok if require_subject else paired_qc_ok
        original_mask[:, in_batch] = (
            original[:, in_batch] & original_ok[:, None]
        )
        evaluation_mask[:, in_batch] = paired[:, in_batch] & paired_ok[:, None]
        d_ratio_mask[:, in_batch] = paired[:, in_batch] & paired_d_ok[:, None]
        qc_support[:, q] = paired[:, q] & paired_qc_ok[:, None]
        for row, feature in enumerate(before.index):
            if not original_qc_ok[row]:
                reason = "original_qc_below_metric_minimum"
            elif require_subject and not original_d_ok[row]:
                reason = "original_subject_below_metric_minimum"
            elif not paired_qc_ok[row]:
                reason = "output_qc_below_metric_minimum"
            elif require_subject and not paired_d_ok[row]:
                reason = "output_subject_below_metric_minimum"
            else:
                reason = "ok"
            records.append(
                {
                    "feature_id": str(feature),
                    "batch": str(batch),
                    "original_qc_count": int(n_original_qc[row]),
                    "original_subject_count": int(n_original_subject[row]),
                    "paired_qc_count": int(n_paired_qc[row]),
                    "paired_subject_count": int(n_paired_subject[row]),
                    "original_eligible": bool(original_ok[row]),
                    "evaluation_eligible": bool(paired_ok[row]),
                    "qc_eligible": bool(paired_qc_ok[row]),
                    "d_ratio_eligible": bool(paired_d_ok[row]),
                    "reason": reason,
                }
            )

    def frame(mask):
        return pd.DataFrame(mask, index=before.index, columns=before.columns)

    return {
        "original_support_mask": frame(original_mask),
        "evaluation_support_mask": frame(evaluation_mask),
        "qc_support_mask": frame(qc_support),
        "d_ratio_support_mask": frame(d_ratio_mask),
        **tables,
        "records": records,
        "policy": support_policy.as_dict(),
        "support_scope": "feature_batch_pooled_held_out"
        if is_oof
        else "feature_batch",
        "require_subject": bool(require_subject),
    }
