"""Shared experimental WaveICA held-out adapter, independent of its backend.

The original WaveICA algorithm is a joint sequence fit and does not expose a
sample-wise prediction API. This wrapper therefore fits each shared training
fold, interpolates only the learned correction artefact within batch, and
records its experimental status. Its output is stability evidence for the
Full algorithm, never a second WaveICA candidate or a replacement for the
Full-model performance terms.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from .execution import execute_oof_folds


def waveica_oof(
    frame,
    full,
    order_array,
    batch_array,
    blank_mask,
    fold_ids,
    fit_full,
    qc_mask=None,
):
    """Interpolate training artefacts without held-out rows or extrapolation.

    ``fit_full`` receives only training columns, so its completion, wavelets,
    ICA and trend selection cannot use a held-out QC. This adapter extends the
    joint algorithm; it is not an original WaveICA prediction method.
    """
    folds = np.asarray(fold_ids)
    n = frame.shape[1]
    order = np.asarray(order_array, dtype=float)
    batches = (
        np.zeros(n, dtype=int)
        if batch_array is None
        else np.asarray(batch_array)
    )
    blank = (
        np.zeros(n, dtype=bool)
        if blank_mask is None
        else np.asarray(blank_mask)
    )
    qc = folds >= 0 if qc_mask is None else np.asarray(qc_mask)
    if (
        folds.shape != (n,)
        or folds.dtype.kind not in "iu"
        or order.shape != (n,)
        or batches.shape != (n,)
        or blank.shape != (n,)
        or blank.dtype.kind != "b"
        or qc.shape != (n,)
        or qc.dtype.kind != "b"
        or ((folds >= 0) & (blank | ~qc)).any()
    ):
        raise ValueError(
            "WaveICA validation requires aligned masks and external integer "
            "QC folds."
        )
    oof = full.copy()
    oof.loc[:, qc] = np.nan
    details = {}

    def predict_fold(fold):
        held = folds == fold
        train = ~blank & ~held
        fitted = fit_full(frame.loc[:, train], order[train], batches[train])
        raw = frame.loc[:, train].to_numpy(dtype=float)
        artifact = raw - fitted.to_numpy(dtype=float)
        result = np.full((frame.shape[0], int(held.sum())), np.nan)
        train_orders, train_batches = order[train], batches[train]
        query_orders, query_batches = order[held], batches[held]
        for batch in pd.unique(query_batches):
            target = query_batches == batch
            in_batch = train_batches == batch
            for feature in range(frame.shape[0]):
                good = (
                    in_batch
                    & np.isfinite(raw[feature])
                    & np.isfinite(artifact[feature])
                )
                if good.sum() < 2:
                    continue
                x, y = train_orders[good], artifact[feature, good]
                idx = np.argsort(x, kind="stable")
                x, y = x[idx], y[idx]
                if np.any(np.diff(x) <= 0):
                    raise ValueError(
                        "WaveICA requires unique training orders within each "
                        "batch."
                    )
                predicted = np.interp(
                    query_orders[target], x, y, left=np.nan, right=np.nan
                )
                result[feature, target] = (
                    frame.loc[:, held].to_numpy()[feature, target] - predicted
                )
        observed = np.isfinite(frame.loc[:, held].to_numpy())
        details[fold] = {
            "observed_cells": int(observed.sum()),
            "finite_prediction_cells": int(
                (observed & np.isfinite(result)).sum()
            ),
        }
        return result

    def accept_fold(fold, result):
        oof.loc[:, folds == fold] = result

    execution = {}
    records = execute_oof_folds(
        folds,
        predict_fold,
        accept_fold=accept_fold,
        record_factory=lambda fold: {
            "train_sample_ids": [
                str(x) for x in frame.columns[~blank & (folds != fold)]
            ],
            "train_qc_ids": [
                str(x) for x in frame.columns[qc & ~blank & (folds != fold)]
            ],
            "held_out_ids": [str(x) for x in frame.columns[folds == fold]],
            "wavelet_levels": int(
                np.floor(np.log2(max(int((~blank & (folds != fold)).sum()), 2)))
            ),
        },
        diagnostics=execution,
    )
    for record in records:
        record.update(details.get(record["fold_id"], {}))
    return oof, {
        "execution": execution,
        "source": "external_fold_ids",
        "fold_ids": folds.tolist(),
        "folds": records,
        "adapter": "WaveICA training-artefact interpolation v1",
        "experimental": True,
        "interpolation": "linear, within batch, no extrapolation",
        "original_algorithm_prediction": False,
    }
