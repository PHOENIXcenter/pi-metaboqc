"""Plan shared reconstruction masks for observed QC and Subject intensities.

Sampling within each batch and role preserves training observations while
letting all candidate methods evaluate the same held-out cells.
"""

import numpy as np
import pandas as pd


def _mask_priority(values, strategy, rng, noise_factor):
    if strategy in {"random", "support_aware_random"}:
        return rng.permutation(len(values))

    from sklearn.mixture import GaussianMixture

    if len(values) < 10 or np.ptp(values) == 0:
        return np.argsort(values, kind="stable")
    mixture = GaussianMixture(
        n_components=2, random_state=int(rng.integers(2**31))
    ).fit(values[:, None])
    low_component = np.argmin(mixture.means_.ravel())
    priority = mixture.predict_proba(values[:, None])[:, low_component]
    priority += rng.uniform(0, noise_factor, size=len(values))
    return np.argsort(-priority, kind="stable")


def _eligible_in_order(keys, order, reserve):
    """Protect the last reserve observations of each key in priority order."""
    if reserve == 1:
        _, last = np.unique(keys[order[::-1]], return_index=True)
        available = np.ones(len(order), dtype=bool)
        available[len(order) - 1 - last] = False
        return available
    ordered = keys[order]
    grouped = np.argsort(ordered, kind="stable")
    starts = np.r_[np.flatnonzero(np.diff(ordered[grouped])) + 1, len(grouped)]
    ends = np.repeat(starts, np.diff(np.r_[0, starts]))
    available = np.empty(len(order), dtype=bool)
    available[grouped] = ends - np.arange(len(order)) > reserve
    return available


def plan_reconstruction_mask(
    frame,
    batches,
    roles,
    ratio,
    seed,
    strategy,
    noise_factor=1.5,
    subject_groups=None,
    *,
    min_train_observed=3,
    min_complete_references=15,
):
    """Sample within batch and role, with optional adaptive training
    reserves.
    """
    if strategy not in {"random", "support_aware_random", "gmm_low_abundance"}:
        raise ValueError(f"Unknown imputation mask strategy: {strategy}")
    adaptive = strategy == "support_aware_random"
    if min_train_observed < 1 or min_complete_references < 0:
        raise ValueError(
            "Mask training support must be positive and references nonnegative."
        )
    if not 0 < ratio < 1:
        raise ValueError(
            "The reconstruction mask ratio must be between 0 and 1."
        )
    values = frame.to_numpy(dtype=float)
    batches, roles = np.asarray(batches), np.asarray(roles)
    if batches.shape != (values.shape[1],) or roles.shape != batches.shape:
        raise ValueError("Mask metadata must identify each input column.")
    if subject_groups is not None:
        subject_groups = np.asarray(subject_groups)
        if subject_groups.shape != batches.shape:
            raise ValueError("Biological groups must align with input columns.")
    layout = pd.DataFrame({"batch": batches, "role": roles})
    layout = layout.loc[layout.role.isin(["QC", "Subject"])]
    groups = layout.groupby(["batch", "role"], sort=False, observed=True).groups
    mask = np.zeros(values.shape, dtype=bool)
    rng = np.random.default_rng(seed)
    plans = []
    for (batch, role), columns in groups.items():
        block = values[:, columns]
        rows, cols = np.where(np.isfinite(block))
        plans.append((batch, role, columns.to_numpy(), rows, cols))

    # Largest remainders avoid losing the full mask budget through rounding
    # when several small strata contain fewer than 1/ratio observations.
    quotas = np.array([len(rows) * ratio for _, _, _, rows, _ in plans])
    targets = np.floor(quotas).astype(int)
    extra = int(np.floor(quotas.sum() + 1e-10)) - targets.sum()
    targets[np.argsort(targets - quotas, kind="stable")[:extra]] += 1
    medians = frame.iloc[:, layout.index].median(axis=1)
    low = medians.le(medians.quantile(0.25)).to_numpy()
    records = []
    for (batch, role, columns, rows, cols), target in zip(plans, targets):
        complete = np.flatnonzero(np.isfinite(values[:, columns]).all(axis=1))
        protected = np.zeros(len(frame), dtype=bool)
        if adaptive:
            count = min(len(complete), min_complete_references)
            protected[rng.choice(complete, size=count, replace=False)] = True
        if target:
            order = _mask_priority(
                values[rows, columns[cols]], strategy, rng, noise_factor
            )
            # Withhold cells in priority order. Reserve the last observed
            # cell of each feature so the fitter has same-role evidence.
            keys = rows
            if role == "Subject" and subject_groups is not None:
                groups_in_batch, _ = pd.factorize(
                    subject_groups[columns], sort=False
                )
                keys = rows * (len(columns) + 1) + groups_in_batch[cols] + 1
            reserve = min_train_observed if adaptive else 1
            available = (
                _eligible_in_order(keys, order, reserve)
                & ~protected[rows[order]]
            )
            chosen = order[available][:target]
            mask[rows[chosen], columns[cols[chosen]]] = True
        stratum_mask = mask[:, columns]
        masked = int(stratum_mask.sum())
        observed_low = int(low[rows].sum())
        observed_high = int(len(rows) - observed_low)
        masked_low = int(stratum_mask[low].sum())
        masked_high = int(masked - masked_low)
        records.append(
            {
                "batch": str(batch),
                "role": role,
                "observed": len(rows),
                "requested": int(target),
                "masked": masked,
                "observed_low": observed_low,
                "observed_high": observed_high,
                "masked_low": masked_low,
                "masked_high": masked_high,
                "complete_references_before": int(len(complete)),
                "complete_references_after": int(
                    (~stratum_mask[complete].any(axis=1)).sum()
                ),
                "protected_complete_references": int(protected.sum()),
                "unallocated_mask": int(target) - masked,
                "masked_low_fraction": (
                    masked_low / observed_low if observed_low else None
                ),
                "masked_high_fraction": (
                    masked_high / observed_high if observed_high else None
                ),
                "realized_fraction": masked / len(rows) if len(rows) else None,
            }
        )
    support = sum(r["observed"] for r in records)
    hidden = sum(r["masked"] for r in records)
    summary = {
        "strategy": strategy,
        "seed": int(seed),
        "requested_fraction": ratio,
        "observed": support,
        "masked": hidden,
        "realized_fraction": hidden / support if support else None,
        "strata": records,
    }
    if subject_groups is not None:
        reserve = min_train_observed if adaptive else 1
        summary["subject_group_guard"] = (
            f"protect up to {reserve} observations per populated feature/"
            "batch/biological group"
        )
    if adaptive:
        summary["min_train_observed"] = int(min_train_observed)
        summary["min_complete_references"] = int(min_complete_references)
    return pd.DataFrame(mask, index=frame.index, columns=frame.columns), summary
