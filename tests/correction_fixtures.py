"""Build separate inputs for each correction and validation contract."""

import numpy as np
import pandas as pd

from pimqc import MetaboDataset, MetaboDatasetBuilder
from tests.datasets import regression_dataset as _dataset


def regression_fold_input():
    """Provide six QCs assigned to three explicit folds."""
    qc = np.array(
        [
            False,
            True,
            False,
            True,
            False,
            True,
            False,
            True,
            False,
            True,
            False,
            True,
        ]
    )
    folds = np.where(qc, -1, -1)
    folds[np.flatnonzero(qc)] = [0, 1, 2, 0, 1, 2]
    data = pd.DataFrame(
        [np.arange(12.0) + 100], columns=[f"s{i}" for i in range(12)]
    )
    return data, np.repeat("B", 12), qc, np.arange(12.0), folds


def numeric_domain_dataset(*, with_oof=False, **kwargs):
    """Exercise domain handling on features eligible for Full or OOF fits."""
    data = _dataset(**kwargs)
    intensity = data.intensity
    metadata = data.sample_metadata.copy()
    metadata.loc[["S1", "S4"], data.schema.sample_type] = data.schema.roles.qc
    if with_oof:
        # Eight QCs give two shared folds with four training and four held-out
        # QCs.
        names = ["Q3", "Q4", "Q5"]
        extra_qc = intensity.loc[:, ["Q0", "Q1", "Q2"]].set_axis(names, axis=1)
        intensity = pd.concat([intensity, extra_qc], axis=1)
        extra_metadata = metadata.loc[["Q0", "Q1", "Q2"]].set_axis(names)
        order_col = data.schema.injection_order
        last_order = metadata[order_col].max()
        extra_metadata[order_col] = range(last_order + 1, last_order + 4)
        metadata = pd.concat([metadata, extra_metadata])
    return type(data).from_tables(
        intensity,
        metadata,
        data.feature_metadata,
        schema=data.schema,
        context=data.context,
    )


def spline_input():
    """Build two batches with uneven order spacing, a Blank and a missing QC."""
    order = np.array(
        [
            0,
            2,
            4,
            8,
            10,
            14,
            16,
            22,
            24,
            27,
            31,
            50,
            51,
            54,
            59,
            66,
            72,
            80,
            87,
            90,
            91,
            93,
            105,
            110,
        ],
        dtype=float,
    )
    batch = np.repeat(["B1", "B2"], 12)
    qc = np.tile(
        [
            False,
            True,
            False,
            True,
            False,
            True,
            False,
            True,
            False,
            True,
            True,
            False,
        ],
        2,
    )
    blank = np.zeros(len(order), dtype=bool)
    blank[0] = True
    ids = [f"S{i}" for i in range(len(order))]
    values = np.exp(
        np.vstack(
            [
                4.5 + 0.5 * np.sin(order / 17) + 0.02 * np.cos(order),
                5 + 0.006 * order + 0.22 * np.sin(order / 11),
            ]
        )
    )
    values[0, 3] = np.nan
    values[1, blank] = 0
    return (
        pd.DataFrame(values, index=["F1", "F2"], columns=ids),
        batch,
        qc,
        order,
        blank,
    )


def full_fit_data(n_features=8):
    """Build a single batch with QC and actual samples for direct fitting."""
    rng = np.random.default_rng(3)
    names = pd.Index([f"s{i}" for i in range(24)], name="Sample Name")
    qc = np.arange(24) % 3 == 0
    qc[-1] = True
    meta = pd.DataFrame(
        {
            "Sample Type": np.where(qc, "QC", "Sample"),
            "Batch": "B1",
            "Inject Order": np.arange(24),
            "Bio Group": np.where(qc, "QC", "A"),
        },
        index=names,
    )
    values = pd.DataFrame(
        np.exp(rng.normal(5, 0.2, (n_features, 24))),
        index=[f"f{i}" for i in range(n_features)],
        columns=names,
    )
    return MetaboDataset.from_tables(
        values,
        meta,
        pd.DataFrame({"imputation_route": "R-route"}, index=values.index),
    )


def metanorm_rloess_input():
    """Build two drifting QC traces with one shared intensity spike."""
    order = np.arange(30.0)
    values = np.exp2(8 + 0.01 * order + 0.1 * np.sin(order / 5))
    values[9] *= 1.8
    frame = pd.DataFrame([values, values * 2], index=["F1", "F2"])
    return frame, np.repeat("B1", len(order)), np.ones(30, bool), order


def serrf_data():
    """Combine drift and a batch effect in two runs with regular QCs."""
    rng = np.random.default_rng(91)
    batches = np.repeat(["B1", "B2"], 30)
    orders = np.arange(60, dtype=float)
    qc = np.tile(np.arange(30) % 3 == 0, 2)
    drift = 1 + 0.3 * np.sin(orders / 9)
    scale = np.where(batches == "B2", 1.5, 1)
    values = rng.uniform(100, 500, (8, 1)) * drift * scale
    values *= rng.normal(1, 0.02, values.shape)
    values[:, ~qc] *= rng.lognormal(0.1, 0.06, (8, (~qc).sum()))
    return pd.DataFrame(values), batches, qc, orders


def mixed_qc_dataset():
    """Pair a six-QC batch with a sparse three-QC batch."""
    roles = [
        ["QC", "Sample"] * 5 + ["QC"],
        ["QC", "Sample", "Sample", "QC", "Sample", "QC"],
    ]
    names = [
        f"B{batch}_{i}"
        for batch, block in enumerate(roles)
        for i in range(len(block))
    ]
    metadata = pd.DataFrame(
        {
            "Sample Name": names,
            "Sample Type": roles[0] + roles[1],
            "Batch": np.repeat(["B0", "B1"], [len(block) for block in roles]),
            "Inject Order": np.arange(1, len(names) + 1),
        }
    )
    values = pd.DataFrame(
        np.random.default_rng(23).lognormal(5, 0.2, (12, len(names))),
        index=[f"F{i}" for i in range(12)],
        columns=names,
    )
    # Two genuinely observed QCs cannot qualify through predictor completion.
    values.loc["F0", "B1_0"] = np.nan
    return MetaboDatasetBuilder(metadata, values).run_build().data


def global_rfsc_frame():
    """Build a two-feature RFSC input with a blank and four QCs."""
    frame = pd.DataFrame(
        [
            [100.0, 101.0, 90.0, 102.0, 95.0, 103.0],
            [80.0, 81.0, 75.0, 82.0, 77.0, 83.0],
        ],
        index=["F1", "F2"],
    )
    qc = np.array([True, True, False, True, False, True])
    blank = np.array([False, False, True, False, False, False])
    order = np.arange(1, 7, dtype=float)
    batches = np.array(["B1", "B1", "B1", "B2", "B2", "B2"])
    return frame, batches, qc, order, blank


def qc_rsc_inputs():
    """Provide eight QCs, two blanks and a missing sample intensity."""
    columns = [f"q{i}" for i in range(8)] + [
        "blank1",
        "s1",
        "s2",
        "blank2",
        "s3",
    ]
    orders = np.arange(1, len(columns) + 1, dtype=float)
    qc = np.array([True] * 8 + [False] * 5)
    blank = np.array([False] * 8 + [True, False, False, True, False])
    batch = np.array(["B1"] * len(columns))
    values = np.vstack(
        [
            np.linspace(100.0, 130.0, len(columns)),
            np.linspace(200.0, 260.0, len(columns)),
        ]
    )
    values[:, :8] = np.array([[100.0] * 8, [200.0] * 8])
    values[:, 8] = [9000.0, 12000.0]
    values[:, 11] = [7000.0, 14000.0]
    frame = pd.DataFrame(values, index=["f1", "f2"], columns=columns)
    frame.iloc[1, 10] = np.nan
    return frame, batch, qc, orders, blank


def qc_rsc_full(corrector, frame, batch, qc, orders, blank):
    """Run QC-RSC with held-out prediction disabled and return Full."""
    result = corrector.fit_transform(
        frame,
        batch,
        qc,
        orders,
        blank_mask=blank,
        fold_ids=np.full(frame.shape[1], -1, dtype=int),
    )
    return result["QC-RSC corrected"][0]
