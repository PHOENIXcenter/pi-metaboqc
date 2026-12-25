"""Synthetic input tables shared by native and R adapter tests."""

import numpy as np
import pandas as pd

from pimqc import MetaboDataset, MetaboDatasetBuilder


def regression_dataset(missing=False, mechanism="MAR"):
    """Build data through the public builder, preserving real column order."""
    rng = np.random.default_rng(23)
    # The correction contract requires every Sample to be bracketed by the
    # first and last QC in its batch.  Keep three QCs, but place the middle QC
    # in the sequence so the fixture exercises a valid acquisition layout.
    samples = ["Q0", "S0", "S1", "S2", "Q1", "S3", "S4", "S5", "Q2"]
    metadata = pd.DataFrame(
        {
            "Sample Name": samples,
            "Sample Type": [
                "QC",
                "Sample",
                "Sample",
                "Sample",
                "QC",
                "Sample",
                "Sample",
                "Sample",
                "QC",
            ],
            "Batch": ["B1"] * 9,
            "Inject Order": range(1, 10),
        }
    )
    intensity = pd.DataFrame(
        rng.lognormal(5, 0.15, (20, 9)),
        index=[f"F{i}" for i in range(20)],
        columns=samples,
    )
    if missing:
        intensity.loc["F0", "S0"] = np.nan
    data = MetaboDatasetBuilder(metadata, intensity).run_build().data
    features = data.feature_metadata.copy()
    features["missingness_type"] = mechanism
    return MetaboDataset.from_tables(
        data.intensity,
        data.sample_metadata,
        features,
        schema=data.schema,
        context=data.context,
    )


def correction_dataset(qc_count=4):
    """Route supported Full fits, with enough QCs for OOF when requested."""
    n = 2 * qc_count - 1
    names = [f"S{i}" for i in range(n)]
    metadata = pd.DataFrame(
        {
            "Sample Name": names,
            "Sample Type": ["QC" if i % 2 == 0 else "Sample" for i in range(n)],
            "Batch": ["B1"] * n,
            "Inject Order": range(1, n + 1),
        }
    )
    values = pd.DataFrame(
        np.random.default_rng(23).lognormal(5, 0.15, (20, n)),
        index=[f"F{i}" for i in range(20)],
        columns=names,
    )
    return MetaboDatasetBuilder(metadata, values).run_build().data


def normalization_dataset():
    """Build a small unlogged matrix with QC, sample, and blank columns."""
    names = [f"S{i}" for i in range(10)]
    meta = pd.DataFrame(
        {
            "Sample Name": names,
            "Sample Type": ["QC"] * 3 + ["Sample"] * 6 + ["Blank"],
            "Batch": ["B1"] * 10,
            "Inject Order": range(10),
        }
    )
    values = np.random.default_rng(9).lognormal(5, 0.3, (50, 10))
    return (
        MetaboDatasetBuilder(
            meta,
            pd.DataFrame(
                values, index=[f"F{i}" for i in range(50)], columns=names
            ),
        )
        .run_build()
        .data
    )


def imputation_dataset(mixed: bool) -> MetaboDataset:
    """Provide enough features per mechanism and samples per isolated role."""
    rng = np.random.default_rng(18)
    sample_ids = pd.Index([f"S{i}" for i in range(12)], name="Sample Name")
    features = pd.Index([f"F{i}" for i in range(60)], name="Metabolite")
    log_values = rng.normal(8.0, 0.35, (60, 12))
    for col in range(12):
        log_values[col, col] = np.nan
        log_values[30 + col, col] = np.nan
    intensity = pd.DataFrame(
        np.exp2(log_values) - 1.0, index=features, columns=sample_ids
    )
    metadata = pd.DataFrame(
        {
            "Sample Type": ["QC"] * 4 + ["Sample"] * 8,
            "Batch": ["B1"] * 12,
            "Inject Order": np.arange(1, 13),
        },
        index=sample_ids,
    )
    feature_metadata = pd.DataFrame(
        {"missingness_type": ["MAR"] * 60}, index=features
    )
    if mixed:
        feature_metadata.iloc[30:, 0] = "MNAR"
    return MetaboDataset.from_tables(intensity, metadata, feature_metadata)


def lls_matrix():
    """Build a gapped matrix with two complete reference features."""
    return pd.DataFrame(
        [
            [1, 2, 3, 4, 5, 6],
            [2, 3, 1, 5, 4, 7],
            [3, 5, 4, np.nan, 9, 13],
            [5, np.nan, 6, 9, 10, 13],
        ],
        index=["f1", "f2", "f3", "f4"],
    )
