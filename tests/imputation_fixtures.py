"""Build isolated input tables for imputation tests."""

import numpy as np
import pandas as pd

from pimqc.core import MetaboDataset


def complete_dataset():
    """Build a complete matrix with three QCs and two sample groups."""
    rng = np.random.default_rng(81)
    samples = ["q1", "q2", "q3", "s1", "s2", "s3", "s4"]
    metadata = pd.DataFrame(
        {
            "Sample Type": ["QC"] * 3 + ["Sample"] * 4,
            "Bio Group": ["QC"] * 3 + ["A", "A", "B", "B"],
            "Batch": "B1",
            "Inject Order": range(1, len(samples) + 1),
        },
        index=samples,
    )
    intensity = pd.DataFrame(
        rng.lognormal(mean=2, sigma=0.1, size=(4, len(samples))),
        index=["F0", "F1", "F2", "F3"],
        columns=samples,
    )
    return MetaboDataset.from_tables(intensity, metadata)


def donor_dataset():
    """Provide cross-batch donors, QCs and a blank."""
    samples = ["q1", "q2", "s1", "s2", "blank", "q3", "q4", "s3", "s4"]
    meta = pd.DataFrame(
        {
            "Batch": ["B1"] * 5 + ["B2"] * 4,
            "Sample Type": [
                "QC",
                "QC",
                "Sample",
                "Sample",
                "Blank",
                "QC",
                "QC",
                "Sample",
                "Sample",
            ],
            "Inject Order": range(1, 10),
            "Pool": ["A", "A", None, None, None, "A", "B", None, None],
        },
        index=samples,
    )
    raw = pd.DataFrame(
        [
            [1, np.nan, 100, 140, 1e8, 31, 63, 3, np.nan],
            [np.nan, np.nan, 10, 20, 1e8, 8, 16, 30, 40],
            [9] * 9,
        ],
        index=["target", "unsupported QC", "complete"],
        columns=samples,
    )
    return MetaboDataset.from_tables(raw, meta)


def rf_imputation_dataset():
    """Create two balanced batches for random forest imputation."""
    rng = np.random.default_rng(9)
    ids = pd.Index([f"s{i}" for i in range(30)], name="Sample Name")
    meta = pd.DataFrame(
        {
            "Sample Type": (["QC"] * 4 + ["Sample"] * 10 + ["Blank"]) * 2,
            "Batch": ["B1"] * 15 + ["B2"] * 15,
            "Inject Order": np.arange(1, 31),
            "Bio Group": (["QC"] * 4 + ["A"] * 5 + ["B"] * 5 + ["Blank"]) * 2,
        },
        index=ids,
    )
    raw = pd.DataFrame(
        np.exp2(rng.normal(6, 0.3, (8, 30))),
        index=pd.Index([f"f{i}" for i in range(8)], name="Metabolite"),
        columns=ids,
    )
    raw.iloc[0, 4] = np.nan
    raw.iloc[1, 22] = np.nan
    raw.iloc[2, 1] = np.nan
    raw.iloc[3, 16] = np.nan
    raw.iloc[:, [14, 29]] = 0.0
    features = pd.DataFrame({"imputation_route": "R-route"}, index=raw.index)
    return MetaboDataset.from_tables(raw, meta, features)


def role_aware_design():
    """Create two batches and two biological groups with distinct
    intensities.
    """
    ids = ["qa", "qb", "aa", "ab", "ba", "bb", "q2", "aa2", "bb2", "blank"]
    meta = pd.DataFrame(
        {
            "Sample Type": [
                "QC",
                "QC",
                "Sample",
                "Sample",
                "Sample",
                "Sample",
                "QC",
                "Sample",
                "Sample",
                "Blank",
            ],
            "Batch": ["one"] * 6 + ["two"] * 4,
            "Inject Order": range(1, 11),
            "Bio Group": [
                "QC",
                "QC",
                "A",
                "A",
                "B",
                "B",
                "QC",
                "A",
                "B",
                "Blank",
            ],
        },
        index=pd.Index(ids, name="Sample Name"),
    )
    values = pd.DataFrame(
        np.arange(1, 61).reshape(6, 10).astype(float),
        columns=ids,
        index=pd.Index(list("FGHIJK"), name="Metabolite"),
    )
    values["blank"] = [0, np.nan, 2, 4, 0, 0]
    metadata = pd.DataFrame(
        {
            "quality_route": ["S-route", "R-route"] * 3,
            "Subject_Missingness_Evidence": [
                "discordant",
                "dual_reference_not_rejected",
                "insufficient_evidence",
                "dual_reference_rejection",
                "no_missing_subject",
                "not_evaluated",
            ],
            "correction_missing_samples": [("ab",), (), (), (), (), ()],
        },
        index=values.index,
    )
    return values, meta, metadata
