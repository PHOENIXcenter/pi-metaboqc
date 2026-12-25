"""Regression tests for independently runnable filtering actions."""

import numpy as np
import pandas as pd

from pimqc.core import MetaboDataset


def _quality_dataset() -> MetaboDataset:
    """Create a small table with one QC-RSD failure and no MV labels."""
    samples = pd.DataFrame(
        {
            "Sample Type": [
                "Sample",
                "Sample",
                "Blank",
                "Blank",
                "QC",
                "QC",
                "QC",
            ],
            "Batch": ["B1"] * 7,
            "Inject Order": list(range(1, 8)),
            "Bio Group": ["G", "G", np.nan, np.nan, np.nan, np.nan, np.nan],
        },
        index=["S1", "S2", "B1", "B2", "Q1", "Q2", "Q3"],
    )
    intensity = pd.DataFrame(
        {
            "S1": [10.0, 10.0, 10.0],
            "S2": [10.0, 10.0, 10.0],
            "B1": [1.0, 1.0, 1.0],
            "B2": [1.0, 1.0, 1.0],
            "Q1": [10.0, 10.0, 10.0],
            "Q2": [10.0, 20.0, 10.0],
            "Q3": [10.0, 10.0, 10.0],
        },
        index=["f_stable", "f_unstable", "f_other"],
    )
    return MetaboDataset.from_tables(
        intensity,
        samples,
        pd.DataFrame({"mz": [100.0, 101.0, 102.0]}, index=intensity.index),
    )


def _missingness_layout_dataset(
    *,
    has_missing_values: bool,
    has_biological_groups: bool,
) -> MetaboDataset:
    """Derive one deterministic layout fixture from the quality table."""
    source = _quality_dataset()
    intensity = source.intensity.copy(deep=True)
    if has_missing_values:
        intensity.loc["f_stable", "S1"] = np.nan
    sample_metadata = source.sample_metadata.copy(deep=True)
    if not has_biological_groups:
        sample_metadata = sample_metadata.drop(columns="Bio Group")
    return MetaboDataset.from_tables(
        intensity,
        sample_metadata,
        source.feature_metadata,
    )
