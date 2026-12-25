"""Build compact data and payloads for plot tests."""

import numpy as np
import pandas as pd

from pimqc.core import MetaboDataset
from pimqc.plotting.payloads import ImputationPlotPayload, snapshot_dataset


def minimal_imputation_payload() -> ImputationPlotPayload:
    """Return a processor-free payload for dashboard geometry tests."""
    intensity = pd.DataFrame(
        [[1.0, 2.0], [3.0, 4.0]],
        index=["F1", "F2"],
        columns=["S1", "S2"],
    )
    metadata = pd.DataFrame(
        {
            "Sample Type": ["QC", "Sample"],
            "Batch": ["Batch 1", "Batch 1"],
            "Inject Order": [1, 2],
        },
        index=["S1", "S2"],
    )
    dataset = MetaboDataset.from_tables(intensity, metadata)
    snapshot = snapshot_dataset(dataset)
    return ImputationPlotPayload(
        raw_data=snapshot,
        imputed_data=snapshot,
        global_seed=42,
        evaluation_mask={
            "strategy": "random",
            "seed": 42,
            "strata": [
                {
                    "batch": "Batch 1",
                    "role": "QC",
                    "observed_low": 12,
                    "observed_high": 18,
                    "masked_low": 3,
                    "masked_high": 9,
                }
            ],
        },
    )


def minimal_normalization_dataset() -> MetaboDataset:
    """Return a dataset with metadata required by the plotter."""
    intensity = pd.DataFrame(
        [
            [10.0, 11.0, 12.0, 13.0, 14.0],
            [20.0, 22.0, 21.0, 25.0, 24.0],
            [30.0, 29.0, 31.0, 35.0, 34.0],
        ],
        index=pd.Index(
            ["Feature 1", "Feature 2", "Feature 3"], name="Metabolite"
        ),
        columns=pd.Index(["S1", "S2", "S3", "S4", "S5"], name="Sample Name"),
    )
    sample_metadata = pd.DataFrame(
        {
            "Sample Type": ["QC", "QC", "QC", "Sample", "Sample"],
            "Batch": ["Batch 1"] * 5,
            "Inject Order": [1, 2, 3, 4, 5],
            "Bio Group": [
                "Group 1",
                "Group 1",
                "Group 1",
                "Group 1",
                "Group 2",
            ],
        },
        index=pd.Index(["S1", "S2", "S3", "S4", "S5"], name="Sample Name"),
    )
    return MetaboDataset.from_tables(intensity, sample_metadata)


def diagnostic_dataset():
    """Build a QC-bracketed study for diagnostic plots."""
    rng = np.random.default_rng(73)
    names = pd.Index([f"S{i}" for i in range(16)], name="Sample Name")
    features = pd.Index([f"F{i}" for i in range(30)], name="Metabolite")
    data = pd.DataFrame(
        rng.lognormal(5, 0.3, (30, 16)), index=features, columns=names
    )
    metadata = pd.DataFrame(
        {
            # Keep all Samples within the first/last QC support interval.
            "Sample Type": [
                "QC",
                "Sample",
                "QC",
                "Sample",
                "QC",
                "Sample",
                "QC",
                "Sample",
                "QC",
                "Sample",
                "QC",
                "Sample",
                "QC",
                "Sample",
                "Sample",
                "QC",
            ],
            "Batch": ["B1"] * 16,
            "Inject Order": np.arange(1, 17),
        },
        index=names,
    )
    return MetaboDataset.from_tables(data, metadata)
