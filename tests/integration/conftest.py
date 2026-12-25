"""Build deterministic datasets used by pipeline integration tests.

The synthetic fixture represents two analytical batches containing biological
samples, pooled QCs, and blanks. It deliberately includes drift, blank
contamination, unstable QC features, and several missing-value mechanisms so a
single pipeline run exercises every processing stage without relying on an
external dataset.
"""

import numpy as np
import pandas as pd
import pytest

from pimqc.constants import DEFAULT_RANDOM_SEED


@pytest.fixture
def synthetic_pipeline_data() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    dict[str, object],
]:
    """Return deterministic metadata, intensities, and pipeline parameters."""
    # Keep all synthetic draws local to the fixture so collection and library
    # code never mutate NumPy's application-wide random state.
    rng = np.random.default_rng(DEFAULT_RANDOM_SEED)

    # Each batch brackets six balanced sample pairs and two blanks with QCs.
    metadata_records = []
    for batch in ("Batch1", "Batch2"):
        roles = ["QC", "Blank", "Blank", "QC"]
        roles += ["GroupA", "GroupB", "QC"] * 6
        for role in roles:
            order = len(metadata_records) + 1
            biological = role in ("GroupA", "GroupB")
            metadata_records.append(
                [
                    f"S{order:03d}",
                    "Sample" if biological else role,
                    role if biological else np.nan,
                    batch,
                    order,
                ]
            )

    metadata = pd.DataFrame(
        metadata_records,
        columns=[
            "Sample Name",
            "Sample Type",
            "Bio Group",
            "Batch",
            "Inject Order",
        ],
    )

    # Start with stable signals, then introduce stage-specific failure modes.
    features = [f"Feature_{index:03d}" for index in range(1, 25)]
    intensity = pd.DataFrame(
        rng.lognormal(
            mean=np.log(1e6),
            sigma=0.01,
            size=(len(features), len(metadata)),
        ),
        index=features,
        columns=metadata["Sample Name"],
    )
    is_blank = metadata["Sample Type"].eq("Blank").to_numpy()
    is_qc = metadata["Sample Type"].eq("QC").to_numpy()
    is_group_a = metadata["Bio Group"].eq("GroupA").to_numpy()
    is_group_b = metadata["Bio Group"].eq("GroupB").to_numpy()

    intensity.loc[:, is_blank] = 10.0
    for batch, drift_rate, batch_effect in (
        ("Batch1", -0.001, 1.0),
        ("Batch2", -0.002, 0.9),
    ):
        batch_mask = metadata["Batch"].eq(batch).to_numpy()
        orders = metadata.loc[batch_mask, "Inject Order"].to_numpy()
        intensity.loc[:, batch_mask] *= (
            np.exp(drift_rate * orders) * batch_effect
        )

    # Reserve Feature_001 for the tests that remove an entire group.
    # Keep the failure modes independent of the total number of features.
    blank_mean = intensity.loc["Feature_020", is_qc].mean()
    intensity.loc["Feature_020", is_blank] = 2.0 * blank_mean
    qc_ids = intensity.columns[is_qc]
    intensity.loc["Feature_021", qc_ids[8]] = 1e12
    group_a = intensity.columns[is_group_a]
    group_b = intensity.columns[is_group_b]
    intensity.loc["Feature_022", [group_a[2], group_b[7]]] = np.nan
    intensity.loc["Feature_023", group_a[:-1]] = np.nan
    intensity.loc["Feature_023", group_a[-1]] *= 0.05
    intensity.loc["Feature_023", qc_ids[::2]] = np.nan
    intensity.loc["Feature_024", :] = np.nan
    intensity.loc["Feature_024", [qc_ids[0], qc_ids[8]]] = 1e6

    parameters: dict[str, object] = {
        "Dataset": {
            "mode": "POS",
            "batch": "Batch",
            "sample_type": "Sample Type",
            "bio_group": "Bio Group",
            "sample_name": "Sample Name",
            "inject_order": "Inject Order",
            "sample_dict": {
                "QC sample": "QC",
                "Actual sample": "Sample",
                "Blank sample": "Blank",
            },
        },
        "FeatureFilter": {
            "mv_group_tol": 0.8,
            "mv_qc_tol": 0.8,
            "blank_qc_ratio_tol": 0.8,
            "qc_rsd_tol": 0.3,
        },
        "SignalCorrector": {"base_est": "QC-SVR", "n_jobs": 1},
        "MissingValueImputer": {
            "mar_method": "Median",
            "mnar_method": "Row-wise",
            "knn_neighbors": 3,
        },
        "DataNormalizer": {"norm_method": "Median", "n_jobs": 1},
    }
    return metadata, intensity, parameters
