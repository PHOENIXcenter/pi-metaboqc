"""Check the primary Median candidate against stats::median on its fit scale."""

import numpy as np
import pandas as pd
import rpy2.robjects as ro

from pimqc import MissingValueImputer
from pimqc.core import MetaboDataset


def test_primary_median_matches_r_with_sparse_and_empty_local_support():
    """Compare sparse donor sets with the median returned by R."""
    samples = ["q1", "q2", "q3", "s1", "s2"]
    meta = pd.DataFrame(
        {
            "Sample Type": ["QC"] * 3 + ["Sample"] * 2,
            "Batch": "B1",
            "Inject Order": range(1, 6),
        },
        index=samples,
    )
    raw = pd.DataFrame(
        [
            [3, np.nan, np.nan, 100, 200],
            [3, 31, np.nan, 100, 200],
            [np.nan, np.nan, np.nan, 100, 200],
        ],
        index=["one donor", "two donors", "no local donors"],
        columns=samples,
    )
    engine = MissingValueImputer(
        MetaboDataset.from_tables(raw, meta), completion_min_observed=5
    )
    training = np.log2(1 + engine.frame)
    actual = engine._run_mar_method(training, "Median", seed=123)
    qc = training.columns.get_level_values("Sample Type") == "QC"
    expected = training.copy()
    for feature in training.index:
        donors = training.loc[feature, qc]
        median = ro.r["median"](ro.FloatVector(donors.to_numpy()), na_rm=True)[
            0
        ]
        expected.loc[feature, qc] = donors.fillna(median)
    pd.testing.assert_frame_equal(actual, expected)
