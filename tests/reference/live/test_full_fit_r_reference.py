"""Full-only entry points preserve original-R output and omit evaluation."""

import numpy as np
import pandas as pd
from pimqc import DataNormalizer, MetaboDatasetBuilder
from .helpers import require_r_package
from .vsn_reference import run_r_vsn


def test_full_vsn_matches_original_r_without_scoring(monkeypatch):
    """Compare the VSN Full fit with an independent call to the R package."""
    require_r_package("vsn")
    rng = np.random.default_rng(30)
    names = [f"S{i}" for i in range(15)]
    raw = pd.DataFrame(
        rng.lognormal(6, 0.25, (100, 15)),
        index=[f"F{i}" for i in range(100)],
        columns=names,
    )
    metadata = pd.DataFrame(
        {
            "Sample Name": names,
            "Sample Type": ["QC"] * 5 + ["Sample"] * 9 + ["Blank"],
            "Batch": ["B1"] * 15,
            "Inject Order": range(15),
        }
    )
    data = MetaboDatasetBuilder(metadata, raw).run_build().data
    result = DataNormalizer(
        data, norm_method="VSN", implementation="r", global_seed=30
    ).fit_full()
    expected = run_r_vsn(data.intensity.iloc[:, :-1])
    np.testing.assert_allclose(result.frame, expected, rtol=1e-12, atol=1e-12)
    assert result.implementation == "r"
    assert result.seconds > 0
