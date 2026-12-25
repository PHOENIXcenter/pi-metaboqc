"""Check AUTO normalization selection, repeatability and audit metrics."""

import pandas as pd

from pimqc.processing.normalization import DataNormalizer
from tests.datasets import regression_dataset


def test_normalization_auto_is_repeatable_and_metrics_are_current():
    """Reading metrics early or running twice must not change AUTO intent."""
    engine = DataNormalizer(
        regression_dataset(), norm_method="Auto", n_jobs=1, global_seed=123
    )
    _ = engine.normalization_metrics
    first = engine.run_normalization()
    second = engine.run_normalization()
    assert engine.config["norm_method"] == "Auto"
    for result in (first, second):
        assert result.audit.selection["is_auto"]
        assert result.audit.metrics["strategies"]["log_transform_active"]
        assert result.data.context.global_seed == 123
    pd.testing.assert_frame_equal(first.data.intensity, second.data.intensity)
