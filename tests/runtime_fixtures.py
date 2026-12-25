"""Tiny deterministic data used by runtime and composition tests."""

from datetime import datetime, timedelta
from io import StringIO
from unittest.mock import patch

import numpy as np
import pandas as pd
from loguru import logger

from pimqc.core import MetaboDataset
from pimqc.runtime.logging import _format_record
from pimqc.runtime.timing import log_execution_time


def _minimal_dataset(*, missing: bool = False) -> MetaboDataset:
    intensity = pd.DataFrame(
        [
            [np.nan if missing else 1.0, 2.0, 2.0, 4.0],
            [4.0, 4.0, 4.0, 4.0],
        ],
        index=pd.Index(["F1", "F2"], name="Metabolite"),
        columns=pd.Index(["QC1", "QC2", "S1", "S2"], name="Sample Name"),
    )
    metadata = pd.DataFrame(
        {
            "Sample Type": ["QC", "QC", "Sample", "Sample"],
            "Batch": ["B1"] * 4,
            "Inject Order": [1, 2, 3, 4],
        },
        index=intensity.columns,
    )
    feature_metadata = pd.DataFrame(
        {"missingness_type": ["MAR", "MAR"]},
        index=intensity.index,
    )
    return MetaboDataset.from_tables(intensity, metadata, feature_metadata)


def check_backend_label(backend, label):
    """Render plain labels throughout a stage without leaking context."""
    output = StringIO()
    sink = logger.add(output, format=_format_record, colorize=False)

    class Stage:
        config = {"implementation": backend}

        @log_execution_time
        def run(self):
            logger.info("inside stage")
            return 42

    start = datetime(2026, 1, 1)
    try:
        with patch("pimqc.runtime.timing.datetime") as clock:
            clock.now.side_effect = [start, start + timedelta(seconds=2)]
            assert Stage().run() == 42
        logger.info("outside stage")
    finally:
        logger.remove(sink)

    lines = output.getvalue().splitlines()
    assert label in lines[0] and "inside stage" in lines[0]
    assert label in lines[1] and "Execution time" in lines[1]
    assert "[PYTHON]" not in lines[2]
    assert "[R ORIGINAL]" not in lines[2]
    assert "\x1b" not in output.getvalue()
