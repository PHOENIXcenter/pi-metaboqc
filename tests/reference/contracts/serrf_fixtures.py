"""Provide SERRF matrices and a simulated source for offline contracts."""

from pathlib import Path

import numpy as np
import pandas as pd

from pimqc.processing.correction import serrf_r


def inputs():
    """Provide complete variable measurements and explicit sample roles."""
    rng = np.random.default_rng(30)
    data = pd.DataFrame(rng.lognormal(7, 0.15, (12, 17)))
    batches = np.array(["B1"] * 8 + ["B2"] * 8 + ["B1"])
    qc = np.array([True, False] * 8 + [False])
    blank = np.array([False] * 16 + [True])
    order = np.arange(17)
    return data, batches, qc, order, blank


def mock_source(monkeypatch):
    """Isolate source validation from dispatch tests that do not load R."""
    monkeypatch.setattr(
        serrf_r,
        "_canonical_source",
        lambda path: ("serrfR <- function() NULL", "verified", Path(path)),
    )
