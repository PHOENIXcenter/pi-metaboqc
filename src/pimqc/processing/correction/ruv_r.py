"""Original ``ruv::RUVIII`` training and frozen prediction adapter.

This module routes the original R implementation through ``rpy2`` and keeps
the returned fullalpha projection, package provenance, and external fold
diagnostics. It intentionally does not substitute the Python QC-RUV variant,
so reports can distinguish original-package parity from the optimized method.
"""

from ...constants import DEFAULT_RANDOM_SEED
from ..r_backend import run_r_function
from . import ruv_original as _original
from .ruv_original import OriginalRUVIIICorrector, _RUVIII_FIT_CODE

_RUVIII_CODE = _RUVIII_FIT_CODE


class _RUVResult(dict):
    """Canonical mapping with a read-only historical stage-key alias."""

    def __getitem__(self, key):
        if key == "RUV corrected":
            key = "RUV-III"
        return super().__getitem__(key)


class RUVIIIRCorrector(OriginalRUVIIICorrector):
    """Reuse original R loadings without refitting on held-out queries."""

    def __init__(self, k=3, random_state=DEFAULT_RANDOM_SEED):
        """Initialize an RUV-III adapter with the requested latent-factor
        count.
        """
        super().__init__(k=k, random_state=random_state, implementation="r")

    def fit(self, *args, **kwargs):
        """Fit through the shared R backend while preserving test seams."""
        # Keep the historical monkeypatch seam used by reference tests while
        # routing production calls through the shared R backend helper.
        _original.run_r_function = run_r_function
        return super().fit(*args, **kwargs)

    def fit_transform(self, *args, **kwargs):
        """Fit the full model and, when supplied, shared external OOF folds."""
        return _RUVResult(super().fit_transform(*args, **kwargs))
